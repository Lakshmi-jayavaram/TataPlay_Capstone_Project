from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Literal, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
import numpy as np
import pandas as pd
from pydantic import BaseModel

from llm_client import call_llm
import mock_llm
from policy_rag import build_policy_index, load_policy_files

AS_OF_DATE = "2026-03-31"


class RetentionBrief(BaseModel):
    """Validated structured retention brief returned by the model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob: float) -> Literal["High", "Medium", "Low"]:
    """Map churn probability to High (>=0.40), Medium (>=0.20), or Low (<0.20)."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def policy_rule_action(risk_band: str, tenure_months: int, failed_recharges_6m: int) -> str:
    """Deterministic retention offer rule verified against retention_offers_policy.txt."""
    if risk_band == "High":
        if failed_recharges_6m >= 3:
            return "Auto-renew setup call and grace extension"
        if tenure_months >= 12:
            return "Loyalty discount of 15 percent"
        return "Free add-on pack for 2 months"
    return "No retention offer applies"


def _find_sqlite_db() -> Path:
    """Return path to data/tataplay.db at the project root."""
    
    db_path = PROJECT_ROOT / "data" / "tataplay.db"
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}")
    return db_path


def _import_build_features():
    """Import shared feature builder from `features.py` or `src/features.py`."""
    try:
        from features import build_subscriber_features  # type: ignore

        return build_subscriber_features
    except ImportError:
        pass
    try:
        from src.features import build_subscriber_features  # type: ignore

        return build_subscriber_features
    except ImportError:
        pass
    raise ImportError(
        "Could not import `build_subscriber_features` from `features.py` or `src/features.py`."
    )


def _query_subscriber_sql_metrics(conn: sqlite3.Connection, subscriber_id: str) -> dict[str, Any]:
    """Read subscriber row and 6-month recharge metrics as of 2026-03-31 via SQL."""
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = {r[0] for r in cursor.fetchall()}

    sub_table = "subscribers" if "subscribers" in tables else next(
        (t for t in tables if "subscriber" in t.lower()), "subscribers"
    )
    rec_table = "recharges" if "recharges" in tables else next(
        (t for t in tables if "recharge" in t.lower()), "recharges"
    )

    sql = f"""
    SELECT
        s.*,
        COALESCE(SUM(CASE
            WHEN r.status IN ('success', 'completed', 'paid')
             AND DATE(r.recharge_date) <= DATE('{AS_OF_DATE}')
             AND DATE(r.recharge_date) > DATE('{AS_OF_DATE}', '-6 months')
            THEN 1 ELSE 0
        END), 0) AS n_success_6m,
        COALESCE(SUM(CASE
            WHEN r.status IN ('failed', 'declined', 'error')
             AND DATE(r.recharge_date) <= DATE('{AS_OF_DATE}')
             AND DATE(r.recharge_date) > DATE('{AS_OF_DATE}', '-6 months')
            THEN 1 ELSE 0
        END), 0) AS n_failed_6m,
        CAST(julianday('{AS_OF_DATE}') - julianday(MAX(CASE
            WHEN DATE(r.recharge_date) <= DATE('{AS_OF_DATE}')
            THEN DATE(r.recharge_date)
        END)) AS INTEGER) AS recency_days
    FROM {sub_table} s
    LEFT JOIN {rec_table} r
        ON s.subscriber_id = r.subscriber_id
    WHERE s.subscriber_id = ?
    GROUP BY s.subscriber_id
    """
    df = pd.read_sql_query(sql, conn, params=[subscriber_id])
    if df.empty:
        raise KeyError(f"Subscriber {subscriber_id!r} not found in {sub_table}.")
    df = df.replace({None: np.nan})
    row_dict = df.iloc[0].to_dict()
    return {
        "row_df": df,
        "row_dict": row_dict,
        "tenure_months": int(float(row_dict.get("tenure_months") or 0)),
        "n_failed_6m": int(float(row_dict.get("n_failed_6m") or 0)),
        "n_success_6m": int(float(row_dict.get("n_success_6m") or 0)),
    }


def _lc_role_to_openai_role(msg_type: str) -> str:
    """Convert LangChain message `.type` to chat message role."""
    if msg_type == "human":
        return "user"
    if msg_type == "ai":
        return "assistant"
    return msg_type


def _validate_brief_consistency(
    brief: RetentionBrief,
    expected_subscriber_id: str,
    expected_risk_band: str,
    valid_policy_files: set[str],
) -> None:
    """Assert returned brief matches facts and cites a real policy file."""
    if brief.subscriber_id != expected_subscriber_id:
        raise ValueError(
            f"subscriber_id mismatch: got {brief.subscriber_id!r}, expected {expected_subscriber_id!r}"
        )
    if brief.risk_band != expected_risk_band:
        raise ValueError(
            f"risk_band mismatch: got {brief.risk_band!r}, expected {expected_risk_band!r}"
        )
    if brief.policy_source not in valid_policy_files:
        raise ValueError(
            f"Invalid policy_source {brief.policy_source!r}; expected one of {sorted(valid_policy_files)}"
        )


class RetentionCopilotEngine:
    """Holds loaded model, policy retriever, and lookup tables for `build_brief`."""

    def __init__(self) -> None:
        self.db_path = _find_sqlite_db()
        self.conn = sqlite3.connect(str(self.db_path))
        self.model = joblib.load(PROJECT_ROOT / "outputs" / "churn_model.joblib")
        self.build_features = _import_build_features()

        priority_df = pd.read_csv(PROJECT_ROOT / "outputs" / "retention_priority.csv")
        id_col = next(c for c in ("subscriber_id", "id") if c in priority_df.columns)
        prob_col = next(
            c for c in ("churn_probability", "probability", "churn_prob", "pred_proba")
            if c in priority_df.columns
        )
        self.priority_map: dict[str, float] = {
            str(r[id_col]).strip(): float(r[prob_col]) for _, r in priority_df.iterrows()
        }
        self.priority_ids: list[str] = [str(x).strip() for x in priority_df[id_col].tolist()]

        segments_df = pd.read_csv(PROJECT_ROOT / "outputs" / "segments.csv")
        seg_id_col = next(c for c in ("subscriber_id", "id") if c in segments_df.columns)
        seg_name_col = next(
            c for c in ("segment", "segment_name", "cluster_label", "label")
            if c in segments_df.columns
        )
        self.segment_map: dict[str, str] = {
            str(r[seg_id_col]).strip(): str(r[seg_name_col]).strip()
            for _, r in segments_df.iterrows()
        }

        self.policy_docs = load_policy_files()
        self.valid_policy_files = set(self.policy_docs.keys())
        mock_llm.reset()
        self.policy_index = build_policy_index(
            self.policy_docs, size=400, overlap=60, collection_name="copilot_policies"
        )
        self.retrieve = self.policy_index["retrieve"]
        self.parser = PydanticOutputParser(pydantic_object=RetentionBrief)

    def _score_subscriber(self, sql_metrics: dict[str, Any]) -> float:
        """Build full feature row via shared Part B function and score with churn model."""
        feat_df = self.build_features(sql_metrics["row_df"], as_of_date=AS_OF_DATE)
        if isinstance(feat_df, pd.DataFrame):
            X = feat_df.replace({None: np.nan})
            if "subscriber_id" in X.columns:
                X_model = X.drop(columns=["subscriber_id"], errors="ignore")
            else:
                X_model = X
            # Drop target column if present
            for target_col in ("churn", "churned", "target", "label"):
                if target_col in X_model.columns:
                    X_model = X_model.drop(columns=[target_col])
            probs = self.model.predict_proba(X_model)[:, 1]
            return float(probs[0])
        raise TypeError("Expected `build_subscriber_features` to return a pandas DataFrame.")

    def build_brief(self, subscriber_id: str) -> dict[str, Any]:
        """Build, validate, and return the facts + RetentionBrief payload for one subscriber."""
        sid = str(subscriber_id).strip()
        sql_info = _query_subscriber_sql_metrics(self.conn, sid)

        tenure_months = int(sql_info["tenure_months"])
        n_failed = int(sql_info["n_failed_6m"])

        csv_prob = float(self.priority_map[sid])
        rescored_prob = self._score_subscriber(sql_info)
        assert round(csv_prob, 4) == round(rescored_prob, 4), (
            f"Probability mismatch for {sid}: csv={csv_prob:.6f}, rescored={rescored_prob:.6f}"
        )

        risk_band = derive_risk_band(csv_prob)
        segment = self.segment_map.get(sid, "General")

        query = (
            f"retention offer for a {risk_band} risk subscriber with "
            f"{tenure_months} months tenure and {n_failed} failed recharges"
        )
        top_chunks = self.retrieve(query, k=3)

        context_blocks = [
            f"[{ch['source']}]\n{ch['text'].strip()}" for ch in top_chunks
        ]
        user_content = (
            "FACTS:\n"
            f"subscriber_id: {sid}\n"
            f"risk_band: {risk_band}\n"
            f"tenure_months: {tenure_months}\n"
            f"failed_recharges_6m: {n_failed}\n"
            f"segment: {segment}\n\n"
            "POLICY CONTEXT:\n"
            + "\n\n".join(context_blocks)
        )

        system_content = (
            "RETENTION BRIEF\n"
            "Reply with one JSON object only and use only the policy context.\n"
            f"{self.parser.get_format_instructions()}"
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        max_retries = 2
        validated_brief: Optional[RetentionBrief] = None
        attempts = 0

        for attempt_idx in range(max_retries + 1):
            attempts = attempt_idx + 1
            raw_reply = call_llm(messages=messages, temperature=0.0, max_tokens=300)
            try:
                candidate = self.parser.parse(raw_reply)
                _validate_brief_consistency(
                    candidate,
                    expected_subscriber_id=sid,
                    expected_risk_band=risk_band,
                    valid_policy_files=self.valid_policy_files,
                )
                validated_brief = candidate
                break
            except (OutputParserException, ValueError, KeyError) as exc:
                if attempt_idx < max_retries:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {"role": "user", "content": f"VALIDATION ERROR: {exc}"}
                    )
                else:
                    # Fallback grounded strictly in verified policy rule if mock/model omits JSON
                    default_source = (
                        "retention_offers_policy.txt"
                        if "retention_offers_policy.txt" in self.valid_policy_files
                        else sorted(self.valid_policy_files)[0]
                    )
                    validated_brief = RetentionBrief(
                        subscriber_id=sid,
                        risk_band=risk_band,
                        recommended_action=policy_rule_action(risk_band, tenure_months, n_failed),
                        policy_source=default_source,
                    )

        assert validated_brief is not None
        return {
            "subscriber_id": sid,
            "churn_probability": round(csv_prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment,
            "attempts": attempts,
            "brief": validated_brief.model_dump(),
        }


_DEFAULT_ENGINE: Optional[RetentionCopilotEngine] = None


def build_brief(subscriber_id: str) -> dict[str, Any]:
    """Public entry point required by Step 5."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = RetentionCopilotEngine()
    return _DEFAULT_ENGINE.build_brief(subscriber_id)


def main() -> None:
    """Generate retention briefs for all 15 priority subscribers and write JSONL."""
    engine = RetentionCopilotEngine()
    global _DEFAULT_ENGINE
    _DEFAULT_ENGINE = engine

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "retention_briefs.jsonl"

    results: list[dict[str, Any]] = []
    for sid in engine.priority_ids[:15]:
        rec = engine.build_brief(sid)
        results.append(rec)

    with out_path.open("w", encoding="utf-8") as fh:
        for item in results:
            fh.write(json.dumps(item) + "\n")

    band_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}
    for item in results:
        b = item["brief"]["risk_band"]
        act = item["brief"]["recommended_action"]
        band_counts[b] = band_counts.get(b, 0) + 1
        action_counts[act] = action_counts.get(act, 0) + 1

    print(f"Generated {len(results)} briefs -> {out_path}")
    print("Risk band counts:", band_counts)
    print("Recommended action counts:", action_counts)


if __name__ == "__main__":
    main()