from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Literal, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm
import mock_llm


class TicketRecord(BaseModel):
    """Structured support ticket record extracted from subscriber text."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_pydantic_validation() -> None:
    """Show coercion and validation errors on three sample inputs."""
    print("\n--- Pydantic Validation Checks ---")

    coerced = TicketRecord(
        subscriber_id="TP01001",
        category="signal",
        urgency="3",
        wants_refund=False,
    )
    print(
        f"String urgency '3' -> coerced int {coerced.urgency!r} "
        f"(type={type(coerced.urgency).__name__})"
    )

    for label, kwargs in [
        (
            "urgency=9",
            {
                "subscriber_id": "TP01002",
                "category": "billing",
                "urgency": 9,
                "wants_refund": True,
            },
        ),
        (
            'category="refund"',
            {
                "subscriber_id": "TP01003",
                "category": "refund",
                "urgency": 2,
                "wants_refund": True,
            },
        ),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            first_err = exc.errors()[0]
            field_name = ".".join(str(part) for part in first_err.get("loc", ()))
            err_type = first_err.get("type", "validation_error")
            print(f"{label} raised ValidationError -> field={field_name!r}, type={err_type!r}")


def _lc_role_to_openai_role(msg_type: str) -> str:
    """Map LangChain message `.type` to chat message role."""
    if msg_type == "human":
        return "user"
    if msg_type == "ai":
        return "assistant"
    return msg_type


def _find_tickets_csv() -> Path:
    """Locate `tickets.csv` across common project paths."""
    candidates = [
        PROJECT_ROOT / "tickets.csv",
        PROJECT_ROOT / "data" / "tickets.csv",
        PROJECT_ROOT / "data" / "clean" / "tickets.csv",
        PROJECT_ROOT / "data" / "raw" / "tickets.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = list(PROJECT_ROOT.rglob("tickets.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find tickets.csv under {PROJECT_ROOT}")


def _classify_first_attempt_failure(raw_reply: str, parser: PydanticOutputParser) -> str:
    """Categorize why a first-attempt model reply failed parsing or schema validation."""
    stripped = raw_reply.strip()
    candidate = stripped
    if candidate.startswith("```"):
        lines = [ln for ln in candidate.splitlines() if not ln.strip().startswith("```")]
        candidate = "\n".join(lines).strip()

    try:
        parsed_obj = json.loads(candidate)
    except Exception:
        if stripped.lower().startswith("i am unable to extract"):
            return "not_json_unreadable"
        return "not_json_prose"

    try:
        parser.pydantic_object.model_validate(parsed_obj)
    except ValidationError as exc:
        bad_fields = {
            ".".join(str(loc) for loc in err.get("loc", ())) for err in exc.errors()
        }
        if "urgency" in bad_fields:
            return "invalid_json_urgency"
        if "category" in bad_fields:
            return "invalid_json_category"
        return "invalid_json_other"

    return "other_parser_error"


def run_pipeline() -> None:
    """Run Pydantic checks, extract all 150 tickets, write JSONL, and print summary."""
    demonstrate_pydantic_validation()

    tickets_path = _find_tickets_csv()
    tickets_df = pd.read_csv(tickets_path)
    assert len(tickets_df) == 150, f"Expected 150 rows in tickets.csv, got {len(tickets_df)}"

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    system_template = (
        "TICKET EXTRACTOR\n"
        "Extract structured fields from the subscriber support ticket.\n\n"
        "{format_instructions}"
    )
    base_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "{ticket_text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    id_col = next(c for c in ("ticket_id", "id") if c in tickets_df.columns)
    text_col = next(c for c in ("ticket_text", "text", "message", "body") if c in tickets_df.columns)

    mock_llm.reset()
    recovered_429s = 0
    orig_post = mock_llm.post

    def counted_post(*args, **kwargs):
        nonlocal recovered_429s
        resp = orig_post(*args, **kwargs)
        if getattr(resp, "status_code", None) == 429:
            recovered_429s += 1
        return resp

    mock_llm.post = counted_post

    first_valid = 0
    retry_valid = 0
    manual_review_count = 0
    manual_review_items: list[dict] = []
    first_failures = 0
    not_json_prose = 0
    not_json_unreadable = 0
    bad_urgency = 0
    bad_category = 0
    refund_true = 0
    null_sub_id = 0

    records_out: list[dict] = []
    max_retries = 2

    try:
        for _, row in tickets_df.iterrows():
            ticket_id = str(row[id_col]).strip()
            ticket_text = "" if pd.isna(row[text_col]) else str(row[text_col])

            prompt_val = base_prompt.invoke({"ticket_text": ticket_text})
            messages = [
                {
                    "role": _lc_role_to_openai_role(m.type),
                    "content": m.content,
                }
                for m in prompt_val.to_messages()
            ]

            attempts = 0
            valid_record: Optional[TicketRecord] = None
            status = "manual_review"

            for attempt_idx in range(max_retries + 1):
                attempts = attempt_idx + 1
                reply = call_llm(messages=messages, temperature=0.0, max_tokens=300)
                try:
                    valid_record = parser.parse(reply)
                    status = "ok"
                    if attempt_idx == 0:
                        first_valid += 1
                    else:
                        retry_valid += 1
                    break
                except OutputParserException as exc:
                    if attempt_idx == 0:
                        first_failures += 1
                        kind = _classify_first_attempt_failure(reply, parser)
                        if kind == "not_json_prose":
                            not_json_prose += 1
                        elif kind == "not_json_unreadable":
                            not_json_unreadable += 1
                        elif kind == "invalid_json_urgency":
                            bad_urgency += 1
                        elif kind == "invalid_json_category":
                            bad_category += 1

                    if attempt_idx < max_retries:
                        messages.append({"role": "assistant", "content": reply})
                        messages.append(
                            {"role": "user", "content": f"VALIDATION ERROR: {exc}"}
                        )
                    else:
                        status = "manual_review"
                        manual_review_count += 1
                        manual_review_items.append(
                            {
                                "ticket_id": ticket_id,
                                "attempts": attempts,
                                "text": ticket_text,
                            }
                        )

            if valid_record is not None:
                if valid_record.wants_refund:
                    refund_true += 1
                if valid_record.subscriber_id is None:
                    null_sub_id += 1

            records_out.append(
                {
                    "ticket_id": ticket_id,
                    "status": status,
                    "attempts": attempts,
                    "record": json.loads(valid_record.model_dump_json()) if valid_record else None,
                }
            )
    finally:
        mock_llm.post = orig_post

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ticket_extractions.jsonl"

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records_out:
            fh.write(json.dumps(rec) + "\n")

    not_json_total = not_json_prose + not_json_unreadable
    invalid_json_total = bad_urgency + bad_category
    total_valid = first_valid + retry_valid

    print("\n--- Extraction Outcome Summary (150 Tickets) ---")
    print(f"Valid on first attempt: {first_valid}")
    print(f"Valid after one retry:  {retry_valid}")
    print(f"Manual review:          {manual_review_count}")
    print(f"First-attempt failures: {first_failures}")
    print(
        f"  Not valid JSON:       {not_json_total} "
        f"({not_json_prose} wrapped in chatty prose, {not_json_unreadable} unreadable tickets)"
    )
    print(
        f"  Valid JSON, bad schema: {invalid_json_total} "
        f"({bad_urgency} with urgency outside 1..5, {bad_category} with invalid category)"
    )
    print(f"Recovered 429s:         {recovered_429s}")
    print(f"Valid records total:    {total_valid}")
    print(f"  wants_refund == True: {refund_true}")
    print(f"  subscriber_id is None:{null_sub_id}")

    print(f"\n--- Manual Review Tickets Table ({len(manual_review_items)}) ---")
    print("| `ticket_id` | `status` | `attempts` | `text` |")
    print("| :--- | :--- | :---: | :--- |")
    for item in manual_review_items:
        safe_text = str(item["text"]).replace("|", "\\|")
        print(
            f"| `{item['ticket_id']}` | `manual_review` | "
            f"`{item['attempts']}` | `{safe_text}` |"
        )

    print(f"\nWrote {len(records_out)} lines to {out_path}")


if __name__ == "__main__":
    run_pipeline()