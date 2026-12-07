from __future__ import annotations

import os
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

from llm_client import call_llm
import mock_llm

DEFAULT_THRESHOLD = 0.32


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split `text` into fixed-size overlapping chunks while `start + overlap < len(text)`."""
    if size <= overlap:
        raise ValueError("`size` must be greater than `overlap`.")
    step = size - overlap
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start + overlap < n:
        chunks.append(text[start : start + size])
        start += step
    return chunks


def get_embedding_function():
    """Return the SentenceTransformer embedding function (with ONNX fallback if needed)."""
    if os.environ.get("USE_ONNX_EMBEDDINGS", "").strip() == "1":
        return embedding_functions.ONNXMiniLM_L6_V2()
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    except Exception:
        return embedding_functions.ONNXMiniLM_L6_V2()


def _find_policies_dir() -> Path:
    """Locate `data/policies` directory."""
    candidates = [
        PROJECT_ROOT / "data" / "policies",
        PROJECT_ROOT / "policies",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    matches = [p for p in PROJECT_ROOT.rglob("policies") if p.is_dir()]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate policies directory under {PROJECT_ROOT}")


def _find_policy_eval_csv() -> Path:
    """Locate `policy_eval.csv` across common project paths."""
    candidates = [
        PROJECT_ROOT / "policy_eval.csv",
        PROJECT_ROOT / "data" / "policy_eval.csv",
        PROJECT_ROOT / "data" / "eval" / "policy_eval.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = list(PROJECT_ROOT.rglob("policy_eval.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate policy_eval.csv under {PROJECT_ROOT}")


def load_policy_files() -> dict[str, str]:
    """Load all policy files sorted by filename."""
    policies_dir = _find_policies_dir()
    files = sorted(p for p in policies_dir.iterdir() if p.is_file())
    return {p.name: p.read_text(encoding="utf-8") for p in files}


def build_policy_index(
    policy_docs: dict[str, str],
    size: int = 400,
    overlap: int = 60,
    collection_name: str = "tata_play_policies",
):
    """Chunk policy documents, embed them in an in-memory cosine Chroma collection, and return index."""
    client = chromadb.Client()
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    ef = get_embedding_function()
    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
    per_file_counts: dict[str, int] = {}

    for fname, content in sorted(policy_docs.items()):
        chunks = chunk_text(content, size=size, overlap=overlap)
        per_file_counts[fname] = len(chunks)
        for idx, ch in enumerate(chunks):
            ids.append(f"{fname}::chunk_{idx}")
            documents.append(ch)
            metadatas.append({"source": fname, "chunk": idx})

    if ids:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def retrieve(query: str, k: int = 3) -> list[dict]:
        res = collection.query(
            query_texts=[query],
            n_results=min(k, len(ids)),
            include=["documents", "metadatas", "distances"],
        )
        out: list[dict] = []
        q_docs = res["documents"][0]
        q_metas = res["metadatas"][0]
        q_dists = res["distances"][0]
        for doc, meta, dist in zip(q_docs, q_metas, q_dists):
            out.append(
                {
                    "source": meta["source"],
                    "chunk": meta["chunk"],
                    "similarity": 1.0 - float(dist),
                    "text": doc,
                }
            )
        return out

    return {
        "client": client,
        "collection": collection,
        "retrieve": retrieve,
        "total_chunks": len(ids),
        "per_file_counts": per_file_counts,
    }


def _tokens_no_stop(text: str) -> set[str]:
    """Extract lowercase alpha words minus `mock_llm.STOP`."""
    words = {w.lower() for w in re.findall(r"[a-zA-Z]+", text)}
    stop_set = {w.lower() for w in getattr(mock_llm, "STOP", set())}
    return words - stop_set


def keyword_baseline_predict(question: str, policy_docs: dict[str, str]) -> str:
    """Pick the policy file sharing the most non-stop words with `question` (ties -> first sorted)."""
    q_words = _tokens_no_stop(question)
    best_file = ""
    best_score = -1
    for fname in sorted(policy_docs.keys()):
        doc_words = _tokens_no_stop(policy_docs[fname])
        score = len(q_words & doc_words)
        if score > best_score:
            best_score = score
            best_file = fname
    return best_file


def format_grounded_user_message(question: str, retrieved: list[dict]) -> str:
    """Format CONTEXT and QUESTION in the exact required structure."""
    blocks = [f"[{item['source']}]\n{item['text']}" for item in retrieved]
    context_str = "\n\n".join(blocks)
    return f"CONTEXT:\n{context_str}\nQUESTION:\n{question}"


def answer_question(
    question: str,
    retrieve_fn,
    threshold: float = DEFAULT_THRESHOLD,
    grounded: bool = True,
    k: int = 3,
) -> tuple[str, list[str], float]:
    """Answer a question using retrieved chunks (grounded with threshold or ungrounded)."""
    retrieved = retrieve_fn(question, k=k)
    sources = [item["source"] for item in retrieved]
    top1_sim = retrieved[0]["similarity"] if retrieved else 0.0

    if grounded:
        if not retrieved or top1_sim < threshold:
            return "I don't have enough information to answer that.", sources, top1_sim

        system_msg = (
            "POLICY ASSISTANT\n"
            "Answer the user's question using ONLY the context below. "
            "If the context does not contain the answer, say you do not have enough information."
        )
        user_msg = format_grounded_user_message(question, retrieved)
    else:
        system_msg = "POLICY ASSISTANT. Answer the question."
        user_msg = question

    reply = call_llm(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=300,
    ).strip()
    return reply, sources, top1_sim


def _fact_present(answer_text: str, expected_fact: str) -> bool:
    """Check whether key terms or phrase of `expected_fact` appear in `answer_text`."""
    if not expected_fact or not answer_text:
        return False
    ans_norm = " ".join(answer_text.lower().split())
    fact_norm = " ".join(expected_fact.lower().split())
    if fact_norm in ans_norm:
        return True
    keywords = [w for w in re.findall(r"[a-z0-9]+", fact_norm) if len(w) > 3]
    if not keywords:
        return False
    matched = sum(1 for kw in keywords if kw in ans_norm)
    return matched >= max(1, int(0.6 * len(keywords)))


def run_step4() -> None:
    """Execute parts (a) through (e), write outputs/rag_eval.csv, and print summary."""
    policy_docs = load_policy_files()
    eval_df = pd.read_csv(_find_policy_eval_csv())

    q_col = next(c for c in ("question", "query", "prompt") if c in eval_df.columns)
    exp_file_col = next(
        c for c in ("expected_file", "source", "policy_file", "target_file") if c in eval_df.columns
    )
    fact_col = next(
        (c for c in ("expected_fact", "fact", "answer_fact", "key_fact") if c in eval_df.columns),
        None,
    )

    # (a) & (b) Chunk size=400, overlap=60
    mock_llm.reset()
    index_400 = build_policy_index(
        policy_docs, size=400, overlap=60, collection_name="policies_400_60"
    )
    retrieve_400 = index_400["retrieve"]

    print("--- (a) Chunking (size=400, overlap=60) ---")
    print(f"Total chunks: {index_400['total_chunks']} | Per file: {index_400['per_file_counts']}")

    # (c) Evaluate retrieval on 16 questions
    ans_top3_hits = 0
    ans_top1_hits = 0
    ans_total = 0
    ans_top1_sims: list[float] = []
    unans_top1_sims: list[float] = []
    unans_details: list[tuple[str, str, float]] = []
    kw_top1_hits = 0

    rows_out: list[dict] = []

    for _, row in eval_df.iterrows():
        q = str(row[q_col]).strip()
        exp_raw = row[exp_file_col]
        exp_file = "" if pd.isna(exp_raw) else str(exp_raw).strip()
        exp_fact = "" if (not fact_col or pd.isna(row[fact_col])) else str(row[fact_col]).strip()

        retrieved = retrieve_400(q, k=3)
        top3_sources = [r["source"] for r in retrieved]
        top1_source = retrieved[0]["source"] if retrieved else ""
        top1_sim = retrieved[0]["similarity"] if retrieved else 0.0
        hit_at_3 = bool(exp_file) and (exp_file in top3_sources)

        is_answerable = bool(exp_file) and exp_file.lower() not in ("none", "n/a", "unanswerable")
        if is_answerable:
            ans_total += 1
            ans_top1_sims.append(top1_sim)
            if hit_at_3:
                ans_top3_hits += 1
            if top1_source == exp_file:
                ans_top1_hits += 1

            kw_pred = keyword_baseline_predict(q, policy_docs)
            if kw_pred == exp_file:
                kw_top1_hits += 1
        else:
            unans_top1_sims.append(top1_sim)
            unans_details.append((q, top1_source, top1_sim))

        # (d) Grounded vs Ungrounded answers
        grounded_ans, _, _ = answer_question(
            q, retrieve_400, threshold=DEFAULT_THRESHOLD, grounded=True, k=3
        )
        ungrounded_ans, _, _ = answer_question(
            q, retrieve_400, threshold=DEFAULT_THRESHOLD, grounded=False, k=3
        )

        rows_out.append(
            {
                "question": q,
                "expected_file": exp_file,
                "top1_source": top1_source,
                "top1_similarity": round(top1_sim, 4),
                "hit_at_3": hit_at_3,
                "grounded_answer": grounded_ans,
                "ungrounded_answer": ungrounded_ans,
                "_exp_fact": exp_fact,
                "_is_answerable": is_answerable,
            }
        )

    print("\n--- (c) Retrieval Evaluation ---")
    print(f"Answerable top-3 file hits: {ans_top3_hits} of {ans_total}")
    print(f"Answerable top-1 file hits: {ans_top1_hits} of {ans_total}")
    if ans_top1_sims:
        print(
            f"Answerable top-1 similarity range: {min(ans_top1_sims):.3f} to {max(ans_top1_sims):.3f} "
            f"(mean {sum(ans_top1_sims)/len(ans_top1_sims):.3f})"
        )
    print(
        "Unanswerable top-1 similarities: "
        + ", ".join(f"{s:.3f}" for s in unans_top1_sims)
    )
    print(f"Keyword baseline top-1 correct: {kw_top1_hits} of {ans_total}")
    if unans_details:
        closest_q, closest_src, closest_sim = max(unans_details, key=lambda x: x[2])
        print(
            f"Closest unanswerable question: {closest_q!r} "
            f"(top1_source={closest_src}, sim={closest_sim:.3f})"
        )

    # (d) Save outputs/rag_eval.csv
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rag_csv_path = out_dir / "rag_eval.csv"
    export_df = pd.DataFrame(rows_out)[
        [
            "question",
            "expected_file",
            "top1_source",
            "top1_similarity",
            "hit_at_3",
            "grounded_answer",
            "ungrounded_answer",
        ]
    ]
    export_df.to_csv(rag_csv_path, index=False)

    grounded_fact_hits = sum(
        1
        for r in rows_out
        if r["_is_answerable"] and _fact_present(r["grounded_answer"], r["_exp_fact"])
    )
    fallback_str = "I don't have enough information to answer that."
    unans_fallbacks = sum(
        1
        for r in rows_out
        if (not r["_is_answerable"]) and r["grounded_answer"].strip() == fallback_str
    )
    print("\n--- (d) Grounded vs Ungrounded (size=400, overlap=60) ---")
    print(f"Threshold: {DEFAULT_THRESHOLD:.2f}")
    print(f"Answerable grounded answers with expected fact: {grounded_fact_hits} of {ans_total}")
    print(f"Unanswerable exact fallback count: {unans_fallbacks} of {len(unans_top1_sims)}")
    print(f"Wrote {len(export_df)} rows to {rag_csv_path}")

    # (e) Chunk size=200, overlap=30
    index_200 = build_policy_index(
        policy_docs, size=200, overlap=30, collection_name="policies_200_30"
    )
    retrieve_200 = index_200["retrieve"]

    fact_in_top3_200 = 0
    grounded_fact_200 = 0

    for r in rows_out:
        if not r["_is_answerable"]:
            continue
        q = r["question"]
        exp_fact = r["_exp_fact"]
        top3_200 = retrieve_200(q, k=3)
        combined_top3_text = "\n".join(item["text"] for item in top3_200)
        if _fact_present(combined_top3_text, exp_fact):
            fact_in_top3_200 += 1

        ans_200, _, _ = answer_question(
            q, retrieve_200, threshold=DEFAULT_THRESHOLD, grounded=True, k=3
        )
        if _fact_present(ans_200, exp_fact):
            grounded_fact_200 += 1

    print("\n--- (e) Chunk Size Comparison (size=200, overlap=30) ---")
    print(f"Chunk count (200/30): {index_200['total_chunks']}")
    print(f"Expected fact in top-3 chunks: {fact_in_top3_200} of {ans_total}")
    print(f"Grounded answers containing expected fact: {grounded_fact_200} of {ans_total}")


if __name__ == "__main__":
    run_step4()