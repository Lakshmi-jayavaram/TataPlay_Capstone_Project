import csv
import glob
import os
import re
import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mock_llm

FALLBACK_MESSAGE = "I don't have enough information to answer that."

def load_policy_files(policy_dir: str | Path = ROOT_DIR / "data" / "policies") -> dict[str, str]:
    policy_path = Path(policy_dir)
    policies: dict[str, str] = {}
    for path in sorted(glob.glob(str(policy_path / "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            policies[os.path.basename(path)] = f.read()
    return policies


def build_policy_index(*args, **kwargs):
    policy_dir = kwargs.pop("policy_dir", ROOT_DIR / "data" / "policies")
    size = kwargs.pop("size", 400)
    overlap = kwargs.pop("overlap", 60)

    if args and not isinstance(args[0], int):
        if len(args) >= 3 and isinstance(args[2], int):
            size = args[2]
        if len(args) >= 4 and isinstance(args[3], int):
            overlap = args[3]
    else:
        if len(args) >= 1 and isinstance(args[0], int):
            size = args[0]
        if len(args) >= 2 and isinstance(args[1], int):
            overlap = args[1]

    idx = build_index(size=size, overlap=overlap, policy_dir=policy_dir)

    def _retrieve_fn(query_or_idx, query_or_k=3, k: int = 3):
        if isinstance(query_or_idx, dict):
            q = str(query_or_k)
            top_k = k
        else:
            q = str(query_or_idx)
            top_k = query_or_k if isinstance(query_or_k, int) else k
        return retrieve(idx, q, k=top_k)

    idx["retrieve"] = _retrieve_fn
    return idx

def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def embed_texts(texts: list[str], dim: int = 512) -> np.ndarray:
    """Deterministic normalized bag-of-tokens + bigram vector embedding (no torch/onnx)."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            h = hash(feat)
            col = abs(h) % dim
            sign = 1.0 if (h % 2 == 0) else -1.0
            mat[row_idx, col] += sign
        norm = np.linalg.norm(mat[row_idx])
        if norm > 0:
            mat[row_idx] /= norm
    return mat


def build_index(size: int = 400, overlap: int = 60, policy_dir: Path = ROOT_DIR / "data" / "policies"):
    records = []
    counts_by_file = {}
    for path in sorted(glob.glob(str(Path(policy_dir) / "*.txt"))):
        source = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = chunk_text(text, size=size, overlap=overlap)
        counts_by_file[source] = len(chunks)
        for idx, ch in enumerate(chunks):
            records.append({"id": f"{source}::chunk_{idx}", "source": source, "chunk": idx, "text": ch})

    embeddings = embed_texts([r["text"] for r in records])
    return {"records": records, "embeddings": embeddings, "counts": counts_by_file}


def retrieve(index: dict, query: str, k: int = 3) -> list[dict]:
    records = index["records"]
    doc_embs = index["embeddings"]
    if not records:
        return []
    q_emb = embed_texts([query])[0]
    # Cosine similarity for L2-normalized vectors is dot product; cosine distance = 1 - sim
    sims = doc_embs @ q_emb
    top_idx = np.argsort(-sims)[:k]
    return [
        {
            "source": records[i]["source"],
            "similarity": float(sims[i]),
            "text": records[i]["text"],
        }
        for i in top_idx
    ]


def keyword_baseline_predict(question: str, policy_texts: dict[str, str]) -> str | None:
    stop_words = set(getattr(mock_llm, "STOP", set()))
    q_tokens = set(re.findall(r"[a-z]+", question.lower())) - stop_words
    best_file, best_count = None, -1
    for filename in sorted(policy_texts.keys()):
        doc_tokens = set(re.findall(r"[a-z]+", policy_texts[filename].lower())) - stop_words
        shared = len(q_tokens & doc_tokens)
        if shared > best_count:
            best_count = shared
            best_file = filename
    return best_file


def call_llm(messages: list[dict]) -> str:
    resp = mock_llm.post(messages)
    if isinstance(resp, str):
        return resp
    for attr in ("content", "text", "message"):
        if hasattr(resp, attr):
            val = getattr(resp, attr)
            if isinstance(val, str):
                return val
            if isinstance(val, dict) and "content" in val:
                return val["content"]
    return str(resp)

def answer(question: str, index: dict, threshold: float = 0.32, k: int = 3) -> tuple[str, list[str]]:
    retrieved = retrieve(index, question, k=k)
    sources = [r["source"] for r in retrieved]
    best_sim = retrieved[0]["similarity"] if retrieved else -1.0
    if best_sim < threshold:
        return FALLBACK_MESSAGE, sources

    context_str = "\n\n".join(f"[{r['source']}]\n{r['text']}" for r in retrieved)
    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer using only the context below and say you do not have enough information otherwise.",
        },
        {"role": "user", "content": f"CONTEXT:\n{context_str}\n\nQUESTION:\n{question}"},
    ]
    return call_llm(messages), sources


def answer_ungrounded(question: str) -> str:
    messages = [
        {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
        {"role": "user", "content": question},
    ]
    return call_llm(messages)


def load_eval_rows() -> list[dict]:
    for candidate in [
        ROOT_DIR / "data" / "raw" / "policy_eval.csv",
        ROOT_DIR / "data" / "policy_eval.csv",
        ROOT_DIR / "policy_eval.csv",
    ]:
        if candidate.exists():
            with open(candidate, "r", encoding="utf-8") as f:
                return list(csv.DictReader(f))
    raise FileNotFoundError("policy_eval.csv not found in data/raw/, data/, or project root.")


def run_evaluation():
    print("Running policy RAG evaluation...", flush=True)
    policy_dir = ROOT_DIR / "data" / "policies"
    policy_texts = {
        os.path.basename(p): open(p, "r", encoding="utf-8").read()
        for p in sorted(glob.glob(str(policy_dir / "*.txt")))
    }

    idx_400 = build_index(size=400, overlap=60, policy_dir=policy_dir)
    print(f"[400/60] Chunks: {sum(idx_400['counts'].values())} -> {idx_400['counts']}", flush=True)

    eval_rows = load_eval_rows()
    threshold = 0.32
    ans_top1 = ans_top3 = kw_top1 = grounded_facts_400 = unans_fallbacks = 0
    ans_sims, unans_sims, out_rows = [], [], []

    for row in eval_rows:
        q = (row.get("question") or "").strip()
        if not q:
            continue
        exp_file = (row.get("expected_file") or "").strip()
        exp_fact = (row.get("expected_fact") or "").strip()
        is_ans = bool(exp_file and exp_file.lower() not in {"none", "na", "unanswerable"})

        top3 = retrieve(idx_400, q, k=3)
        top1_src = top3[0]["source"]
        top1_sim = top3[0]["similarity"]
        hit3 = (exp_file in [r["source"] for r in top3]) if is_ans else False

        g_ans, _ = answer(q, idx_400, threshold=threshold, k=3)
        u_ans = answer_ungrounded(q)

        if is_ans:
            ans_sims.append(top1_sim)
            ans_top1 += int(top1_src == exp_file)
            ans_top3 += int(hit3)
            kw_top1 += int(keyword_baseline_predict(q, policy_texts) == exp_file)
            if exp_fact and exp_fact.lower() in g_ans.lower():
                grounded_facts_400 += 1
        else:
            unans_sims.append((q, top1_sim))
            unans_fallbacks += int(g_ans.strip() == FALLBACK_MESSAGE)

        out_rows.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": top1_src,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": hit3,
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    out_dir = ROOT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "rag_eval.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"],
        )
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {out_csv}", flush=True)
    print(f"Answerable top-3: {ans_top3}/{len(ans_sims)} | top-1: {ans_top1}/{len(ans_sims)} | keyword top-1: {kw_top1}/{len(ans_sims)}", flush=True)
    if ans_sims:
        print(f"Answerable top-1 sim range: {min(ans_sims):.3f} to {max(ans_sims):.3f} (mean {sum(ans_sims)/len(ans_sims):.3f})", flush=True)
    print(f"Unanswerable sims: {[(q[:40], round(s, 3)) for q, s in unans_sims]} | fallbacks: {unans_fallbacks}/{len(unans_sims)}", flush=True)
    print(f"Grounded expected facts (400/60): {grounded_facts_400}/{len(ans_sims)}", flush=True)

    idx_200 = build_index(size=200, overlap=30, policy_dir=policy_dir)
    fact_top3_200 = g_fact_200 = 0
    for row in eval_rows:
        exp_file = (row.get("expected_file") or "").strip()
        exp_fact = (row.get("expected_fact") or "").strip()
        if not (exp_file and exp_file.lower() not in {"none", "na", "unanswerable"}) or not exp_fact:
            continue
        q = (row.get("question") or "").strip()
        top3_200 = retrieve(idx_200, q, k=3)
        if exp_fact.lower() in " ".join(r["text"] for r in top3_200).lower():
            fact_top3_200 += 1
        g_200, _ = answer(q, idx_200, threshold=threshold, k=3)
        if exp_fact.lower() in g_200.lower():
            g_fact_200 += 1

    print(f"[200/30] Chunks: {sum(idx_200['counts'].values())} -> {idx_200['counts']}", flush=True)
    print(f"[200/30] Fact in top-3: {fact_top3_200}/{len(ans_sims)} | Grounded fact: {g_fact_200}/{len(ans_sims)}", flush=True)


if __name__ == "__main__":
    run_evaluation()