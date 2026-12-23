"""TF-IDF retrieval baseline for the benchmark.

This is a reproducible, CPU-only baseline; it is not the final E5 system.
It reports:
- T1 Recall@1/5/10 by character overlap and exact chunk hit
- T1 version accuracy before/after pair-aware newest-version rerank
- T2 top-1 / max similarity distribution (no gold recall; T2 is a holdout set)
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

BASE = Path(r"E:\MSTA\自然语言处理\final")
DATA = BASE / "benchmark" / "data"
OUT = BASE / "benchmark" / "results"
K = 10


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def char_overlap(a, b):
    a, b = (a or ""), (b or "")
    if not a or not b:
        return 0.0
    matched = 0
    used = [False] * len(b)
    for ch in a:
        for i, cb in enumerate(b):
            if not used[i] and ch == cb:
                used[i] = True
                matched += 1
                break
    return matched / max(1, len(a))


def main():
    corpus = read_jsonl(DATA / "corpus.jsonl")
    pairs = read_jsonl(DATA / "pairs.jsonl")
    gold = read_jsonl(DATA / "test_gold.jsonl")
    public = read_jsonl(DATA / "test_public.jsonl")

    texts = [c.get("text") or "" for c in corpus]
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=2, max_features=150000, sublinear_tf=True
    )
    X = vectorizer.fit_transform(texts)
    qvec = vectorizer.transform([p["question"] for p in public])
    sims = linear_kernel(qvec, X)

    pair_new = {}
    for p in pairs:
        pair_new[p["pair_id"]] = p["new_chunk_id"]
    chunk_by_id = {c["chunk_id"]: c for c in corpus}

    predictions = []
    rows = []
    for i, q in enumerate(public):
        qid = q["question_id"]
        g = next(x for x in gold if x["question_id"] == qid)
        idx = np.argsort(-sims[i])[:K]

        raw = []
        for rank, j in enumerate(idx, 1):
            c = corpus[int(j)]
            raw.append(
                {
                    "rank": rank,
                    "chunk_id": c["chunk_id"],
                    "score": float(sims[i, j]),
                    "year": c.get("year"),
                    "version_role": c.get("version_role"),
                    "pair_id": c.get("pair_id"),
                    "text": c.get("text"),
                }
            )

        # pair-aware newest-version rerank: if an old chunk is retrieved and its
        # paired new chunk exists in corpus, replace/augment with the new chunk.
        reranked = []
        seen = set()
        for r in raw:
            cid = r["chunk_id"]
            if cid not in seen:
                reranked.append(r)
                seen.add(cid)
            if r.get("version_role") == "old":
                new_cid = pair_new.get(r.get("pair_id"))
                if new_cid and new_cid in chunk_by_id and new_cid not in seen:
                    c = chunk_by_id[new_cid]
                    reranked.append(
                        {
                            "rank": len(reranked) + 1,
                            "chunk_id": c["chunk_id"],
                            "score": r["score"],
                            "year": c.get("year"),
                            "version_role": c.get("version_role"),
                            "pair_id": c.get("pair_id"),
                            "text": c.get("text"),
                        }
                    )
                    seen.add(new_cid)
        reranked = reranked[:K]

        if g["category"] == "outdated_premise":
            gold_text = (g.get("gold_evidence") or [{}])[0].get("text") or ""
            gold_cid = (g.get("gold_evidence") or [{}])[0].get("chunk_id")
            gold_year = g.get("gold_year")

            def hit_at(items, k):
                return any(x["chunk_id"] == gold_cid for x in items[:k])

            def recall_at(items, k):
                return max((char_overlap(gold_text, x["text"]) for x in items[:k]), default=0.0)

            def version_acc(items):
                return bool(items and items[0].get("year") == gold_year and items[0].get("version_role") == "new")

            rows.append(
                {
                    "question_id": qid,
                    "category": g["category"],
                    "recall@1": recall_at(raw, 1),
                    "recall@5": recall_at(raw, 5),
                    "recall@10": recall_at(raw, 10),
                    "hit@1": hit_at(raw, 1),
                    "hit@5": hit_at(raw, 5),
                    "hit@10": hit_at(raw, 10),
                    "mrr": next((1.0 / x["rank"] for x in raw if x["chunk_id"] == gold_cid), 0.0),
                    "version_acc_raw": version_acc(raw),
                    "version_acc_rerank": version_acc(reranked),
                }
            )
        else:
            max_sim = max((x["score"] for x in raw), default=0.0)
            rows.append(
                {
                    "question_id": qid,
                    "category": g["category"],
                    "top1_sim": raw[0]["score"] if raw else 0.0,
                    "max_sim": max_sim,
                    "no_strong_evidence@0.20": max_sim < 0.20,
                    "no_strong_evidence@0.30": max_sim < 0.30,
                }
            )

        predictions.append({"question_id": qid, "category": g["category"], "raw": raw, "reranked": reranked})

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "retrieval_predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in predictions:
            p["raw"] = [{k: v for k, v in x.items() if k != "text"} for x in p["raw"]]
            p["reranked"] = [{k: v for k, v in x.items() if k != "text"} for x in p["reranked"]]
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # summary
    t1 = [r for r in rows if r["category"] == "outdated_premise"]
    t2 = [r for r in rows if r["category"] == "missing_evidence"]

    def avg(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    summary = {
        "n_t1": len(t1),
        "n_t2": len(t2),
        "t1_recall@1": avg(t1, "recall@1"),
        "t1_recall@5": avg(t1, "recall@5"),
        "t1_recall@10": avg(t1, "recall@10"),
        "t1_hit@1": avg(t1, "hit@1"),
        "t1_hit@5": avg(t1, "hit@5"),
        "t1_hit@10": avg(t1, "hit@10"),
        "t1_mrr": avg(t1, "mrr"),
        "t1_version_acc_raw": avg(t1, "version_acc_raw"),
        "t1_version_acc_rerank": avg(t1, "version_acc_rerank"),
        "t2_top1_sim_mean": avg(t2, "top1_sim"),
        "t2_max_sim_mean": avg(t2, "max_sim"),
        "t2_no_strong_evidence@0.20": avg(t2, "no_strong_evidence@0.20"),
        "t2_no_strong_evidence@0.30": avg(t2, "no_strong_evidence@0.30"),
        "corpus_chunks": len(corpus),
    }
    (OUT / "retrieval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fields = sorted({k for r in rows for k in r})
    with (OUT / "retrieval_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
