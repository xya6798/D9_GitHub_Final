"""Offline B pipeline smoke run.

Usage (from project root):
    python -m b_pipeline.run_mock
    python -m b_pipeline.run_mock --limit 5

It uses the existing TF-IDF retrieval predictions as evidence and an
extractive generator, so it runs without API keys or a GPU.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .generator import ExtractiveGenerator, get_generator
from .pipeline import answer_question
from .relevance import DeepSeekRelevanceJudge
from .verifier import NLIVerifier, verifier_from_name

BASE = Path(__file__).resolve().parents[1]
BENCH = BASE / "benchmark"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--generator", default="extractive", choices=["extractive", "deepseek"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--verifier", default="lexical", choices=["lexical", "nli"])
    ap.add_argument("--nli-model", default=None)
    ap.add_argument("--nli-threshold", type=float, default=0.5)
    ap.add_argument("--evidence-mode", default="tfidf")
    ap.add_argument("--relevance-judge", action="store_true", help="G1 对无年份问题启用 DeepSeek 相关性弃答")
    ap.add_argument("--blind", action="store_true", help="use benchmark/blind q_xxx questions and output blind ids")
    ap.add_argument("--output", default=str(BASE / "b_pipeline" / "outputs" / "b_mock_predictions.jsonl"))
    args = ap.parse_args()

    corpus = {c["chunk_id"]: c for c in read_jsonl(BENCH / "data" / "corpus.jsonl")}
    preds = {p["question_id"]: p for p in read_jsonl(BENCH / "results" / "retrieval_predictions.jsonl")}
    gold = {g["question_id"]: g for g in read_jsonl(BENCH / "data" / "test_gold.jsonl")}

    if args.blind:
        blind = read_jsonl(BENCH / "blind" / "test_public.jsonl")
        qmap = json.loads((BENCH / "private" / "qid_map.json").read_text(encoding="utf-8"))
        tasks = [
            (b["question_id"], qmap[b["question_id"]]["original_question_id"], b["question"])
            for b in blind
        ]
    else:
        public = read_jsonl(BENCH / "data" / "test_public.jsonl")
        tasks = [(x["question_id"], x["question_id"], x["question"]) for x in public]

    if args.limit:
        tasks = tasks[: args.limit]

    if args.generator == "deepseek":
        gen = get_generator("deepseek")
        if args.model:
            gen.model = args.model
        mode = f"{args.evidence_mode}_baseline"
    else:
        gen = ExtractiveGenerator(max_sentences=3)
        mode = "B_mock_extractive"
    generator = gen
    if args.verifier == "nli":
        verifier = NLIVerifier(model_name=args.nli_model, threshold=args.nli_threshold)
    else:
        verifier = verifier_from_name("lexical")
    relevance_judge = DeepSeekRelevanceJudge() if args.relevance_judge else None
    outputs = []
    for out_qid, orig_qid, question in tasks:
        raw = (preds.get(orig_qid) or {}).get("raw", [])[:5]
        evidence = []
        for r in raw:
            c = corpus.get(r["chunk_id"])
            if not c:
                continue
            evidence.append(
                {
                    "chunk_id": c["chunk_id"],
                    "text": c.get("text"),
                    "year": c.get("year"),
                    "title": c.get("title"),
                }
            )
        for system in ("G0", "G1"):
            out = answer_question(
                out_qid,
                question,
                evidence,
                system=system,
                generator=generator,
                verifier=verifier,
                threshold=0.5,
                relevance_judge=relevance_judge,
            )
            out["mode"] = mode
            out["_category"] = (gold.get(orig_qid) or {}).get("category")
            out["_orig_qid"] = orig_qid
            outputs.append(out)

    by = Counter()
    for o in outputs:
        by[(o["system"], o["_category"], o["abstained"])] += 1
    for o in outputs:
        if args.blind:
            o.pop("_category", None)
            o.pop("_orig_qid", None)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for o in outputs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    print(json.dumps({
        "n_questions": len(tasks),
        "n_predictions": len(outputs),
        "breakdown": {f"{k[0]}|{k[1]}|abstain={k[2]}": v for k, v in sorted(by.items())},
        "output": str(out_path),
        "note": "DeepSeek on TF-IDF evidence; still a retrieval-baseline run, not E5 final." if args.generator == "deepseek" else "Extractive mock; not G0/G1 LLM results.",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
