"""直接读取 C 的 E5 JSONL，跑 G0/G1。

不读取 TF-IDF 预测、gold 或题号映射；question_id/question/reranked 都来自 E5 文件。
G0 与 G1 共用同一份 reranked 证据和同一份生成草稿。
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .generator import get_generator
from .pipeline import answer_question
from .relevance import DeepSeekRelevanceJudge
from .verifier import LexicalVerifier, NLIVerifier


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_evidence(items, top_k=None):
    items = items or []
    if top_k:
        items = items[:top_k]
    evidence = []
    for item in items:
        evidence.append(
            {
                "chunk_id": item.get("chunk_id"),
                "text": item.get("text") or "",
                "year": item.get("year"),
                "title": item.get("title") or "",
                "org": item.get("org"),
                "source_url": item.get("source_url"),
                "version_role": item.get("version_role"),
                "score": item.get("score"),
                "rank": item.get("rank"),
                "document_id": item.get("document_id"),
                "pair_id": item.get("pair_id"),
                "outdated": item.get("outdated"),
                "citation_id": item.get("citation_id"),
                "replaces_chunk_id": item.get("replaces_chunk_id"),
            }
        )
    return evidence


def compact_verification(v):
    return {
        "claim": v.get("claim"),
        "verdict": v.get("verdict"),
        "score": v.get("score"),
        "matched_chunk_id": v.get("matched_chunk_id"),
    }


def make_sample(record, g0, g1):
    def one(pred):
        return {
            "answer": pred.get("answer"),
            "abstained": pred.get("abstained"),
            "abstention_reason": pred.get("abstention_reason"),
            "citations": pred.get("citations"),
            "claims": pred.get("claims"),
            "claim_verifications": [
                compact_verification(v) for v in (pred.get("claim_verifications") or [])
            ],
            "relevance": pred.get("relevance"),
            "temporal_relevance": pred.get("temporal_relevance"),
        }

    return {
        "question_id": record.get("question_id"),
        "question": record.get("question"),
        "evidence": [
            {
                "rank": e.get("rank"),
                "chunk_id": e.get("chunk_id"),
                "year": e.get("year"),
                "version_role": e.get("version_role"),
                "score": e.get("score"),
                "title": e.get("title"),
            }
            for e in (record.get("reranked") or [])[:3]
        ],
        "draft_answer": g0.get("draft_answer"),
        "G0": one(g0),
        "G1": one(g1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="C 提供的 E5 JSONL")
    parser.add_argument("--output", default="b_pipeline/outputs/b_e5_predictions.jsonl")
    parser.add_argument("--samples-out", default="b_pipeline/outputs/e5_samples.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--evidence-key", default="reranked", choices=["reranked", "raw"])
    parser.add_argument("--top-k", type=int, default=0, help="0 表示使用 E5 文件里的全部证据")
    parser.add_argument("--generator", default="deepseek", choices=["deepseek", "extractive", "evidence_first"])
    parser.add_argument("--verifier", default="nli", choices=["nli", "lexical"])
    parser.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--nli-threshold", type=float, default=0.67)
    parser.add_argument("--relevance-judge", action="store_true")
    args = parser.parse_args()

    records = load_jsonl(args.input)
    if args.limit:
        records = records[: args.limit]

    generator = get_generator(args.generator)
    if args.verifier == "nli":
        verifier = NLIVerifier(model_name=args.nli_model, threshold=args.nli_threshold)
    else:
        verifier = LexicalVerifier()
    judge = DeepSeekRelevanceJudge() if args.relevance_judge else None

    predictions = []
    samples = []
    counts = Counter()
    for record in records:
        qid = record.get("question_id")
        question = record.get("question") or ""
        evidence = to_evidence(record.get(args.evidence_key) or [], args.top_k)
        if not evidence:
            raise RuntimeError(f"{qid}: E5 记录没有 {args.evidence_key} 证据")

        # 只生成一次；G0/G1 必须共用这份草稿。
        draft = generator.generate(question, evidence)
        outputs = {}
        for system in ("G0", "G1"):
            pred = answer_question(
                qid,
                question,
                evidence,
                system=system,
                generator=generator,
                verifier=verifier,
                threshold=args.nli_threshold if args.verifier == "nli" else 0.5,
                relevance_judge=judge,
                draft=draft,
            )
            pred["draft_shared"] = True
            pred["evidence_source"] = {
                "file": str(Path(args.input)),
                "key": args.evidence_key,
                "benchmark_version": record.get("benchmark_version"),
                "embedding_model": record.get("embedding_model"),
            }
            predictions.append(pred)
            outputs[system] = pred
            counts[(system, bool(pred.get("abstained")))] += 1

        samples.append(make_sample(record, outputs["G0"], outputs["G1"]))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    samples_out = Path(args.samples_out)
    samples_out.parent.mkdir(parents=True, exist_ok=True)
    with open(samples_out, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "input": args.input,
                "questions": len(records),
                "predictions": len(predictions),
                "G0_answer": counts[("G0", False)],
                "G0_abstain": counts[("G0", True)],
                "G1_answer": counts[("G1", False)],
                "G1_abstain": counts[("G1", True)],
                "output": str(output),
                "samples": str(samples_out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
