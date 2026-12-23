"""dev 改进实验：同一生成/核验/弃答配置，G1 用证据 A，G2 用证据 B。

约束：
- G2 只换证据：生成器、verifier、NLI 阈值、relevance judge 与 G1 完全一致；
- 两份证据各自生成草稿，不跨证据共享 draft；
- 两份文件必须覆盖同一批 question_id，题面必须一致。
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .generator import get_generator
from .pipeline import answer_question
from .relevance import DeepSeekRelevanceJudge
from .run_e5 import compact_verification, load_jsonl, to_evidence
from .verifier import LexicalVerifier, NLIVerifier


def index_by_qid(records, path):
    out = {}
    for record in records:
        qid = record.get("question_id")
        if not qid:
            raise RuntimeError(f"{path}: 存在没有 question_id 的记录")
        if qid in out:
            raise RuntimeError(f"{path}: question_id 重复 {qid}")
        out[qid] = record
    return out


def compact(pred):
    return {
        "answer": pred.get("answer"),
        "abstained": pred.get("abstained"),
        "abstention_reason": pred.get("abstention_reason"),
        "support_ratio": pred.get("support_ratio"),
        "citations": pred.get("citations"),
        "claims": pred.get("claims"),
        "claim_verifications": [
            compact_verification(v) for v in (pred.get("claim_verifications") or [])
        ],
        "relevance": pred.get("relevance"),
        "temporal_relevance": pred.get("temporal_relevance"),
    }


def evidence_preview(record, key, n=3):
    return [
        {
            "rank": e.get("rank"),
            "chunk_id": e.get("chunk_id"),
            "year": e.get("year"),
            "version_role": e.get("version_role"),
            "title": e.get("title"),
        }
        for e in (record.get(key) or [])[:n]
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-a", required=True, help="证据 A（G1）")
    parser.add_argument("--input-b", required=True, help="证据 B（G2）")
    parser.add_argument("--label-a", default="G1")
    parser.add_argument("--label-b", default="G2")
    parser.add_argument("--tag", default="dev_max1_vs_max2", help="实验标识，写入预测")
    parser.add_argument("--output", default="b_pipeline/outputs/b_experiment_predictions.jsonl")
    parser.add_argument("--samples-out", default="b_pipeline/outputs/experiment_samples.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--evidence-key", default="reranked", choices=["reranked", "raw"])
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--generator", default="deepseek", choices=["deepseek", "extractive"])
    parser.add_argument("--verifier", default="nli", choices=["nli", "lexical"])
    parser.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--nli-threshold", type=float, default=0.67)
    parser.add_argument("--relevance-judge", action="store_true")
    args = parser.parse_args()

    records_a = load_jsonl(args.input_a)
    records_b = load_jsonl(args.input_b)
    if args.limit:
        records_a = records_a[: args.limit]

    map_b = index_by_qid(records_b, args.input_b)
    qids_a = {r.get("question_id") for r in records_a}
    missing = [r.get("question_id") for r in records_a if r.get("question_id") not in map_b]
    extra = sorted(set(map_b) - qids_a)
    if missing or extra:
        raise RuntimeError(f"两份证据题号不一致: missing={missing[:10]} extra={extra[:10]}")

    generator = get_generator(args.generator)
    if args.verifier == "nli":
        verifier = NLIVerifier(model_name=args.nli_model, threshold=args.nli_threshold)
    else:
        verifier = LexicalVerifier()
    judge = DeepSeekRelevanceJudge() if args.relevance_judge else None
    threshold = args.nli_threshold if args.verifier == "nli" else 0.5

    predictions = []
    samples = []
    counts = Counter()
    evidence_sizes = Counter()
    for record_a in records_a:
        qid = record_a["question_id"]
        record_b = map_b[qid]
        if (record_a.get("question") or "") != (record_b.get("question") or ""):
            raise RuntimeError(f"{qid}: 两份证据的题面不一致")

        pair = {}
        for record, label, variant, path in (
            (record_a, args.label_a, "A", args.input_a),
            (record_b, args.label_b, "B", args.input_b),
        ):
            evidence = to_evidence(record.get(args.evidence_key) or [], args.top_k)
            if not evidence:
                raise RuntimeError(f"{qid}: {path} 没有 {args.evidence_key} 证据")
            evidence_sizes[(variant, len(evidence))] += 1
            pred = answer_question(
                qid,
                record.get("question") or "",
                evidence,
                system=label,
                generator=generator,
                verifier=verifier,
                threshold=threshold,
                relevance_judge=judge,
            )
            pred["evidence_source"] = {
                "file": str(Path(path)),
                "key": args.evidence_key,
                "variant": variant,
                "benchmark_version": record.get("benchmark_version"),
                "embedding_model": record.get("embedding_model"),
            }
            pred["experiment"] = args.tag
            predictions.append(pred)
            pair[variant] = pred
            counts[(label, bool(pred.get("abstained")))] += 1

        samples.append(
            {
                "question_id": qid,
                "question": record_a.get("question"),
                "evidence_a": evidence_preview(record_a, args.evidence_key),
                "evidence_b": evidence_preview(record_b, args.evidence_key),
                "A": compact(pair["A"]),
                "B": compact(pair["B"]),
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    samples_out = Path(args.samples_out)
    samples_out.parent.mkdir(parents=True, exist_ok=True)
    with open(samples_out, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    counts_by_system = {}
    for (label, abstained), value in counts.items():
        row = counts_by_system.setdefault(label, {"answer": 0, "abstain": 0})
        row["abstain" if abstained else "answer"] = value

    print(
        json.dumps(
            {
                "input_a": args.input_a,
                "input_b": args.input_b,
                "questions": len(records_a),
                "predictions": len(predictions),
                "label_a": {args.label_a: counts_by_system.get(args.label_a)},
                "label_b": {args.label_b: counts_by_system.get(args.label_b)},
                "evidence_sizes": {f"{v}:{n}": c for (v, n), c in sorted(evidence_sizes.items())},
                "output": str(output),
                "samples": str(samples_out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
