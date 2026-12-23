"""重放已冻结草稿的 claim 核验与弃答。

用途：在不重新调用生成模型的前提下，隔离“核验/弃答”改动的影响。
输入预测必须带 draft_answer、question、retrieved（含 text/year/chunk_id）；
相关性/时间相关性门控的弃答保持不变，只重算 claim/verify/decide。
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .abstention import decide
from .claim_extractor import citation_indices, extract_claims
from .generator import split_sentences
from .verifier import LexicalVerifier, NLIVerifier, verify_claims

KEEP_REASONS = {
    "answer_question_mismatch",
    "temporal_answer_question_mismatch",
    "generator_insufficient_evidence",
    "no_evidence",
}


def rebuild_citations(answer, evidence):
    sentences = []
    for sent in split_sentences(answer):
        idxs = [i for i in citation_indices(sent) if 1 <= i <= len(evidence)]
        sentences.append({"text": sent, "citations": idxs})
    citations = []
    for sent in sentences:
        for i in sent["citations"]:
            ev = evidence[i - 1]
            citations.append(
                {
                    "chunk_id": ev.get("chunk_id"),
                    "year": ev.get("year"),
                    "title": ev.get("title"),
                    "supporting_quote": sent["text"],
                }
            )
    return sentences, citations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--system", default=None, help="只重放某个系统，如 G2")
    parser.add_argument("--verifier", default="nli", choices=["nli", "lexical"])
    parser.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--nli-threshold", type=float, default=0.67)
    args = parser.parse_args()

    rows = [json.loads(l) for l in open(args.predictions, encoding="utf-8") if l.strip()]
    if args.system:
        rows = [r for r in rows if r.get("system") == args.system]

    if args.verifier == "nli":
        verifier = NLIVerifier(model_name=args.nli_model, threshold=args.nli_threshold)
    else:
        verifier = LexicalVerifier()

    out = []
    counts = Counter()
    changed = []
    for pred in rows:
        base_abstained = bool(pred.get("abstained"))
        base_reason = pred.get("abstention_reason")
        if base_abstained and base_reason in KEEP_REASONS:
            out.append(pred)
            counts[("kept", base_reason)] += 1
            continue

        draft = pred.get("draft_answer") or ""
        evidence = pred.get("retrieved") or []
        claims = extract_claims(draft, draft_sentences=pred.get("sentences") or [])
        for claim in claims:
            claim["chunk_ids"] = [
                evidence[i - 1]["chunk_id"]
                for i in claim.get("citations", [])
                if isinstance(i, int) and 1 <= i <= len(evidence)
            ]
        verifications = verify_claims(claims, evidence, verifier=verifier)
        decision = decide(
            claims,
            verifications,
            evidence,
            threshold=args.nli_threshold,
            question=pred.get("question"),
        )

        new = dict(pred)
        new["claims"] = claims
        new["claim_verifications"] = verifications
        new["baseline_abstained"] = base_abstained
        new["baseline_reason"] = base_reason
        new["abstained"] = bool(decision["abstain"])
        new["abstention_reason"] = decision["reason"] if decision["abstain"] else None
        new["support_ratio"] = decision["support_ratio"]
        new["newest_support_ratio"] = decision.get("newest_support_ratio")
        new["newest_year"] = decision.get("newest_year")
        new["temporal_fallback"] = bool(decision.get("temporal_fallback"))
        new["temporal_overlap"] = decision.get("temporal_overlap")
        if new["abstained"]:
            new["answer"] = "INSUFFICIENT_EVIDENCE"
            new["citations"] = []
            new["sentences"] = []
            new["format_compliance"] = 0.0
        else:
            new["answer"] = draft
            if not new.get("sentences"):
                sentences, citations = rebuild_citations(draft, evidence)
                new["sentences"] = sentences
                new["citations"] = citations
                new["replay_reconstructed_citations"] = True
        new["p0_changed"] = base_abstained != new["abstained"] or base_reason != new["abstention_reason"]
        if new["p0_changed"]:
            changed.append(
                {
                    "question_id": pred.get("question_id"),
                    "before": [base_abstained, base_reason],
                    "after": [new["abstained"], new["abstention_reason"]],
                }
            )
        counts[("answer" if not new["abstained"] else "abstain", new["abstention_reason"])] += 1
        out.append(new)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for pred in out:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "input": args.predictions,
                "system": args.system,
                "rows": len(out),
                "counts": {f"{k[0]}:{k[1]}": v for k, v in counts.items()},
                "changed_n": len(changed),
                "changed": changed,
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
