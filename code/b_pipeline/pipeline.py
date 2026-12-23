"""B 模块：G0/G1 单题流水线。"""

import re

from .abstention import decide
from .claim_extractor import extract_claims
from .relevance import has_temporal_status
from .verifier import verify_claims

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _format_compliance(sentences):
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if s.get("citations"))
    return cited / len(sentences)


def _mark_abstained(result, reason):
    """弃答时清空草稿引用，避免把未采用的引用算成幻觉引用。"""
    result["abstained"] = True
    result["abstention_reason"] = reason
    result["answer"] = "INSUFFICIENT_EVIDENCE"
    result["citations"] = []
    result["sentences"] = []
    result["format_compliance"] = 0.0
    return result


def answer_question(
    question_id,
    question,
    evidence,
    system="G1",
    generator=None,
    verifier=None,
    threshold=0.5,
    relevance_judge=None,
    draft=None,
):
    if generator is None:
        raise ValueError("generator is required")
    # G0/G1 需要共用同一份生成草稿；传入 draft 时不再重复调用模型。
    if draft is None:
        draft = generator.generate(question, evidence)
    sentences = draft.get("sentences") or []
    citations = draft.get("citations") or []
    result = {
        "question_id": question_id,
        "system": system,
        "question": question,
        "draft_answer": draft.get("answer"),
        "answer": draft.get("answer"),
        "abstained": False,
        "abstention_reason": None,
        "claims": [],
        "claim_verifications": [],
        "citations": citations,
        "sentences": sentences,
        "retrieved": [
            {
                "chunk_id": e.get("chunk_id"),
                "text": e.get("text"),
                "year": e.get("year"),
                "title": e.get("title"),
                "rank": i,
                "score": e.get("score"),
                "version_role": e.get("version_role"),
                "pair_id": e.get("pair_id"),
                "org": e.get("org"),
            }
            for i, e in enumerate(evidence, 1)
        ],
        "format_compliance": _format_compliance(sentences),
        "generator": getattr(generator, "name", generator.__class__.__name__),
        "verifier": getattr(verifier, "name", None),
        "selected_quotes": draft.get("selected_quotes") or [],
        "quote_violations": draft.get("quote_violations"),
        "errors": [],
    }

    if system == "G0":
        # G0 has no verification/abstention by design.
        return result

    if relevance_judge is not None and not draft.get("insufficient") and not YEAR_RE.search(question or ""):
        rel = relevance_judge.judge(question, draft.get("answer") or "")
        result["relevance"] = rel
        if rel.get("relevant") is False:
            return _mark_abstained(result, "answer_question_mismatch")

    if draft.get("insufficient"):
        return _mark_abstained(result, "generator_insufficient_evidence")

    claims = extract_claims(draft.get("answer") or "", draft_sentences=sentences)
    for claim in claims:
        claim["chunk_ids"] = [
            evidence[i - 1]["chunk_id"]
            for i in claim.get("citations", [])
            if isinstance(i, int) and 1 <= i <= len(evidence)
        ]
    verifications = verify_claims(claims, evidence, verifier=verifier)
    decision = decide(claims, verifications, evidence, threshold=threshold, question=question)

    result["claims"] = claims
    result["claim_verifications"] = verifications
    result["abstained"] = bool(decision["abstain"])
    result["abstention_reason"] = decision["reason"]
    result["support_ratio"] = decision["support_ratio"]
    result["newest_support_ratio"] = decision.get("newest_support_ratio")
    result["newest_year"] = decision["newest_year"]
    result["temporal_fallback"] = bool(decision.get("temporal_fallback"))
    result["temporal_overlap"] = decision.get("temporal_overlap")

    if (
        relevance_judge is not None
        and hasattr(relevance_judge, "judge_temporal")
        and not result["abstained"]
        and YEAR_RE.search(question or "")
    ):
        answer = draft.get("answer") or ""
        rel = relevance_judge.judge_temporal(question, answer)
        result["temporal_relevance"] = rel
        # 明确说“仍当前/不再当前/最新推荐”的回答保留，避免误伤 q_038 这类正确回答；
        # 只给相邻推荐、完全不回答“是否仍当前”的（如 q_004）弃答。
        if rel.get("relevant") is False and not has_temporal_status(answer):
            result["abstained"] = True
            result["abstention_reason"] = "temporal_answer_question_mismatch"
            result["answer"] = "INSUFFICIENT_EVIDENCE"

    if result["abstained"]:
        result["answer"] = "INSUFFICIENT_EVIDENCE"
        # 弃答时不应保留草稿的引用与句子，否则会被当成幻觉引用。
        result["citations"] = []
        result["sentences"] = []
        result["format_compliance"] = 0.0
    return result
