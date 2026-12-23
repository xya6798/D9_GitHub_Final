"""Conservative, citation-local fallback for an already scored G1 draft."""

import re


NLI_THRESHOLD = 0.67
RETRY_REASONS = {"no_core_claim_supported", "support_ratio_below_threshold"}
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
NONANSWER = re.compile(
    r"^\s*(?:insufficient evidence\b|the (?:provided )?evidence does not\b|"
    r"no (?:updated replacement|specific recommended|recommendation|cancer patient population)\b)",
    re.I,
)


def normalized_words(text):
    return re.findall(r"\w+", CITATION.sub("", text).casefold())


def apply_template_fallback(record, units, scope, verify):
    """Keep G1's decision unless its failed draft passes every fallback check.

    verify(premise, claim) returns entailment and contradiction probabilities.
    The original record is read-only; the returned decision carries the trace.
    """
    abstained = record["abstained"]
    result = {
        "question_id": record["question_id"],
        "abstained": abstained,
        "answer": record["answer"],
        "citations": record.get("citations", []),
        "original_reason": record.get("abstention_reason"),
        "triggered": False,
        "claim_checks": [],
        "scope_checks": [],
        "fallback_reason": "g1_answer_preserved" if not abstained else "original_guard_preserved",
    }
    if not abstained or result["original_reason"] not in RETRY_REASONS:
        return result

    result["triggered"] = True
    draft = record["draft_answer"]
    claims = record["claims"]
    if not claims or normalized_words(draft) != normalized_words(" ".join(c["text"] for c in claims)):
        result["fallback_reason"] = "unverified_draft_content"
        return result

    evidence = {hit["rank"]: hit for hit in record["retrieved"]}
    traceable = []
    for claim in claims:
        check = {"claim_id": claim["claim_id"], "verdict": "no_traceable_template"}
        result["claim_checks"].append(check)
        unit = units.get(claim["claim_id"])
        if unit is None or unit["citation_rank"] not in claim["citations"]:
            continue
        hit = evidence.get(unit["citation_rank"])
        if not hit or hit["chunk_id"] != unit["parent_chunk_id"]:
            continue
        spans = unit["source_spans"]
        if not spans or any(
            not (0 <= span["char_start"] < span["char_end"] <= len(hit["text"]))
            or hit["text"][span["char_start"]:span["char_end"]] != span["text"]
            for span in spans
        ):
            continue
        scores = verify(unit["nli_template"], claim["text"])
        supported = scores["entailment"] >= NLI_THRESHOLD and scores["contradiction"] < NLI_THRESHOLD
        check.update(scores, chunk_id=hit["chunk_id"], unit_id=unit["unit_id"],
                     verdict="supported" if supported else "not_supported")
        if supported:
            traceable.append((unit["citation_rank"], hit, spans))

    for requirement, spec in scope.items():
        passed = any(re.search(pattern, draft, re.I) for pattern in spec["draft_patterns"])
        basis = "explicit_draft" if passed else "missing"
        inherited = spec.get("inherited")
        if not passed and inherited and not re.search(inherited["block_if_draft"], draft, re.I):
            anchors = [hit["chunk_id"] for _, hit, spans in traceable if any(
                re.search(inherited["source"], span["text"], re.I) for span in spans
            )]
            if anchors and re.search(inherited["question"], record["question"], re.I):
                passed = True
                basis = "question_and_cited_source"
        result["scope_checks"].append({"requirement": requirement, "passed": passed, "basis": basis})
    result["scope_checks"].append({"requirement": "substantive_answer", "passed": not bool(NONANSWER.search(draft))})
    if not scope or not all(check["passed"] for check in result["scope_checks"]):
        result["fallback_reason"] = "question_scope_not_covered"
        return result
    if len(traceable) != len(claims):
        result["fallback_reason"] = "not_all_claims_supported"
        return result
    draft_ranks = {int(rank) for match in CITATION.findall(draft) for rank in match.split(",")}
    if draft_ranks != {rank for rank, _, _ in traceable}:
        result["fallback_reason"] = "unverified_inline_citation"
        return result

    citations = {}
    for rank, hit, spans in traceable:
        citation = citations.setdefault(rank, {
            "citation_id": rank, "chunk_id": hit["chunk_id"], "year": hit["year"],
            "title": hit["title"], "source_spans": [],
        })
        for span in spans:
            if span not in citation["source_spans"]:
                citation["source_spans"].append(span)
    result.update(abstained=False, answer=draft, citations=list(citations.values()),
                  fallback_reason="template_and_scope_supported")
    return result
