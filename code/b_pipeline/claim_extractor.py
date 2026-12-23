"""B 模块：句子拆分与 claim 抽取。

默认使用确定性句子级拆分；LLM 原子 claim 抽取留作可选适配器。
"""

import re

from .generator import split_sentences

META_RE = re.compile(
    r"^\s*(no[, ]+)?(the )?(provided |available )?evidence (does not|is insufficient|is limited|doesn't)",
    re.I,
)


def is_meta_claim(text):
    return bool(META_RE.search(text or ""))


def citation_indices(text):
    return [int(x) for x in re.findall(r"\[(\d+)\]", text or "")]


def strip_citations(text):
    return re.sub(r"\s*\[\d+\]\s*", " ", text or "").strip()


def _sentence_citations(sent, index, draft_sentences, total):
    """优先用句子文本里的 [n]；没有则从生成器返回的 sentences 继承。"""
    cites = citation_indices(sent)
    if cites or not draft_sentences:
        return cites
    target = strip_citations(sent).lower()
    for ds in draft_sentences:
        text = strip_citations((ds or {}).get("text") or "").lower()
        if text and (text in target or target in text):
            return list((ds or {}).get("citations") or [])
    if total == len(draft_sentences):
        return list((draft_sentences[index - 1] or {}).get("citations") or [])
    return []


_CLAUSE_START = re.compile(
    r"^(the|this|these|those|it|they|patients?|treatment|therapy|screening|diagnosis|"
    r"surgery|monitoring|use|avoid|consider|a|an)\b",
    re.I,
)
_CLAUSE_VERB = re.compile(
    r"\b(is|are|was|were|recommend\w*|use\w*|perform\w*|offer\w*|consider\w*|"
    r"continue\w*|avoid\w*|start\w*|stop\w*|monitor\w*|treat\w*|screen\w*|"
    r"diagnos\w*|receiv\w*|require\w*|remain\w*|ha(?:ve|s))\b",
    re.I,
)


def _is_clause(text):
    return bool(_CLAUSE_START.search(text)) and bool(_CLAUSE_VERB.search(text))


def split_atomic_sentence(text, min_words=4, and_min_words=18):
    """确定性原子拆分：分号、对比连词、以及长句里的“and + 完整分句”。

    不拆剂量、数值枚举和省略主语的并列动词，避免产生无法核验的碎片。
    """
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    raw_parts = re.split(r"\s*;\s*|,\s*(?:but|whereas|while)\s+", text, flags=re.I)
    out = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(part.split()) < and_min_words:
            out.append(part)
            continue
        chunks = re.split(r",?\s+and\s+", part, flags=re.I)
        if len(chunks) == 1:
            out.append(part)
            continue
        buffer = chunks[0]
        for nxt in chunks[1:]:
            if _is_clause(nxt) and len(buffer.split()) >= min_words:
                out.append(buffer)
                buffer = nxt
            else:
                buffer = buffer.rstrip(" ,") + " and " + nxt
        out.append(buffer)

    cleaned = []
    for part in out:
        part = part.strip(" ,;")
        if not part:
            continue
        if len(part.split()) < min_words and cleaned:
            cleaned[-1] = cleaned[-1].rstrip(" ,;") + "; " + part
        else:
            cleaned.append(part)
    return cleaned or [text]


def extract_claims(answer, draft_sentences=None):
    sentences = split_sentences(answer)
    claims = []
    for i, sent in enumerate(sentences, 1):
        text = strip_citations(sent)
        if not text or is_meta_claim(text):
            continue
        citations = _sentence_citations(sent, i, draft_sentences, len(sentences))
        parts = split_atomic_sentence(text)
        for j, part in enumerate(parts, 1):
            claims.append(
                {
                    "claim_id": f"c{len(claims) + 1}",
                    "text": part,
                    "citations": list(citations),
                    "source_sentence_id": f"s{i}",
                    "atomic_index": j,
                    "method": "atomic_split" if len(parts) > 1 else "sentence_fallback",
                }
            )
    return claims


def extract_claims_llm(answer):
    """Optional adapter; requires the same DeepSeek setup as the generator."""
    raise NotImplementedError(
        "LLM claim extraction is not enabled in the offline mock. "
        "Use extract_claims() or wire DeepSeekGenerator's client here."
    )
