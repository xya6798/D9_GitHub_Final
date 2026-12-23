"""B 模块：claim 核验。

默认 LexicalVerifier 不依赖模型，用于离线冒烟；
NLIVerifier 是 sentence-transformers + DeBERTa 的适配器，缺少依赖时自动回退。
"""

import os
import re
from typing import Dict, List

from .claim_extractor import citation_indices
from .generator import split_sentences, words

NEGATIONS = {"not", "no", "never", "none", "without", "cannot", "contraindicated"}


def _negation(text):
    return bool(NEGATIONS & set(words(text)))


class LexicalVerifier:
    name = "lexical_mock"

    def verify(self, claim, evidence_text):
        cw = set(words(claim))
        ew = set(words(evidence_text))
        if not cw or not ew:
            return "uncertain", 0.0
        overlap = len(cw & ew) / max(1, len(cw))
        # 粗略的否定冲突：claim 与 evidence 一个否定一个不否定
        if _negation(claim) != _negation(evidence_text) and overlap >= 0.3:
            return "contradicted", overlap
        if overlap >= 0.55:
            return "supported", overlap
        if overlap >= 0.30:
            return "uncertain", overlap
        return "unsupported", overlap


def lexical_overlap(claim, evidence_text):
    cw = set(words(claim))
    ew = set(words(evidence_text))
    return len(cw & ew) / max(1, len(cw))


def best_evidence_sentence(claim, evidence_text, context=1):
    """从长 chunk 中选与 claim 最相关的一句，并带前后文，避免丢失 section 语境。"""
    sentences = split_sentences(evidence_text or "")
    if len(sentences) <= 1:
        return evidence_text or ""
    cw = set(words(claim))
    scores = [len(cw & set(words(s))) / max(1, len(cw)) for s in sentences]
    idx = max(range(len(sentences)), key=lambda i: (scores[i], -len(sentences[i])))
    start = max(0, idx - context)
    end = min(len(sentences), idx + context + 1)
    return " ".join(sentences[start:end])


class NLIVerifier:
    """Lazy adapter; label order must be checked against the model config."""

    name = "nli_deberta"

    def __init__(self, model_name=None, fallback=True, threshold=0.5, lexical_threshold=0.8):
        self.model_name = model_name or os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
        self.fallback = LexicalVerifier() if fallback else None
        self.threshold = float(threshold)
        self.lexical_threshold = float(lexical_threshold)
        self._model = None
        self._tokenizer = None
        self._labels = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            return
        except ImportError:
            pass
        # 没有 sentence-transformers 时，直接用 transformers + torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        id2label = self._model.config.id2label
        self._labels = [str(id2label[i]).lower() for i in range(len(id2label))]

    def _label(self, name):
        name = name.lower()
        if "contradict" in name:
            return "contradicted"
        if "entail" in name:
            return "supported"
        return "uncertain"

    def _predict_proba(self, claim, premise):
        self._load()
        if self._tokenizer is None:
            row = self._model.predict([(premise, claim)])[0]
            return {
                "contradicted": float(row[0]),
                "supported": float(row[1]),
                "uncertain": float(row[2]),
            }
        import torch

        inputs = self._tokenizer(
            premise,
            claim,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).tolist()
        result = {"contradicted": 0.0, "supported": 0.0, "uncertain": 0.0}
        for label, prob in zip(self._labels, probs):
            result[self._label(label)] = float(prob)
        return result

    def predict_proba(self, claim, evidence_text):
        return self._predict_proba(claim, best_evidence_sentence(claim, evidence_text))

    def verify_premise(self, claim, premise):
        try:
            probs = self._predict_proba(claim, premise)
            if probs["contradicted"] >= self.threshold:
                return "contradicted", probs["contradicted"]
            if probs["supported"] >= self.threshold:
                return "supported", probs["supported"]
            # OCR/改写导致 NLI neutral，但词面高度重合时仍判支持；
            # 0.8 在 dev 校准对上对 50 个负例为 0 误报。
            overlap = lexical_overlap(claim, premise)
            if overlap >= self.lexical_threshold and _negation(claim) == _negation(premise):
                return "supported", overlap
            return "uncertain", probs["supported"]
        except Exception:
            if self.fallback is None:
                raise
            return self.fallback.verify(claim, premise)

    def verify(self, claim, evidence_text):
        return self.verify_premise(claim, best_evidence_sentence(claim, evidence_text))


def _best_match(claim_text, candidates, verifier, premise_ids=None):
    best = None
    for ev in candidates:
        status, score = verifier.verify(claim_text, ev.get("text") or "")
        rank = {"supported": 3, "uncertain": 2, "contradicted": 1, "unsupported": 0}[status]
        # 同级取更高分，避免“先到先得”压掉更贴切的证据。
        if best is None or (rank, score) > (best[0], best[2]):
            best = (rank, status, score, ev, premise_ids or [ev.get("chunk_id")])
    return best


def _adjacent(ev, candidates, k=2):
    """同文档、排名相邻的 chunk；用于给被引 chunk 补上下文。"""
    title = ev.get("title")
    rank = ev.get("rank") or 0
    same = [
        e
        for e in candidates
        if e.get("chunk_id") != ev.get("chunk_id") and (not title or e.get("title") == title)
    ]
    same.sort(key=lambda e: abs((e.get("rank") or 0) - rank))
    return same[:k]


def _premise_for(claim_text, chunks):
    parts = []
    for ev in chunks:
        sent = best_evidence_sentence(claim_text, ev.get("text") or "", context=1)
        if sent:
            parts.append(sent)
    return " ".join(parts)


def verify_claims(claims, evidence, verifier=None):
    verifier = verifier or LexicalVerifier()
    out = []
    for claim in claims:
        # 核验时允许命中任意检索证据；citation 本身另算 precision。
        candidates = [ev for ev in evidence if ev.get("text")]
        if not candidates:
            out.append(
                {
                    "claim_id": claim["claim_id"],
                    "status": "unsupported",
                    "evidence_chunk_ids": [],
                    "evidence_year": None,
                    "score": 0.0,
                    "reason": "no_evidence_text",
                }
            )
            continue
        cited_ids = set(claim.get("chunk_ids") or [])
        cited = [ev for ev in candidates if ev.get("chunk_id") in cited_ids]
        best = None
        # 1) 多证据 premise：被引 chunk + 同文档相邻 chunk，拼成一段再送 NLI。
        anchor = cited[0] if cited else candidates[0]
        group = [anchor] + _adjacent(anchor, candidates, 2)
        if len(group) > 1 and hasattr(verifier, "verify_premise"):
            premise = _premise_for(claim["text"], group)
            status, score = verifier.verify_premise(claim["text"], premise)
            rank = {"supported": 3, "uncertain": 2, "contradicted": 1, "unsupported": 0}[status]
            best = (rank, status, score, anchor, [e.get("chunk_id") for e in group])
        # 2) 被引 chunk 单条核验。
        if cited and (best is None or best[0] < 3):
            candidate = _best_match(claim["text"], cited, verifier)
            if candidate is not None and (best is None or (candidate[0], candidate[2]) > (best[0], best[2])):
                best = candidate
        # 3) 全证据兜底。
        if best is None or best[0] < 3:
            candidate = _best_match(claim["text"], candidates, verifier)
            if candidate is not None and (best is None or (candidate[0], candidate[2]) > (best[0], best[2])):
                best = candidate
        _, status, score, ev, premise_ids = best
        out.append(
            {
                "claim_id": claim["claim_id"],
                "status": status,
                "evidence_chunk_ids": [ev.get("chunk_id")],
                "premise_chunk_ids": premise_ids if len(premise_ids) > 1 else [],
                "evidence_year": ev.get("year"),
                "score": round(score, 4),
                "reason": f"{verifier.name}",
            }
        )
    return out


def verifier_from_name(name="lexical"):
    if name in {"lexical", "mock"}:
        return LexicalVerifier()
    if name == "nli":
        return NLIVerifier()
    raise ValueError(f"unknown verifier: {name}")
