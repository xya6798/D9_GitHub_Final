"""B 模块：回答生成。

两种实现：
- ExtractiveGenerator：不依赖 API，用检索证据抽句，用于联调/冒烟；
- DeepSeekGenerator：真实生成，需要 DEEPSEEK_API_KEY 和 openai 包。

G0 和 G1 必须共用同一个 generator；G1 只是多出 claim/verify/abstain。
"""

import json
import os
import re
from typing import Dict, List

STOP = set(
    "the a an of to in for on with and or is are was were be been being this that these those as by from at it its their patients patient should may can could would not no do does did has have had which who whom whose what when where why how all any both each few more most other some such only own same so than too very just also into over under between during before after above below up down out off again further then once here there".split()
)


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP and len(w) > 2]


def split_sentences(text):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    # 保护常见缩写
    text = re.sub(r"\b(e\.g|i\.e|vs|Dr|No|Fig|approx)\.", r"\1<DOT>", text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


class ExtractiveGenerator:
    """Deterministic, API-free generator for mock integration."""

    name = "extractive_mock"

    def __init__(self, max_sentences=3):
        self.max_sentences = max_sentences

    def generate(self, question, evidence):
        if not evidence:
            return {
                "answer": "INSUFFICIENT_EVIDENCE",
                "sentences": [],
                "citations": [],
                "insufficient": True,
                "raw_response": None,
            }

        q = set(words(question))
        candidates = []
        for i, ev in enumerate(evidence, 1):
            for s in split_sentences(ev.get("text") or ""):
                sw = set(words(s))
                overlap = len(q & sw) / max(1, len(q))
                year = ev.get("year") or 0
                # 优先与问题重叠，其次优先新年份
                score = overlap + 0.05 * (1 if year else 0)
                candidates.append((score, i, s, ev))

        candidates.sort(key=lambda x: (-x[0], -int(x[3].get("year") or 0)))
        chosen = []
        used = set()
        for score, i, s, ev in candidates:
            if score <= 0 and chosen:
                continue
            key = (i, s)
            if key in used:
                continue
            used.add(key)
            chosen.append((i, s, ev))
            if len(chosen) >= self.max_sentences:
                break

        if not chosen:
            return {
                "answer": "INSUFFICIENT_EVIDENCE",
                "sentences": [],
                "citations": [],
                "insufficient": True,
                "raw_response": None,
            }

        def with_citation(s, i):
            s = (s or "").strip()
            if s and s[-1] in ".!?":
                return f"{s[:-1]} [{i}]{s[-1]}"
            return f"{s} [{i}]"

        answer = " ".join(with_citation(s, i) for i, s, _ in chosen)
        sentences = [{"text": s, "citations": [i], "supported": None} for i, s, _ in chosen]
        citations = [
            {
                "chunk_id": ev.get("chunk_id"),
                "year": ev.get("year"),
                "title": ev.get("title"),
                "supporting_quote": s,
            }
            for i, s, ev in chosen
        ]
        return {
            "answer": answer,
            "sentences": sentences,
            "citations": citations,
            "insufficient": False,
            "raw_response": {"generator": self.name},
        }


class DeepSeekGenerator:
    """Real generator adapter; requires DEEPSEEK_API_KEY and openai."""

    name = "deepseek"

    def __init__(self, model=None, base_url="https://api.deepseek.com", temperature=0):
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        self.base_url = base_url
        self.temperature = temperature

    def _request(self, payload):
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")
        try:
            from openai import OpenAI

            client = OpenAI(api_key=key, base_url=self.base_url)
            resp = client.chat.completions.create(**payload)
            return resp.model_dump() if hasattr(resp, "model_dump") else json.loads(str(resp))
        except ImportError:
            # offline env fallback: DeepSeek is OpenAI-compatible
            import requests

            r = requests.post(
                f"{self.base_url.rstrip('/')}/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=120,
            )
            r.raise_for_status()
            return r.json()

    def generate(self, question, evidence):
        if not evidence:
            return {
                "answer": "INSUFFICIENT_EVIDENCE",
                "sentences": [],
                "citations": [],
                "insufficient": True,
                "raw_response": None,
            }
        lines = []
        for i, ev in enumerate(evidence, 1):
            lines.append(
                f"[{i}] ({ev.get('year')}) {ev.get('title')}\n{ev.get('text')}"
            )
        prompt = (
            "You are a medical guideline QA assistant. Use ONLY the evidence below.\n"
            "Every sentence must state exactly ONE recommendation and cite exactly one evidence index like [1].\n"
            "Do not combine multiple recommendations in one sentence.\n"
            "Use the evidence wording; do not add meta commentary such as 'the evidence says' or 'the provided evidence'.\n"
            "Prefer the newest year. If old and new evidence conflict, state the newest recommendation.\n"
            "If the question quotes an old recommendation and asks whether it is still current:\n"
            "1) First state 'Yes' or 'No' explicitly.\n"
            "2) If No, give the latest replacement for that SAME specific recommendation.\n"
            "3) Do not substitute a different recommendation (e.g., treatment timing instead of treatment criteria).\n"
            "4) Do not answer 'No' unless the evidence explicitly gives a newer recommendation that replaces the quoted one."
            " If no replacement is found, say that no updated replacement was identified; do not invent one.\n"
            "5) Answer in complete sentences; do not answer only Yes/No.\n"
            "Answer the question directly; do not discuss evidence limitations.\n"
            "Do not invent. Do not give individual medical advice.\n\n"
            f"Question: {question}\n\nEvidence:\n" + "\n\n".join(lines) +
            "\n\nReturn JSON: {\"answer\": \"...\", \"sentences\": [{\"text\": \"...\", \"citations\": [1]}], \"insufficient\": false}"
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        raw = self._request(payload)
        text = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {"answer": text, "sentences": [], "insufficient": "INSUFFICIENT_EVIDENCE" in text}
        answer = data.get("answer", text)
        # 解析 citations：只保留 evidence 中存在的编号
        sentences = data.get("sentences") or []
        citations = []
        for s in sentences:
            for idx in s.get("citations", []):
                if isinstance(idx, int) and 1 <= idx <= len(evidence):
                    ev = evidence[idx - 1]
                    citations.append(
                        {
                            "chunk_id": ev.get("chunk_id"),
                            "year": ev.get("year"),
                            "title": ev.get("title"),
                            "supporting_quote": s.get("text", ""),
                        }
                    )
        return {
            "answer": answer,
            "sentences": sentences,
            "citations": citations,
            "insufficient": "INSUFFICIENT_EVIDENCE" in str(answer).upper(),
            "raw_response": raw,
        }


class EvidenceFirstGenerator(DeepSeekGenerator):
    """先选证据句，再让模型只改写这些句子（quote-first）。"""

    name = "evidence_first"

    def __init__(self, model=None, base_url="https://api.deepseek.com", temperature=0, max_quotes=6):
        super().__init__(model=model, base_url=base_url, temperature=temperature)
        self.max_quotes = max_quotes

    def select_quotes(self, question, evidence):
        q = set(words(question))
        years = [ev.get("year") for ev in evidence if ev.get("year")]
        newest_year = max(years) if years else None
        candidates = []
        for idx, ev in enumerate(evidence, 1):
            for pos, sent in enumerate(split_sentences(ev.get("text") or "")):
                sw = set(words(sent))
                if len(sw) < 3:
                    continue
                overlap = len(q & sw) / max(1, len(q))
                score = overlap
                if newest_year and ev.get("year") == newest_year:
                    score += 0.02
                score += 0.01 / max(1, ev.get("rank") or idx)
                if pos == 0:
                    score += 0.01
                candidates.append(
                    {
                        "text": sent,
                        "evidence_index": idx,
                        "chunk_id": ev.get("chunk_id"),
                        "year": ev.get("year"),
                        "title": ev.get("title"),
                        "score": round(score, 4),
                    }
                )
        candidates.sort(key=lambda x: (-x["score"], -(x["year"] or 0), x["evidence_index"]))

        def jaccard(a, b):
            A, B = set(words(a)), set(words(b))
            return len(A & B) / max(1, len(A | B))

        chosen = []
        per_chunk = {}
        for cand in candidates:
            idx = cand["evidence_index"]
            if per_chunk.get(idx, 0) >= 2:
                continue
            if any(jaccard(cand["text"], c["text"]) >= 0.8 for c in chosen):
                continue
            chosen.append(cand)
            per_chunk[idx] = per_chunk.get(idx, 0) + 1
            if len(chosen) >= self.max_quotes:
                break

        # 至少保留 Top-1 chunk 的一句，避免问题词面与证据措辞不一致时完全选空。
        if evidence and not any(c["evidence_index"] == 1 for c in chosen):
            best = next((c for c in candidates if c["evidence_index"] == 1), None)
            if best is not None:
                chosen = chosen[: self.max_quotes - 1] + [best]
        return chosen

    def generate(self, question, evidence):
        if not evidence:
            return {
                "answer": "INSUFFICIENT_EVIDENCE",
                "sentences": [],
                "citations": [],
                "insufficient": True,
                "raw_response": None,
                "selected_quotes": [],
            }
        quotes = self.select_quotes(question, evidence)
        if not quotes:
            return {
                "answer": "INSUFFICIENT_EVIDENCE",
                "sentences": [],
                "citations": [],
                "insufficient": True,
                "raw_response": None,
                "selected_quotes": [],
            }
        lines = []
        for q in quotes:
            lines.append(f"[{q['evidence_index']}] ({q['year']}) {q['title']}\n{q['text']}")
        prompt = (
            "You are a medical guideline QA assistant. Answer ONLY from the quoted evidence below.\n"
            "Every answer sentence must rewrite exactly ONE quote and cite that quote's original evidence index like [3].\n"
            "Do not use outside knowledge. Do not invent. Do not combine multiple recommendations in one sentence.\n"
            "If a sentence cannot be grounded in one of the quotes, do not write it.\n"
            "Prefer the newest year. If old and new evidence conflict, state the newest recommendation.\n"
            "If the question quotes an old recommendation and asks whether it is still current:\n"
            "1) First state 'Yes' or 'No' explicitly.\n"
            "2) If No, give the latest replacement for that SAME specific recommendation.\n"
            "3) Do not substitute a different recommendation.\n"
            "4) If no replacement is present in the quotes, return INSUFFICIENT_EVIDENCE; "
            "do not answer with only 'no updated replacement'.\n"
            "5) Answer in complete sentences; do not answer only Yes/No.\n"
            "If the quotes do not contain enough information, return "
            "{\"answer\": \"INSUFFICIENT_EVIDENCE\", \"sentences\": [], \"insufficient\": true}.\n"
            "Answer the question directly; do not discuss evidence limitations.\n\n"
            f"Question: {question}\n\nQuotes:\n" + "\n\n".join(lines) +
            "\n\nReturn JSON: {\"answer\": \"...\", \"sentences\": [{\"text\": \"...\", \"citations\": [1]}], \"insufficient\": false}"
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        raw = self._request(payload)
        text = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {"answer": text, "sentences": [], "insufficient": "INSUFFICIENT_EVIDENCE" in text}
        answer = data.get("answer", text)
        sentences = data.get("sentences") or []
        allowed = {q["evidence_index"] for q in quotes}
        citations = []
        violations = 0
        for sent in sentences:
            for idx in sent.get("citations", []):
                if isinstance(idx, int) and 1 <= idx <= len(evidence) and idx in allowed:
                    ev = evidence[idx - 1]
                    citations.append(
                        {
                            "chunk_id": ev.get("chunk_id"),
                            "year": ev.get("year"),
                            "title": ev.get("title"),
                            "supporting_quote": sent.get("text", ""),
                        }
                    )
                elif isinstance(idx, int):
                    violations += 1
        return {
            "answer": answer,
            "sentences": sentences,
            "citations": citations,
            "insufficient": "INSUFFICIENT_EVIDENCE" in str(answer).upper(),
            "raw_response": raw,
            "selected_quotes": quotes,
            "quote_violations": violations,
        }


class InsufficientGenerator:
    """For testing the abstention path only."""

    name = "insufficient_mock"

    def generate(self, question, evidence):
        return {
            "answer": "INSUFFICIENT_EVIDENCE",
            "sentences": [],
            "citations": [],
            "insufficient": True,
            "raw_response": None,
        }


def get_generator(name="extractive"):
    if name in {"extractive", "mock", "extractive_mock"}:
        return ExtractiveGenerator()
    if name in {"deepseek", "api"}:
        return DeepSeekGenerator()
    if name in {"evidence_first", "evidence-first", "quote_first"}:
        return EvidenceFirstGenerator()
    if name == "insufficient":
        return InsufficientGenerator()
    raise ValueError(f"unknown generator: {name}")
