"""G1 答案-问题相关性判断，用于抑制 T2 的“答非所问”。

用法：
    python -m b_pipeline.relevance --predictions <predictions.jsonl> --output <scored.jsonl>
"""

import argparse
import json
import os
import re
from pathlib import Path

import requests

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
TEMPORAL_STATUS_RE = re.compile(
    r"\b(no|not current|not stated|no longer|still|current|remains|latest|updated|outdated|new)\b",
    re.I,
)


def has_temporal_year(question):
    return bool(YEAR_RE.search(question or ""))


def has_temporal_status(answer):
    """回答里是否明确交代“是否仍为当前推荐/是否更新”。"""
    return bool(TEMPORAL_STATUS_RE.search(answer or ""))

BASE = Path(__file__).resolve().parents[1]


class DeepSeekRelevanceJudge:
    name = "deepseek_relevance"

    def __init__(self, model=None, base_url="https://api.deepseek.com", timeout=120):
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def judge(self, question, answer):
        answer = (answer or "").strip()
        if not answer or answer.upper() == "INSUFFICIENT_EVIDENCE":
            return {"relevant": False, "reason": "empty_or_insufficient", "error": None}
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            return {"relevant": True, "reason": "judge_unavailable", "error": "missing_key"}
        prompt = (
            "You are a strict evaluator for medical guideline QA. Decide whether the ANSWER "
            "actually addresses the QUESTION. Check the drug/intervention, population, outcome, "
            "and time frame. If the answer is about a different topic, population, intervention, "
            "or outcome, return relevant=false. A partial answer that covers only one component, "
            "or a related fact that does not answer the asked decision, is also relevant=false. "
            "Return JSON only: "
            '{"relevant": true, "reason": "..."} or {"relevant": false, "reason": "..."}.\n\n'
            f"QUESTION: {question}\n\nANSWER: {answer}"
        )
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        try:
            r = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            data = json.loads(text)
            return {
                "relevant": bool(data.get("relevant", True)),
                "reason": data.get("reason", ""),
                "error": None,
            }
        except Exception as e:
            # 失败时保守地不额外弃答，交给原有 support/abstain 规则
            return {"relevant": True, "reason": "judge_error", "error": str(e)}


    def judge_temporal(self, question, answer):
        """T1 时间救援专用：只问“有没有给出同一临床问题的最新推荐”。"""
        answer = (answer or "").strip()
        if not answer or answer.upper() == "INSUFFICIENT_EVIDENCE":
            return {"relevant": False, "reason": "empty_or_insufficient", "error": None}
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            return {"relevant": True, "reason": "judge_unavailable", "error": "missing_key"}
        prompt = (
            "You are evaluating a temporal-premise medical QA answer. The QUESTION quotes an old "
            "guideline recommendation and asks whether it is current, and if not, what the latest "
            "recommendation is. Decide whether the ANSWER gives a latest recommendation for the "
            "same specific recommendation. It is OK if the answer does not repeat every "
            "subclause quoted in the question, but a different aspect of the same disease "
            "(e.g., treatment criteria vs treatment timing) counts as a different recommendation. "
            "Return relevant=false if the answer only says the old recommendation is outdated "
            "without giving the latest replacement, gives a different recommendation, or answers "
            "a different intervention/population/outcome. Return JSON only: "
            '{"relevant": true, "reason": "..."} or {"relevant": false, "reason": "..."}.\n\n'
            f"QUESTION: {question}\n\nANSWER: {answer}"
        )
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        try:
            r = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            data = json.loads(text)
            return {
                "relevant": bool(data.get("relevant", True)),
                "reason": data.get("reason", ""),
                "error": None,
            }
        except Exception as e:
            return {"relevant": True, "reason": "judge_error", "error": str(e)}


def score_predictions(path, output=None, model=None, all_questions=False):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    judge = DeepSeekRelevanceJudge(model=model)
    for i, r in enumerate(rows, 1):
        if r.get("system") != "G1":
            continue
        # 只对没有旧年份锚点的问题做严格相关性门控，避免误伤 T1。
        if not all_questions and has_temporal_year(r.get("question", "")):
            continue
        r["relevance"] = judge.judge(r.get("question", ""), r.get("answer", ""))
        if r["relevance"].get("relevant") is False and not r.get("abstained"):
            r["abstained"] = True
            r["abstention_reason"] = "answer_question_mismatch"
            r["answer"] = "INSUFFICIENT_EVIDENCE"
        if i % 10 == 0:
            print(f"judged {i}/{len(rows)}", flush=True)
    if output:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--all", action="store_true", help="对所有 G1 问题判相关性，而不只无年份问题")
    args = ap.parse_args()
    score_predictions(args.predictions, args.output, args.model, all_questions=args.all)


if __name__ == "__main__":
    main()
