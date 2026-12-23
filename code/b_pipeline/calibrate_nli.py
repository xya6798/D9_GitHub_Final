"""构建 dev NLI 校准对并选择 supported 阈值。

用法（项目根目录）：
    python -m b_pipeline.calibrate_nli --build
    python -m b_pipeline.calibrate_nli --model cross-encoder/nli-deberta-v3-base

数据只来自 benchmark/data/dev.jsonl 和 corpus.jsonl，不使用 test_gold。
"""

import argparse
import json
import random
from pathlib import Path

from .claim_extractor import strip_citations
from .generator import split_sentences, words
from .verifier import NLIVerifier

BASE = Path(__file__).resolve().parents[1]
BENCH = BASE / "benchmark"
OUT_DIR = BASE / "b_pipeline" / "calibration"
PAIRS_PATH = OUT_DIR / "dev_nli_pairs.jsonl"
SCORES_PATH = OUT_DIR / "dev_nli_scores.jsonl"
REPORT_PATH = OUT_DIR / "nli_calibration_report.json"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _clean_claim(text):
    text = strip_citations(text)
    return text if len(words(text)) >= 4 else ""


def build_pairs():
    dev = read_jsonl(BENCH / "data" / "dev.jsonl")
    corpus = read_jsonl(BENCH / "data" / "corpus.jsonl")
    by_id = {c["chunk_id"]: c for c in corpus}
    t1 = [x for x in dev if x["category"] == "outdated_premise"]
    t2 = [x for x in dev if x["category"] == "missing_evidence"]
    rng = random.Random(42)

    positives = []

    def add_positive(claim, ev, source, qid):
        claim = _clean_claim(claim)
        if not claim or not ev or not ev.get("text"):
            return
        positives.append(
            {
                "question_id": qid,
                "claim": claim,
                "evidence_chunk_id": ev["chunk_id"],
                "evidence_text": ev["text"],
                "label": "supported",
                "source": source,
            }
        )

    # 1) gold answer -> gold evidence
    for item in t1:
        ev = (item.get("gold_evidence") or [None])[0]
        for sent in split_sentences(item.get("gold_answer") or ""):
            add_positive(sent, ev, "dev_gold_answer", item["question_id"])

    # 2) gold evidence 原句 -> 同一 evidence（直接引用，标签可靠）
    for item in t1:
        ev = (item.get("gold_evidence") or [None])[0]
        for sent in split_sentences((ev or {}).get("text") or "")[:2]:
            add_positive(sent, ev, "dev_gold_evidence_quote", item["question_id"])

    # 去重，保留 50 条正例
    seen = set()
    uniq_pos = []
    for p in positives:
        key = (p["claim"], p["evidence_chunk_id"])
        if key in seen:
            continue
        seen.add(key)
        uniq_pos.append(p)
    positives = uniq_pos[:50]

    # 3) 负例：同一 society 的其他文档 chunk（hard negative）
    def hard_negative(item, gold_ids):
        same = [
            c
            for c in corpus
            if c.get("society") == item.get("society")
            and c["chunk_id"] not in gold_ids
            and c.get("text")
        ]
        pool = same or [c for c in corpus if c["chunk_id"] not in gold_ids and c.get("text")]
        return rng.choice(pool)

    negatives = []
    t1_claims = []
    for item in t1:
        gold_ids = {e["chunk_id"] for e in (item.get("gold_evidence") or [])}
        for sent in split_sentences(item.get("gold_answer") or ""):
            claim = _clean_claim(sent)
            if claim:
                t1_claims.append((claim, item, gold_ids))
    for claim, item, gold_ids in t1_claims:
        ev = hard_negative(item, gold_ids)
        negatives.append(
            {
                "question_id": item["question_id"],
                "claim": claim,
                "evidence_chunk_id": ev["chunk_id"],
                "evidence_text": ev["text"],
                "label": "not_supported",
                "source": "dev_hard_negative",
            }
        )

    # 4) T2 holdout 的 gold answer 对剩余 corpus：应不支持
    for item in t2:
        for sent in split_sentences(item.get("gold_answer") or ""):
            claim = _clean_claim(sent)
            if not claim:
                continue
            ev = rng.choice(corpus)
            negatives.append(
                {
                    "question_id": item["question_id"],
                    "claim": claim,
                    "evidence_chunk_id": ev["chunk_id"],
                    "evidence_text": ev["text"],
                    "label": "not_supported",
                    "source": "dev_t2_holdout_negative",
                }
            )

    # 5) 补足 50 条负例：evidence 原句 vs hard negative
    quote_claims = []
    for item in t1:
        ev = (item.get("gold_evidence") or [None])[0]
        gold_ids = {e["chunk_id"] for e in (item.get("gold_evidence") or [])}
        for sent in split_sentences((ev or {}).get("text") or "")[:1]:
            claim = _clean_claim(sent)
            if claim:
                quote_claims.append((claim, item, gold_ids))
    while len(negatives) < 50:
        claim, item, gold_ids = rng.choice(quote_claims or t1_claims)
        ev = hard_negative(item, gold_ids)
        key = (claim, ev["chunk_id"])
        if any((n["claim"], n["evidence_chunk_id"]) == key for n in negatives):
            continue
        negatives.append(
            {
                "question_id": item["question_id"],
                "claim": claim,
                "evidence_chunk_id": ev["chunk_id"],
                "evidence_text": ev["text"],
                "label": "not_supported",
                "source": "dev_quote_hard_negative",
            }
        )

    pairs = positives + negatives[:50]
    rng.shuffle(pairs)
    for i, p in enumerate(pairs, 1):
        p["pair_id"] = f"cal_{i:03d}"
    return pairs


def evaluate(scores, threshold):
    tp = fp = tn = fn = 0
    for row in scores:
        pred = row["p_supported"] >= threshold
        gold = row["label"] == "supported"
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and gold:
            fn += 1
        else:
            tn += 1
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    specificity = tn / max(1, tn + fp)
    return {
        "threshold": round(threshold, 2),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round((recall + specificity) / 2, 4),
    }


def calibrate(model_name):
    pairs = read_jsonl(PAIRS_PATH)
    verifier = NLIVerifier(model_name=model_name, fallback=False)
    scores = []
    for i, p in enumerate(pairs, 1):
        probs = verifier.predict_proba(p["claim"], p["evidence_text"])
        scores.append(
            {
                "pair_id": p["pair_id"],
                "question_id": p["question_id"],
                "label": p["label"],
                "source": p["source"],
                "claim": p["claim"],
                "evidence_chunk_id": p["evidence_chunk_id"],
                "p_supported": round(probs["supported"], 6),
                "p_contradicted": round(probs["contradicted"], 6),
                "p_uncertain": round(probs["uncertain"], 6),
            }
        )
        if i % 10 == 0:
            print(f"scored {i}/{len(pairs)}", flush=True)
    write_jsonl(SCORES_PATH, scores)

    grid = [evaluate(scores, t / 100) for t in range(50, 100)]
    best = max(grid, key=lambda r: (r["f1"], r["balanced_accuracy"], -abs(r["threshold"] - 0.5)))
    # 优先 recall >= 0.80 的阈值；没有就退回 F1 最优
    high_recall = [r for r in grid if r["recall"] >= 0.80]
    recommended = max(high_recall, key=lambda r: (r["f1"], r["balanced_accuracy"])) if high_recall else best
    report = {
        "model": model_name,
        "n_pairs": len(scores),
        "n_supported": sum(1 for r in scores if r["label"] == "supported"),
        "n_not_supported": sum(1 for r in scores if r["label"] != "supported"),
        "best_f1": best,
        "recommended": recommended,
        "grid_at_0_05": [r for r in grid if r["threshold"] * 100 % 5 == 0],
        "note": "recommended 优先 recall>=0.80；contradicted 阈值仍用 0.50。",
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="重建 100 条 dev 校准对")
    ap.add_argument("--model", default="cross-encoder/nli-deberta-v3-base")
    args = ap.parse_args()
    if args.build or not PAIRS_PATH.exists():
        pairs = build_pairs()
        write_jsonl(PAIRS_PATH, pairs)
        print(f"wrote {PAIRS_PATH} ({len(pairs)} pairs)")
    calibrate(args.model)


if __name__ == "__main__":
    main()
