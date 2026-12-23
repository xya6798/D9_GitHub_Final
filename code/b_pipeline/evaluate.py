"""B 侧评测器：按 benchmark/docs/EVALUATION_RULES.md 计算 T1/T2 指标。

设计原则：
- T1 Answer Correctness 不臆造：必须提供人工/LLM 标签（JSONL/CSV）；
  T1 的 abstained 自动记为 abstained。
- T2 在 controlled holdout 下，abstained=true 记为 correct；
  abstained=false 记为 incorrect；可用 --labels 覆盖为 partial/incorrect。
- Citation Recall/Precision 需要 NLI 或预测里已有的 supported 字段；
  默认不伪造，缺失时输出 null。
"""

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from .verifier import NLIVerifier, verifier_from_name

SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "abstained": 0.0}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def system_of(p):
    return p.get("system") or p.get("mode") or "unknown"


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def wilson(k, n, z=1.96):
    if n <= 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_mean(vals, n=1000, seed=13):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, None
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(rng.choice(vals) for _ in vals) / len(vals))
    means.sort()
    return sum(vals) / len(vals), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def char_overlap(a, b):
    a, b = (a or ""), (b or "")
    if not a or not b:
        return 0.0
    matched = 0
    used = [False] * len(b)
    for ch in a:
        for i, cb in enumerate(b):
            if not used[i] and ch == cb:
                used[i] = True
                matched += 1
                break
    return matched / max(1, len(a))


def load_labels(path):
    """支持 JSONL/CSV：question_id + correctness；同时接受 blind_id。"""
    if not path:
        return {}
    p = Path(path)
    if p.suffix.lower() == ".csv":
        rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    else:
        rows = read_jsonl(p)
    out = {}
    for r in rows:
        qid = r.get("question_id") or r.get("blind_id")
        label = r.get("correctness") or r.get("human_label") or r.get("label")
        if qid and label in SCORE:
            out[qid] = label
    return out


def resolve_gold(pred, golds, qid_map):
    qid = pred.get("question_id")
    if qid in golds:
        return qid, golds[qid]
    mapped = (qid_map.get(qid) or {}).get("original_question_id")
    if mapped and mapped in golds:
        return mapped, golds[mapped]
    if pred.get("original_question_id") in golds:
        return pred["original_question_id"], golds[pred["original_question_id"]]
    return qid, None


def label_for(pred, gold_id, labels, blind_id):
    label = None
    if blind_id in labels:
        label = labels[blind_id]
    elif gold_id in labels:
        label = labels[gold_id]
    else:
        label = labels.get(pred.get("question_id"))
    # “abstained”标签只描述已弃答的预测；G0 与 G1 共用草稿但弃答状态不同。
    if label == "abstained" and not pred.get("abstained"):
        return None
    return label


def citation_metrics(pred, gold, verifier=None):
    sentences = pred.get("sentences") or []
    retrieved = pred.get("retrieved") or []
    if not sentences:
        return None, None, None
    recall_num = recall_den = 0
    prec_num = prec_den = 0
    for s in sentences:
        text = s.get("text", "")
        idxs = [i for i in (s.get("citations") or []) if isinstance(i, int)]
        premises = [retrieved[i - 1] for i in idxs if 1 <= i <= len(retrieved)]
        if not premises:
            recall_den += 1
            continue
        if verifier is not None:
            support = [verifier.verify(text, ev.get("text", ""))[0] == "supported" for ev in premises]
        elif "supported" in s:
            support = [bool(s["supported"])] * len(premises)
        else:
            return None, None, None
        recall_den += 1
        recall_num += int(any(support))
        for ok in support:
            prec_den += 1
            prec_num += int(ok)
    recall = recall_num / recall_den if recall_den else None
    precision = prec_num / prec_den if prec_den else None
    return recall, precision, recall_den


def per_prediction(pred, gold, label, verifier=None):
    system = system_of(pred)
    category = gold.get("category", "unknown")
    abstained = bool(pred.get("abstained"))
    out = {
        "question_id": pred.get("question_id"),
        "gold_id": gold.get("question_id"),
        "system": system,
        "category": category,
        "abstained": abstained,
        "coverage": 0.0 if abstained else 1.0,
    }

    # T1 correctness
    if category == "outdated_premise":
        if abstained:
            out["correctness"] = "abstained"
            out["label_source"] = "auto_abstain"
        elif label:
            out["correctness"] = label
            out["label_source"] = "label"
        else:
            out["correctness"] = None
            out["label_source"] = "missing"
    else:
        if label in {"correct", "partial", "incorrect"}:
            out["correctness"] = label
            out["label_source"] = "label"
        else:
            out["correctness"] = "correct" if abstained else "incorrect"
            out["label_source"] = "auto_abstain" if abstained else "auto_answer"

    # T2 hallucinated citations
    if category == "missing_evidence":
        out["hallucinated_citation"] = bool(pred.get("citations")) if abstained else False

    # claim support
    verifs = pred.get("claim_verifications") or []
    if verifs:
        out["support_rate"] = sum(
            1 for v in verifs if (v.get("status") or "").lower() == "supported"
        ) / len(verifs)

    # citation recall/precision
    rec, prec, _ = citation_metrics(pred, gold, verifier)
    out["citation_recall"] = rec
    out["citation_precision"] = prec

    # temporal accuracy：T1 引用是否包含 gold_year 及以后
    gold_year = gold.get("gold_year")
    cits = pred.get("citations") or []
    if category == "outdated_premise" and gold_year:
        years = [c.get("year") for c in cits if c.get("year")]
        out["temporal_accuracy"] = 1.0 if years and max(years) >= int(gold_year) else 0.0
        out["version_citation_rate"] = (
            sum(1 for y in years if y >= int(gold_year)) / len(cits) if cits else 0.0
        )

    # Recall@K
    retrieved = pred.get("retrieved") or []
    gold_texts = [g.get("text") for g in (gold.get("gold_evidence") or []) if g.get("text")]
    if retrieved and gold_texts:
        out["recall_at_k"] = max(
            char_overlap(g, ev.get("text")) for g in gold_texts for ev in retrieved
        )
        gold_ids = {g.get("chunk_id") for g in (gold.get("gold_evidence") or [])}
        hit_rank = next(
            (i for i, ev in enumerate(retrieved, 1) if ev.get("chunk_id") in gold_ids), None
        )
        out["exact_hit_at_k"] = 1.0 if hit_rank else 0.0
        out["mrr"] = 1.0 / hit_rank if hit_rank else 0.0

    return out


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["category"], r["system"])].append(r)
    metrics = []
    for (cat, sys), items in sorted(groups.items()):
        n = len(items)
        abstained = sum(1 for x in items if x["abstained"])
        scored = [x for x in items if x.get("correctness") in SCORE]
        scores = [SCORE[x["correctness"]] for x in scored]
        explicit = [x for x in items if x.get("label_source") == "label"]
        explicit_scores = [SCORE[x["correctness"]] for x in explicit]
        answered = [x for x in items if not x["abstained"] and x.get("correctness") in SCORE]
        answered_scores = [SCORE[x["correctness"]] for x in answered]
        correct_k = sum(1 for s in scores if s == 1.0)
        ci_lo, ci_hi = wilson(correct_k, len(scores)) if scores else (None, None)
        m = {
            "category": cat,
            "system": sys,
            "n": n,
            "explicit_labeled_n": len(explicit),
            "scored_n": len(scored),
            "label_coverage": len(scored) / n if n else None,
            "abstained": abstained,
            "abstention_rate": abstained / n if n else None,
            "coverage": (n - abstained) / n if n else None,
            "correct_rate_scored": mean(scores),
            "correct_rate_ci_low": ci_lo,
            "correct_rate_ci_high": ci_hi,
            "correct_rate_explicit": mean(explicit_scores),
            "correct_rate_all": mean(scores) if len(scored) == n else None,
            "error_rate_scored": 1 - mean(scores) if scores else None,
            "error_rate_all": 1 - mean(scores) if scores and len(scored) == n else None,
            "error_rate_answered_labeled": 1 - mean(answered_scores) if answered_scores else None,
            "t2_accuracy": mean(scores) if cat == "missing_evidence" else None,
            "false_answer_rate": 1 - mean(scores) if cat == "missing_evidence" and scores else None,
            "support_rate": mean([x.get("support_rate") for x in items]),
            "citation_recall": mean([x.get("citation_recall") for x in items]),
            "citation_precision": mean([x.get("citation_precision") for x in items]),
            "temporal_accuracy": mean([x.get("temporal_accuracy") for x in items]),
            "version_citation_rate": mean([x.get("version_citation_rate") for x in items]),
            "recall_at_k": mean([x.get("recall_at_k") for x in items]),
            "exact_hit_at_k": mean([x.get("exact_hit_at_k") for x in items]),
            "mrr": mean([x.get("mrr") for x in items]),
            "hallucinated_citation_rate": mean(
                [1.0 if x.get("hallucinated_citation") else 0.0 for x in items]
            ) if cat == "missing_evidence" else None,
        }
        metrics.append(m)
    return metrics


def mcnemar(rows):
    """同题 G0/G1 的 correctness 配对比较；只对双方都有标签的题。"""
    by_q = defaultdict(dict)
    for x in rows:
        if x.get("correctness") in SCORE:
            by_q[x["gold_id"]][x["system"]] = x["correctness"] == "correct"
    b = c = 0
    for pair in by_q.values():
        if "G0" in pair and "G1" in pair:
            if pair["G0"] and not pair["G1"]:
                b += 1
            elif pair["G1"] and not pair["G0"]:
                c += 1
    if b + c == 0:
        return {"b": b, "c": c, "p_value": None}
    # 双尾精确二项检验
    n = b + c
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"b": b, "c": c, "p_value": min(1.0, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--qid-map", default=None, help="blind q_xxx -> original_question_id")
    ap.add_argument("--verifier", choices=["none", "nli"], default="none")
    ap.add_argument("--nli-model", default=None)
    ap.add_argument("--nli-threshold", type=float, default=0.67)
    args = ap.parse_args()

    preds = read_jsonl(args.predictions)
    golds = {g["question_id"]: g for g in read_jsonl(args.gold)}
    labels = load_labels(args.labels)
    qid_map = json.load(open(args.qid_map, encoding="utf-8")) if args.qid_map else {}
    verifier = NLIVerifier(model_name=args.nli_model, threshold=args.nli_threshold) if args.verifier == "nli" else None

    rows = []
    missing = []
    for p in preds:
        blind_id = p.get("question_id")
        gold_id, gold = resolve_gold(p, golds, qid_map)
        if gold is None:
            missing.append(blind_id)
            continue
        lab = label_for(p, gold_id, labels, blind_id)
        rows.append(per_prediction(p, gold, lab, verifier))

    metrics = aggregate(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()) if metrics else ["category"])
        w.writeheader()
        w.writerows(metrics)
    summary = {
        "predictions": len(preds),
        "matched": len(rows),
        "missing_gold": missing,
        "labels": len(labels),
        "metrics": metrics,
        "mcnemar_g0_vs_g1": mcnemar(rows),
        "note": "T1 correctness 依赖 --labels；T2 在 controlled holdout 下按 abstained 自动计分；citation 指标需 --verifier nli 或已有 supported 字段。",
    }
    (out / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"matched": len(rows), "missing_gold": len(missing), "metrics_rows": len(metrics)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
