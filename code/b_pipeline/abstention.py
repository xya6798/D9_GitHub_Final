"""B 模块：分级弃答。

规则：
- 没有证据 -> 弃答；
- 有核心 claim，但没有任何核心 claim 被最新版证据支持 -> 弃答；
- 核心 claim 与最新版证据矛盾 -> 弃答；
- 旧版/新版冲突但新版有支持 -> 不弃答，交给生成器说明变化。
"""

import re

from .generator import words

CORE_RE = re.compile(
    r"\b(recommend|recommended|should|dose|mg|mgy|therapy|treatment|surgery|screen|"
    r"diagnos|monitor|follow[- ]?up|prophylaxis|first[- ]line|initial|interval|threshold)\w*",
    re.I,
)

# 只描述“没有找到更新/原推荐未变”的句子，不含实质推荐。
META_ANSWER_RE = re.compile(
    r"(no (updated )?(replacement|update)|not (explicitly )?replaced|"
    r"no updated? recommendation|"
    r"(retains?|remains?) .{0,40}(unchanged|current)|"
    r"not stated as the current recommendation)",
    re.I,
)


def is_core_claim(text):
    return bool(CORE_RE.search(text or ""))


def is_meta_answer_claim(text):
    return bool(META_ANSWER_RE.search(text or ""))


def temporal_rescue(claims, evidence, question, min_overlap=0.5):
    """T1 时间前提救援：问题带旧年份，检索到更新版本且有词面锚点时，不因 claim 未支持而弃答。"""
    years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", question or "")]
    evidence_years = [ev.get("year") for ev in evidence if ev.get("year")]
    if not years or not evidence_years:
        return False, 0.0
    premise_year = min(years)
    newest_year = max(evidence_years)
    if newest_year <= premise_year:
        return False, 0.0
    latest = [ev for ev in evidence if ev.get("year") == newest_year and ev.get("text")]
    best = 0.0
    for claim in claims:
        cw = set(words(claim.get("text")))
        for ev in latest:
            best = max(best, len(cw & set(words(ev.get("text")))) / max(1, len(cw)))
    return best >= min_overlap, round(best, 4)


def decide(claims, verifications, evidence, threshold=0.5, question=None):
    if not evidence:
        return {
            "abstain": True,
            "reason": "no_evidence",
            "support_ratio": 0.0,
            "threshold": threshold,
            "newest_year": None,
        }
    if not claims:
        return {
            "abstain": True,
            "reason": "no_claims",
            "support_ratio": 0.0,
            "threshold": threshold,
            "newest_year": None,
        }

    years = [ev.get("year") for ev in evidence if ev.get("year")]
    newest_year = max(years) if years else None

    # P0：整题只有“未找到更新/原推荐未变”这类 meta 句，没有实质推荐 -> 弃答。
    if all(is_meta_answer_claim(c.get("text")) for c in claims):
        return {
            "abstain": True,
            "reason": "meta_answer_only",
            "support_ratio": 0.0,
            "newest_support_ratio": 0.0,
            "threshold": threshold,
            "newest_year": newest_year,
        }

    by_claim = {v["claim_id"]: v for v in verifications}
    core = [c for c in claims if is_core_claim(c.get("text"))]
    if not core:
        core = claims
    rescue, rescue_overlap = temporal_rescue(core, evidence, question) if question else (False, 0.0)

    supported_any = []
    supported_newest = []
    contradicted_newest = []
    for c in core:
        v = by_claim.get(c["claim_id"])
        if not v:
            continue
        if v.get("status") == "supported":
            supported_any.append(c)
        if v.get("status") == "supported" and (
            newest_year is None or v.get("evidence_year") == newest_year
        ):
            supported_newest.append(c)
        if v.get("status") == "contradicted" and (
            newest_year is None or v.get("evidence_year") == newest_year
        ):
            contradicted_newest.append(c)

    support_ratio = len(supported_any) / max(1, len(core))
    newest_support_ratio = len(supported_newest) / max(1, len(core))

    if not supported_any:
        if rescue:
            return {
                "abstain": False,
                "reason": "temporal_premise_fallback",
                "support_ratio": support_ratio,
                "newest_support_ratio": newest_support_ratio,
                "threshold": threshold,
                "newest_year": newest_year,
                "temporal_fallback": True,
                "temporal_overlap": rescue_overlap,
            }
        return {
            "abstain": True,
            "reason": "no_core_claim_supported",
            "support_ratio": support_ratio,
            "newest_support_ratio": newest_support_ratio,
            "threshold": threshold,
            "newest_year": newest_year,
        }
    if contradicted_newest and not supported_newest:
        return {
            "abstain": True,
            "reason": "core_claim_contradicted_by_newest",
            "support_ratio": support_ratio,
            "newest_support_ratio": newest_support_ratio,
            "threshold": threshold,
            "newest_year": newest_year,
        }
    if support_ratio < threshold:
        if rescue:
            return {
                "abstain": False,
                "reason": "temporal_premise_fallback",
                "support_ratio": support_ratio,
                "newest_support_ratio": newest_support_ratio,
                "threshold": threshold,
                "newest_year": newest_year,
                "temporal_fallback": True,
                "temporal_overlap": rescue_overlap,
            }
        return {
            "abstain": True,
            "reason": "support_ratio_below_threshold",
            "support_ratio": support_ratio,
            "newest_support_ratio": newest_support_ratio,
            "threshold": threshold,
            "newest_year": newest_year,
        }
    return {
        "abstain": False,
        "reason": "core_claim_supported",
        "support_ratio": support_ratio,
        "newest_support_ratio": newest_support_ratio,
        "threshold": threshold,
        "newest_year": newest_year,
    }
