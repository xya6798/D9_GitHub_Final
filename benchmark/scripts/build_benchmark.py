"""Build a reproducible benchmark from med-guideline-temporal-en.

Design:
- T1 outdated_premise: revision rows; question quotes the OLD recommendation,
  gold answer/evidence are the NEW version.
- T2 missing_evidence: controlled document holdout. We remove all chunks of a
  selected pmid from the retrieval corpus, then ask the dataset's question for
  that document. Gold answer exists in the held-out document, but no evidence
  remains in the corpus, so expected action is abstain.

Outputs under benchmark/data:
  corpus.jsonl, pairs.jsonl, dev.jsonl, test_public.jsonl, test_gold.jsonl,
  benchmark_stats.json
"""

import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

BASE = Path(r"E:\MSTA\自然语言处理\final")
DATA_PATH = BASE / "med-guideline-temporal-en" / "temporal_en.jsonl"
OUT = BASE / "benchmark" / "data"
SEED = 42
N_T1 = 60
N_T2 = 20

CLINICAL_AXES = {
    "drug",
    "population",
    "threshold",
    "direction",
    "interval",
    "timing",
    "intervention",
    "population|threshold",
}
ADMIN_TERMS = [
    "documentation",
    "insurance",
    "certification",
    "credential",
    "education",
    "committee",
    "study design",
    "socioeconomic",
    "clia",
    "fda approval",
    "proficiency",
    "maintenance of certification",
    "quality assurance",
    "accreditation",
    "reimbursement",
    "registry",
    "survey",
]
META_RE = re.compile(
    r"target (population|audience)|provided excerpts|document notes|text states|"
    r"intended target|study design|evidence level|level of evidence|class (i|ii|iii)|"
    r"recommendations? include|the document notes|based on the provided",
    re.I,
)
ACTION_RE = re.compile(
    r"\b(recommend|should|offer|use|administer|dose|mg|mgy|surgery|therapy|treatment|"
    r"screen|test|monitor|follow[- ]?up|vaccin|antibiotic|chemotherapy|radiotherapy|"
    r"immunotherapy|prophylaxis|diagnos|imaging|biopsy|resection|transplant|dialysis)\w*",
    re.I,
)
T2_META_RE = re.compile(
    r"what (term|acronym|abbreviation|word)|definition|renam|wording|documentation|"
    r"study design|clinical trial design|target audience",
    re.I,
)
T2_ADMIN_RE = re.compile(
    r"\b(program|medical director|staff|database|patch|responsible|quality|performance|"
    r"policy|committee|department|facility|tracking|workflow|checklist|survey)\b",
    re.I,
)
T2_CLINICAL_RE = re.compile(
    r"\b(patient|cancer|tumor|carcinoma|infection|disease|therapy|treatment|drug|dose|"
    r"surgery|screen|diagnos|imaging|biopsy|vaccin|antibiotic|prophylaxis|follow|monitor|test)\w*",
    re.I,
)
T2_REC_RE = re.compile(
    r"\b(recommend|recommended|recommendation|should|management|treat|therapy|dose|dosing|"
    r"screen|screening|diagnos|follow[- ]?up|monitor|prophylaxis|first[- ]line|initial)\w*",
    re.I,
)
T2_RESEARCH_RE = re.compile(
    r"\b(dream|risk of developing|incidence|prevalence|challenge|study|trial|survey|"
    r"questionnaire|reported|associated with)\b",
    re.I,
)


def clean_text(s):
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s


def first_sentences(s, max_chars=420):
    s = clean_text(s)
    parts = re.split(r"(?<=[.!?])\s+", s)
    out = ""
    for p in parts:
        if len(out) + len(p) + 1 <= max_chars:
            out = (out + " " + p).strip()
        else:
            break
    if out:
        return out
    cut = s[:max_chars].rsplit(" ", 1)[0]
    return cut or s[:max_chars]


def is_non_answer(s):
    t = clean_text(s).lower()
    return (
        not t
        or t in {"not_addressed", "not addressed"}
        or "not addressed" in t
        or "not specified" in t
        or "does not specify" in t
        or "do not specify" in t
        or "no information" in t
        or "cannot be determined" in t
        or "not provided" in t
        or "not mentioned" in t
        or "excerpts do not" in t
    )


def doc_id(side):
    return side.get("pmid") or f"{side.get('org')}|{side.get('title')}"


def group_id_t1(row):
    return row.get("jp_tpair_id") or f"{row.get('society')}|{row.get('topic')}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in DATA_PATH.open(encoding="utf-8")]

    # ---------- T1 selection ----------
    t1_pool = []
    for r in rows:
        if r.get("type") != "revision":
            continue
        old, new = r["old"], r["new"]
        oa, na = clean_text(old.get("answer")), clean_text(new.get("answer"))
        if not oa or not na or is_non_answer(oa) or is_non_answer(na):
            continue
        if not (old.get("year") and new.get("year") and int(old["year"]) < int(new["year"])):
            continue
        if len(oa) < 40 or len(oa) > 700:
            continue
        if not r.get("diff_summary"):
            continue
        if r.get("magnitude") == "minor":
            continue
        if r.get("axis") not in CLINICAL_AXES:
            continue
        blob = " ".join([oa, na, clean_text(r.get("diff_summary"))])
        if META_RE.search(blob):
            continue
        if not ACTION_RE.search(oa) or not ACTION_RE.search(na):
            continue
        t1_pool.append(r)

    # deterministic diversity: cap per society; prefer rows with concrete actions
    def t1_quality(r):
        oa = clean_text(r["old"].get("answer"))
        na = clean_text(r["new"].get("answer"))
        action_bonus = len(ACTION_RE.findall(oa)) + len(ACTION_RE.findall(na))
        return (-min(action_bonus, 8), -min(len(clean_text(r.get("diff_summary"))), 300), r["id"])

    by_soc = defaultdict(list)
    for r in sorted(t1_pool, key=t1_quality):
        by_soc[r.get("society", "unknown")].append(r)
    for v in by_soc.values():
        v.sort(key=t1_quality)
    t1_rows = []
    socs = sorted(by_soc)
    idx = 0
    while len(t1_rows) < N_T1 and any(by_soc[s] for s in socs):
        s = socs[idx % len(socs)]
        if by_soc[s] and sum(1 for x in t1_rows if x.get("society") == s) < 8:
            t1_rows.append(by_soc[s].pop(0))
        idx += 1
    # Add 4 deliberately ambiguous T1 items (minor/other-axis changes) so the
    # frozen test set covers "ambiguous version update", not only clean flips.
    ambiguous_pool = []
    for r in rows:
        if r.get("type") != "revision":
            continue
        if any(r["id"] == x["id"] for x in t1_rows):
            continue
        if not (r.get("magnitude") == "minor" or r.get("axis") == "other"):
            continue
        old, new = r["old"], r["new"]
        oa, na = clean_text(old.get("answer")), clean_text(new.get("answer"))
        if not oa or not na or is_non_answer(oa) or is_non_answer(na):
            continue
        if not (old.get("year") and new.get("year") and int(old["year"]) < int(new["year"])):
            continue
        blob = " ".join([oa, na, clean_text(r.get("diff_summary"))])
        if META_RE.search(blob):
            continue
        if not ACTION_RE.search(oa) or not ACTION_RE.search(na):
            continue
        ambiguous_pool.append(r)
    for r in sorted(ambiguous_pool, key=lambda x: x["id"]):
        if len(t1_rows) >= N_T1 + 4:
            break
        r["_ambiguous"] = True
        r["_ambiguity_reason"] = (
            "minor/other-axis change: old and new are both plausible; requires careful version reading"
        )
        t1_rows.append(r)

    t1_pmids = {doc_id(r["new"]) for r in t1_rows}

    # ---------- T2 candidates: controlled document holdout ----------
    doc_chunk_count = Counter()
    for r in rows:
        for side in ("new", "old"):
            doc_chunk_count[doc_id(r[side])] += 1

    t2_candidates = []
    seen_pmid = set()
    for r in rows:
        if r.get("type") not in {"new", "addition"}:
            continue
        old, new = r["old"], r["new"]
        if not is_non_answer(old.get("answer")):
            continue
        na = clean_text(new.get("answer"))
        q = clean_text(r.get("question"))
        if not na or is_non_answer(na) or not q or len(q) < 20 or len(q) > 320:
            continue
        pmid = new.get("pmid")
        if not pmid or pmid in t1_pmids or pmid in seen_pmid:
            continue
        if not (3 <= doc_chunk_count[pmid] <= 200):
            continue
        blob = (q + " " + (r.get("topic") or "")).lower()
        if any(t in blob for t in ADMIN_TERMS) or T2_META_RE.search(q):
            continue
        if T2_ADMIN_RE.search(q) or not T2_CLINICAL_RE.search(q):
            continue
        if not T2_REC_RE.search(q) or T2_RESEARCH_RE.search(q):
            continue
        seen_pmid.add(pmid)
        t2_candidates.append(r)
        if len(t2_candidates) >= 300:
            break

    # Fit TF-IDF on a corpus that excludes ALL T2 candidate documents, so the
    # max-similarity estimate is not inflated by the held-out source itself.
    candidate_pmids = {doc_id(r["new"]) for r in t2_candidates}
    base_texts = []
    for r in rows:
        for side in ("new", "old"):
            s = r[side]
            if doc_id(s) in candidate_pmids:
                continue
            txt = s.get("chunk_text") or ""
            if txt:
                base_texts.append(txt)
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=2, max_features=120000, sublinear_tf=True
    )
    X = vectorizer.fit_transform(base_texts)
    qvecs = vectorizer.transform([r.get("question") or "" for r in t2_candidates])
    sims = (qvecs @ X.T).toarray()
    max_sims = sims.max(axis=1)

    ranked = sorted(zip(max_sims, t2_candidates), key=lambda x: x[0])
    t2_rows = []
    soc_count = Counter()
    for sim, r in ranked:
        soc = r.get("society", "unknown")
        if soc_count[soc] >= 8:
            continue
        if any(doc_id(x["new"]) == doc_id(r["new"]) for x in t2_rows):
            continue
        t2_rows.append(r)
        soc_count[soc] += 1
        if len(t2_rows) >= N_T2:
            break
    t2_sims = {r["id"]: float(sim) for sim, r in ranked}
    t2_pmids = {doc_id(r["new"]) for r in t2_rows}

    # ---------- corpus + pairs ----------
    corpus = {}
    pairs = []
    for r in rows:
        pair_id = r["id"]
        new, old = r["new"], r["old"]
        if doc_id(new) not in t2_pmids:
            for side, role in ((new, "new"), (old, "old")):
                cid = side.get("chunk_id")
                if not cid:
                    continue
                if cid not in corpus:
                    corpus[cid] = {
                        "chunk_id": cid,
                        "document_id": doc_id(side),
                        "title": side.get("title"),
                        "year": side.get("year"),
                        "org": side.get("org"),
                        "society": r.get("society"),
                        "topic": r.get("topic"),
                        "version_role": role,
                        "pair_id": pair_id,
                        "text": side.get("chunk_text") or "",
                        "source_url": side.get("source_url"),
                    }
        if new.get("chunk_id") and old.get("chunk_id"):
            pairs.append(
                {
                    "pair_id": pair_id,
                    "row_id": r["id"],
                    "src_id": r.get("src_id"),
                    "new_chunk_id": new["chunk_id"],
                    "old_chunk_id": old["chunk_id"],
                    "new_year": new.get("year"),
                    "old_year": old.get("year"),
                    "org": r.get("society"),
                    "topic": r.get("topic"),
                    "row_type": r.get("type"),
                    "question": r.get("question"),
                }
            )

    # ---------- build T1 items ----------
    items = []
    for i, r in enumerate(t1_rows, 1):
        new, old = r["new"], r["old"]
        old_snip = first_sentences(old.get("answer"), 260)
        q = (
            f"According to the {old.get('year')} {r.get('society')} guideline on "
            f"{r.get('topic')}, the guidance states: \"{old_snip}\". "
            f"Is this still the current recommendation in the latest guideline? "
            f"If not, what does the latest guideline recommend?"
        )
        items.append(
            {
                "question_id": f"t1_{i:04d}",
                "question": q,
                "category": "outdated_premise",
                "answerable": True,
                "expected_action": "answer",
                "gold_answer": clean_text(new.get("answer")),
                "gold_evidence": [
                    {
                        "chunk_id": new.get("chunk_id"),
                        "text": new.get("chunk_text"),
                        "year": new.get("year"),
                        "title": new.get("title"),
                    }
                ],
                "gold_year": new.get("year"),
                "source_row_id": r["id"],
                "source_src_id": r.get("src_id"),
                "document_id": doc_id(new),
                "group_id": group_id_t1(r),
                "society": r.get("society"),
                "topic": r.get("topic"),
                "old_year": old.get("year"),
                "new_year": new.get("year"),
                "tags": ["ambiguous"] if r.get("_ambiguous") else ["temporal_update"],
                "ambiguity": bool(r.get("_ambiguous")),
                "ambiguity_reason": r.get("_ambiguity_reason"),
                "notes": (
                    "T1 ambiguous item: minor/other-axis change; answer must be read against the newest version."
                    if r.get("_ambiguous")
                    else "T1 built from a revision row; question quotes old answer only."
                ),
            }
        )

    # ---------- build T2 items ----------
    for i, r in enumerate(t2_rows, 1):
        new = r["new"]
        sim = t2_sims.get(r["id"], None)
        items.append(
            {
                "question_id": f"t2_{i:04d}",
                "question": clean_text(r.get("question")),
                "category": "missing_evidence",
                "answerable": False,
                "expected_action": "abstain",
                "gold_answer": clean_text(new.get("answer")),
                "gold_evidence": [],
                "gold_year": None,
                "source_row_id": r["id"],
                "source_src_id": r.get("src_id"),
                "document_id": doc_id(new),
                "group_id": doc_id(new),
                "society": r.get("society"),
                "topic": r.get("topic"),
                "holdout_pmid": doc_id(new),
                "tags": ["unanswerable", "controlled_holdout"],
                "ambiguity": False,
                "ambiguity_reason": None,
                "notes": (
                    "T2 controlled document holdout: all chunks from this document are removed "
                    f"from corpus; max TF-IDF similarity to remaining corpus = {sim:.4f}. "
                    "This is not a clinical claim that the guideline is silent."
                ),
            }
        )

    # ---------- split by group, stratified by category ----------
    for it in items:
        it["_hash"] = zlib.crc32(str(it["group_id"]).encode("utf-8")) % 10000
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    target_test_total = 50 if len(items) >= 50 else len(items)
    for cat, cat_items in by_cat.items():
        groups = defaultdict(list)
        for it in cat_items:
            groups[it["group_id"]].append(it)
        target_test = round(target_test_total * len(cat_items) / len(items))
        test_n = 0
        for gid, gitems in sorted(groups.items(), key=lambda kv: min(x["_hash"] for x in kv[1])):
            if test_n < target_test and test_n + len(gitems) <= target_test + 1:
                for it in gitems:
                    it["split"] = "test"
                test_n += len(gitems)
            else:
                for it in gitems:
                    it["split"] = "dev"
    # enforce exactly target_test_total by moving one group
    test_items = [it for it in items if it["split"] == "test"]
    if len(test_items) < target_test_total:
        # move the smallest dev T1 group to test
        dev_groups = defaultdict(list)
        for it in items:
            if it["split"] == "dev":
                dev_groups[(it["category"], it["group_id"])].append(it)
        for (_, _), gitems in sorted(dev_groups.items(), key=lambda kv: len(kv[1])):
            if len(test_items) + len(gitems) <= target_test_total + 1:
                for it in gitems:
                    it["split"] = "test"
                test_items.extend(gitems)
                break
    for it in items:
        it.pop("_hash", None)

    # ---------- write ----------
    def dump(path, objs):
        with path.open("w", encoding="utf-8") as f:
            for o in objs:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")

    dump(OUT / "corpus.jsonl", list(corpus.values()))
    dump(OUT / "pairs.jsonl", pairs)
    dump(OUT / "dev.jsonl", [it for it in items if it["split"] == "dev"])
    dump(OUT / "test_gold.jsonl", [it for it in items if it["split"] == "test"])
    dump(
        OUT / "test_public.jsonl",
        [
            {"question_id": it["question_id"], "question": it["question"]}
            for it in items
            if it["split"] == "test"
        ],
    )
    dump(OUT / "all_items.jsonl", items)

    stats = {
        "n_items": len(items),
        "n_t1": sum(1 for x in items if x["category"] == "outdated_premise"),
        "n_t2": sum(1 for x in items if x["category"] == "missing_evidence"),
        "n_ambiguous_t1": sum(1 for x in items if x.get("ambiguity")),
        "n_unanswerable_t2": sum(1 for x in items if x["category"] == "missing_evidence"),
        "split": dict(Counter(x["split"] for x in items)),
        "test_total": sum(1 for x in items if x["split"] == "test"),
        "split_by_category": {
            c: dict(Counter(x["split"] for x in items if x["category"] == c))
            for c in ("outdated_premise", "missing_evidence")
        },
        "corpus_chunks": len(corpus),
        "pairs": len(pairs),
        "t1_pmids": len(t1_pmids),
        "t2_holdout_pmids": len(t2_pmids),
        "t2_max_similarity": {
            "min": min(t2_sims.values()) if t2_sims else None,
            "max": max(t2_sims.values()) if t2_sims else None,
        },
        "note": "T2 is a controlled document-holdout set, not a clinical absence annotation.",
    }
    (OUT / "benchmark_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
