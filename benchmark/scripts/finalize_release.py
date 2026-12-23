"""Finalize the release package:

- formal pairs.jsonl: only pairs whose new+old chunks exist in corpus; no question field
- blind test package: q_001-style IDs, only question_id + question
- private qid map for scoring
- manifest with sha256
"""

import hashlib
import json
import random
import shutil
from pathlib import Path

BASE = Path(r"E:\MSTA\自然语言处理\final")
DATA = BASE / "benchmark" / "data"
BLIND = BASE / "benchmark" / "blind"
PRIVATE = BASE / "benchmark" / "private"
SEED = 42


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    corpus = read_jsonl(DATA / "corpus.jsonl")
    pairs = read_jsonl(DATA / "pairs.jsonl")
    chunk_ids = {c["chunk_id"] for c in corpus}

    both = 0
    one = 0
    neither = 0
    formal_pairs = []
    for p in pairs:
        n = p.get("new_chunk_id") in chunk_ids
        o = p.get("old_chunk_id") in chunk_ids
        if n and o:
            both += 1
            q = dict(p)
            q.pop("question", None)
            formal_pairs.append(q)
        elif n or o:
            one += 1
        else:
            neither += 1

    write_jsonl(DATA / "pairs.jsonl", formal_pairs)

    # blind package
    test_public = read_jsonl(DATA / "test_public.jsonl")
    test_gold = {x["question_id"]: x for x in read_jsonl(DATA / "test_gold.jsonl")}
    rng = random.Random(SEED)
    order = list(test_public)
    rng.shuffle(order)

    blind_rows = []
    qid_map = {}
    for i, item in enumerate(order, 1):
        blind_id = f"q_{i:03d}"
        blind_rows.append({"question_id": blind_id, "question": item["question"]})
        g = test_gold.get(item["question_id"], {})
        qid_map[blind_id] = {
            "original_question_id": item["question_id"],
            "category": g.get("category"),
            "tags": g.get("tags", []),
            "split": g.get("split"),
        }

    BLIND.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    write_jsonl(BLIND / "test_public.jsonl", blind_rows)
    (PRIVATE / "qid_map.json").write_text(
        json.dumps(qid_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    manifest = {
        "version": "v1.0-rc1",
        "status": "release candidate; T2 pending E5 recheck before freeze",
        "test_items": len(blind_rows),
        "t1_test": sum(1 for x in qid_map.values() if x["category"] == "outdated_premise"),
        "t2_test": sum(1 for x in qid_map.values() if x["category"] == "missing_evidence"),
        "ambiguous_test": sum(1 for x in qid_map.values() if "ambiguous" in (x["tags"] or [])),
        "pairs_total": len(pairs),
        "pairs_both_in_corpus": both,
        "pairs_one_missing": one,
        "pairs_both_missing": neither,
        "pairs_formal_written": len(formal_pairs),
        "pairs_question_field_removed": True,
        "files": {
            "blind_test_public": str(BLIND / "test_public.jsonl"),
            "private_qid_map": str(PRIVATE / "qid_map.json"),
            "formal_pairs": str(DATA / "pairs.jsonl"),
        },
        "sha256": {
            "blind_test_public": sha256(BLIND / "test_public.jsonl"),
            "test_gold": sha256(DATA / "test_gold.jsonl"),
            "formal_pairs": sha256(DATA / "pairs.jsonl"),
        },
    }
    (BASE / "benchmark" / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
