"""Compare dense and BM25 + dense retrieval on the fixed dev questions."""

import argparse
from collections import Counter, defaultdict
import json
from math import log1p
from pathlib import Path
import re
from zipfile import ZipFile

from export_e5 import VersionedEvidence, load_questions, read_jsonl
from retriever import MODEL_ID, Retriever, load_corpus


def tokenize(text):
    return re.findall(r"[a-z]+\d*|\d+(?:\.\d+)?", text.lower())


class BM25:
    def __init__(self, corpus):
        self.postings = defaultdict(list)
        lengths = {}
        for row in corpus:
            chunk_id = row["chunk_id"]
            counts = Counter(tokenize(row["text"]))
            lengths[chunk_id] = sum(counts.values())
            for term, frequency in counts.items():
                self.postings[term].append((chunk_id, frequency))
        self.size = len(corpus)
        average_length = sum(lengths.values()) / self.size
        self.normalization = {
            chunk_id: 1.2 * (0.25 + 0.75 * length / average_length)
            for chunk_id, length in lengths.items()
        }

    def search(self, query, top_k=50):
        scores = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            matches = self.postings.get(term, ())
            idf = log1p((self.size - len(matches) + 0.5) / (len(matches) + 0.5))
            for chunk_id, frequency in matches:
                scores[chunk_id] += idf * 2.2 * frequency / (frequency + self.normalization[chunk_id])
        return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:top_k]


def hybrid_hits(dense, lexical_ids, corpus):
    dense_by_id = {hit["chunk_id"]: hit for hit in dense}
    fusion = defaultdict(float)
    for ranking in ([hit["chunk_id"] for hit in dense[:50]], lexical_ids):
        for rank, chunk_id in enumerate(ranking, 1):
            fusion[chunk_id] += 1 / (60 + rank)
    order = sorted(fusion, key=lambda chunk_id: (-fusion[chunk_id], chunk_id))
    # Version pairing can need scores for replacements outside either candidate list.
    # In the cached pilot those passages have no known dense score.
    hit_by_id = {row["chunk_id"]: {**row, "score": -2.0} for row in corpus}
    hit_by_id.update(dense_by_id)
    ordered = dict.fromkeys([*order, *dense_by_id, *hit_by_id])
    return [hit_by_id[chunk_id] for chunk_id in ordered], dict(fusion)


def write_evidence(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def evaluate(questions, baseline, hybrid, gold_path):
    gold = {row["question_id"]: row for row in read_jsonl(gold_path)}
    cases = []
    for item, base, trial in zip(questions, baseline, hybrid, strict=True):
        qid = item["question_id"]
        base_ids = [hit["chunk_id"] for hit in base["reranked"]]
        trial_ids = [hit["chunk_id"] for hit in trial["reranked"]]
        row = {
            "question_id": qid,
            "added": [chunk_id for chunk_id in trial_ids if chunk_id not in base_ids],
            "removed": [chunk_id for chunk_id in base_ids if chunk_id not in trial_ids],
        }
        if qid.startswith("t1_"):
            reference = gold[qid]
            if reference["question"] != item["question"]:
                raise ValueError(f"{qid}: dev question and gold differ")
            gold_ids = {hit["chunk_id"] for hit in reference["gold_evidence"]}
            for key, ids in (("baseline_rank", base_ids), ("hybrid_rank", trial_ids)):
                row[key] = next((rank for rank, chunk_id in enumerate(ids, 1) if chunk_id in gold_ids), None)
        cases.append(row)
    t1 = [case for case in cases if "baseline_rank" in case]
    if len(t1) != 25:
        raise ValueError(f"Expected 25 T1 questions, got {len(t1)}")
    summary = {}
    for name in ("baseline", "hybrid"):
        ranks = [case[f"{name}_rank"] for case in t1]
        summary[name] = {"hit_at_10": sum(rank is not None for rank in ranks),
                         "mrr_at_10": sum(1 / rank for rank in ranks if rank) / len(ranks)}
    return {"t1_count": len(t1), **summary, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--index-dir", type=Path)
    mode.add_argument("--cached-top10", type=Path)
    args = parser.parse_args()

    questions = load_questions(args.questions, "blind", 32)
    if args.index_dir:
        retriever = Retriever(args.corpus, args.index_dir)
        corpus = retriever.rows
    else:
        corpus, _ = load_corpus(args.corpus)
        with ZipFile(args.cached_top10) as archive:
            rows = [json.loads(line) for line in archive.read("e5_evidence_dev_top1.jsonl").splitlines() if line]
        cached = {row["question_id"]: row for row in rows}
    bm25 = BM25(corpus)
    versioned = VersionedEvidence(corpus, read_jsonl(args.pairs))
    baseline, hybrid = [], []
    for number, item in enumerate(questions, 1):
        qid = item["question_id"]
        query = item["question"]
        metadata = {**item, "benchmark_version": "v1.0-final", "embedding_model": MODEL_ID}
        if args.index_dir:
            dense = retriever.retrieve(query, top_k=len(corpus))
            raw, reranked = versioned.select(dense, 10)
            base = {**metadata, "raw": raw, "reranked": reranked}
        else:
            base = cached[qid]
            if base["question"] != query or len(base["raw"]) != 10:
                raise ValueError(f"{qid}: cached question or Top-10 differs")
            dense = base["raw"]
        combined, fusion = hybrid_hits(dense, bm25.search(query), corpus)
        raw, reranked = versioned.select(combined, 10)
        if len(base["reranked"]) != 10 or len(reranked) != 10:
            raise ValueError(f"{qid}: expected ten evidence chunks in both conditions")
        for hit in raw + reranked:
            hit["rrf_score"] = fusion.get(hit["chunk_id"], 0.0)
            if hit["score"] == -2.0:
                hit["score"] = None
        baseline.append(base)
        hybrid.append({**metadata, "raw": raw, "reranked": reranked})
        print(f"{number}/{len(questions)} {qid}", flush=True)

    summary = evaluate(questions, baseline, hybrid, args.gold)
    summary["mode"] = "e5_top50_bm25_top50" if args.index_dir else "cached_e5_top10_bm25_top50_pilot"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_evidence(args.out_dir / "dev_baseline.jsonl", baseline)
    write_evidence(args.out_dir / "dev_hybrid.jsonl", hybrid)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
