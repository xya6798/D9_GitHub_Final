"""Export matched E5 evidence or private T2 review results from an existing index."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from retriever import MODEL_ID, Retriever


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_questions(path: Path, kind: str, expected_count: int | None) -> list[dict]:
    if kind == "blind":
        rows = read_jsonl(path)
        if any(not isinstance(row, dict) or set(row) != {"question_id", "question"} for row in rows):
            raise ValueError("Blind input must contain only question_id and question.")
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))

    if not rows or (expected_count is not None and len(rows) != expected_count):
        raise ValueError(f"Expected {expected_count or 'at least one'} question(s); found {len(rows)}.")
    questions = []
    seen = set()
    for row in rows:
        question_id = row.get("question_id")
        question = row.get("question")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Each question needs a nonempty question_id.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{question_id}: question is empty.")
        if question_id in seen:
            raise ValueError(f"Duplicate question ID: {question_id}")
        seen.add(question_id)
        questions.append({"question_id": question_id, "question": question})
    return questions


class VersionedEvidence:
    def __init__(self, corpus: list[dict], pairs: list[dict]):
        self.corpus = {row["chunk_id"]: row for row in corpus}
        self.pair_ids = {pair["pair_id"] for pair in pairs}
        self.old_to_new = defaultdict(list)
        for pair in pairs:
            old_id, new_id = pair["old_chunk_id"], pair["new_chunk_id"]
            if old_id not in self.corpus or new_id not in self.corpus:
                raise ValueError(f"Pair {pair['pair_id']} has a chunk missing from this corpus.")
            if self.corpus[old_id]["year"] >= self.corpus[new_id]["year"]:
                raise ValueError(f"Pair {pair['pair_id']} does not point to a newer year.")
            self.old_to_new[old_id].append(pair)

    def _annotate(self, hit: dict, rank: int) -> dict:
        chunk_id = hit["chunk_id"]
        row = self.corpus[chunk_id]
        pair_id = row.get("pair_id")
        return {
            **hit,
            "rank": rank,
            "document_id": row.get("document_id"),
            "pair_id": pair_id if pair_id in self.pair_ids else None,
            "outdated": chunk_id in self.old_to_new,
        }

    def select(
        self, ranked: list[dict], top_k: int, *, max_new_candidates: int = 1,
    ) -> tuple[list[dict], list[dict]]:
        if max_new_candidates < 1:
            raise ValueError("max_new_candidates must be positive")
        raw = [self._annotate(hit, rank) for rank, hit in enumerate(ranked[:top_k], 1)]
        by_id = {hit["chunk_id"]: hit for hit in ranked}
        context = []
        seen = set()
        for hit in ranked:
            source_id = hit["chunk_id"]
            pairs = self.old_to_new.get(source_id)
            candidates = [(hit, None)]
            if pairs:
                ordered_pairs = sorted(
                    pairs,
                    key=lambda pair: (
                        -by_id[pair["new_chunk_id"]]["year"],
                        -by_id[pair["new_chunk_id"]]["score"],
                        pair["pair_id"],
                    ),
                )
                latest_year = by_id[ordered_pairs[0]["new_chunk_id"]]["year"]
                latest_pairs = {}
                for pair in ordered_pairs:
                    replacement = by_id[pair["new_chunk_id"]]
                    if replacement["year"] != latest_year:
                        break
                    latest_pairs.setdefault(replacement["chunk_id"], (replacement, pair))
                    if len(latest_pairs) == max_new_candidates:
                        break
                candidates = latest_pairs.values()
            for candidate, selected_pair in candidates:
                chunk_id = candidate["chunk_id"]
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                rank = len(context) + 1
                evidence = self._annotate(candidate, rank)
                evidence["citation_id"] = rank
                if selected_pair is not None:
                    evidence["pair_id"] = selected_pair["pair_id"]
                    evidence["replaces_chunk_id"] = source_id
                context.append(evidence)
                if rank == top_k:
                    return raw, context
        return raw, context


def export(
    retriever: Retriever, questions: list[dict], output: Path, top_k: int,
    version: str, versioned: VersionedEvidence | None,
) -> None:
    if len(retriever.rows) < top_k:
        raise ValueError(f"Requested Top-{top_k}, but the index only has {len(retriever.rows)} chunks.")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            for i, item in enumerate(questions, 1):
                # A replacement may be outside raw Top-K. Score it with the same query.
                candidate_count = len(retriever.rows) if versioned else top_k
                ranked = retriever.retrieve(item["question"], top_k=candidate_count)
                record = {**item, "benchmark_version": version, "embedding_model": MODEL_ID}
                if versioned:
                    raw, context = versioned.select(ranked, top_k)
                    record.update(raw=raw, reranked=context)
                else:
                    record["raw"] = [dict(hit, rank=rank) for rank, hit in enumerate(ranked, 1)]
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"{i}/{len(questions)} {item['question_id']}", file=sys.stderr, flush=True)
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"Exported {len(questions)} questions to {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("blind", "t2"), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, help="Version pairs for the blind evidence export.")
    parser.add_argument("--version", required=True, help="Benchmark release used for the export.")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=Path("outputs/e5_index"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "blind" and args.pairs is None:
        parser.error("--pairs is required for the blind evidence export")
    top_k = args.top_k if args.top_k is not None else (10 if args.kind == "blind" else 50)
    if top_k < 1:
        parser.error("--top-k must be positive")
    try:
        questions = load_questions(args.questions, args.kind, args.expected_count)
        retriever = Retriever(args.corpus, args.index_dir)
        versioned = VersionedEvidence(retriever.rows, read_jsonl(args.pairs)) if args.kind == "blind" else None
        export(retriever, questions, args.output, top_k, args.version, versioned)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
