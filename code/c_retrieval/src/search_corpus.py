import argparse
import json
import sys
from pathlib import Path

from retriever import Retriever, build_index


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search a guideline corpus with E5. Set E5_DEVICE=cuda to use a GPU."
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build-index", action="store_true", help="Encode all passages once.")
    action.add_argument("--query", help="English question to search for.")
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=Path("outputs/e5_index"))
    parser.add_argument("--batch-size", type=positive_int, default=8, help="Passages per build batch.")
    parser.add_argument("--top-k", type=positive_int, default=10)
    parser.add_argument("--year-from", type=int, help="Earliest year to include, inclusive.")
    parser.add_argument("--json", action="store_true", help="Print a JSON list for queries.")
    args = parser.parse_args()

    if args.query is not None and not args.query.strip():
        parser.error("--query must not be blank")
    try:
        if args.build_index:
            metadata = build_index(args.corpus, args.index_dir, args.batch_size)
            print(f"Indexed {metadata['chunk_count']} passages in {args.index_dir}")
            return 0
        results = Retriever(args.corpus, args.index_dir).retrieve(
            args.query, top_k=args.top_k, year_from=args.year_from
        )
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Search failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif results:
        for rank, result in enumerate(results, start=1):
            print(
                f"{rank}. {result['title']} ({result['year']}, {result['org']}) "
                f"| {result['chunk_id']} | {result['score']:.4f}"
            )
            print(result["text"])
            print()
    else:
        print("No passages match the filters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
