"""Run the five dev questions through B's offline G0/G1 modules."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile


B_MODULES = (
    "__init__.py",
    "generator.py",
    "claim_extractor.py",
    "verifier.py",
    "abstention.py",
    "relevance.py",
    "pipeline.py",
)


def run(evidence_path: Path, b_zip: Path, output_path: Path) -> None:
    with evidence_path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != 5 or len({row["question_id"] for row in rows}) != 5:
        raise ValueError("Use e5_evidence_dev5.jsonl with five unique dev questions.")
    if any(not row["reranked"] for row in rows):
        raise ValueError("Each dev question needs a nonempty reranked evidence list.")

    predictions = []
    with TemporaryDirectory() as directory:
        package = Path(directory) / "b_pipeline"
        package.mkdir()
        with ZipFile(b_zip) as archive:
            for name in B_MODULES:
                (package / name).write_bytes(archive.read(f"b_pipeline/{name}"))

        sys.path.insert(0, directory)
        try:
            from b_pipeline import ExtractiveGenerator, LexicalVerifier, answer_question

            generator = ExtractiveGenerator()
            verifier = LexicalVerifier()
            for row in rows:
                evidence = row["reranked"]
                draft = generator.generate(row["question"], evidence)
                shared = SimpleNamespace(
                    name=generator.name,
                    generate=lambda question, evidence: deepcopy(draft),
                )
                for system in ("G0", "G1"):
                    result = answer_question(
                        row["question_id"], row["question"], evidence,
                        system=system, generator=shared, verifier=verifier,
                    )
                    result.update(
                        benchmark_version=row["benchmark_version"],
                        embedding_model=row["embedding_model"],
                        mode="e5_dev_offline_smoke",
                    )
                    predictions.append(result)
        finally:
            sys.path.pop(0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for result in predictions:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Ran {len(rows)} dev questions in G0 and G1. Wrote {len(predictions)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("e5_evidence_dev5.jsonl"))
    parser.add_argument("--b-zip", type=Path, default=Path("b_pipeline.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dev5_offline_predictions.jsonl"))
    args = parser.parse_args()
    run(args.evidence, args.b_zip, args.output)


if __name__ == "__main__":
    main()
