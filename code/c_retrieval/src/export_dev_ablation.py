"""Export matched one-candidate and two-candidate E5 dev evidence."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from export_e5 import VersionedEvidence, load_questions, read_jsonl
from retriever import MODEL_ID, Retriever


FILENAMES = ('e5_evidence_dev_top1.jsonl', 'e5_evidence_dev_top2.jsonl')


def export_variants(retriever, versioned, questions, version, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staged, ExitStack() as stack:
        paths = [Path(staged) / name for name in FILENAMES]
        streams = [stack.enter_context(path.open('w', encoding='utf-8', newline='\n')) for path in paths]
        for number, question in enumerate(questions, 1):
            ranked = retriever.retrieve(question['question'], top_k=len(retriever.rows))
            for max_candidates, stream in enumerate(streams, 1):
                raw, context = versioned.select(ranked, 10, max_new_candidates=max_candidates)
                if len(raw) != 10 or len(context) != 10:
                    raise ValueError(f"{question['question_id']}: expected 10 raw and 10 reranked hits")
                for hit in raw + context:
                    hit.setdefault('citation_id', None)
                    hit.setdefault('replaces_chunk_id', None)
                row = {**question, 'benchmark_version': version, 'embedding_model': MODEL_ID,
                       'raw': raw, 'reranked': context}
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(f"{number}/{len(questions)} {question['question_id']}", flush=True)
        stack.close()
        for path in paths:
            path.replace(output_dir / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--corpus', type=Path, default=Path('data/corpus.jsonl'))
    parser.add_argument('--pairs', type=Path, default=Path('pairs.jsonl'))
    parser.add_argument('--index-dir', type=Path, default=Path('outputs/e5_index'))
    parser.add_argument('--out-dir', type=Path, default=Path('outputs/dev_ablation'))
    args = parser.parse_args()
    try:
        questions = load_questions(args.questions, 'blind', 32)
        retriever = Retriever(args.corpus, args.index_dir)
        versioned = VersionedEvidence(retriever.rows, read_jsonl(args.pairs))
        export_variants(retriever, versioned, questions, args.version, args.out_dir)
    except (KeyError, ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'Dev evidence export failed: {error}\n')


if __name__ == '__main__':
    main()
