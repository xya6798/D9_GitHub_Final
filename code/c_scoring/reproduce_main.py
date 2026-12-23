"""Replay the official scoring ledger and verify the frozen report tables."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import score_final

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / 'audit' / 'c_scoring'
EXPECTED = ROOT / 'results' / 'confirmed_metrics'


def verify(output):
    key_path = LEDGER / 'grading_key.json'
    key = score_final.read_json(key_path)
    for item in key['input_hashes']:
        path = ROOT / item['file']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f"Frozen input differs: {item['file']}")

    score_final.score(argparse.Namespace(
        key=key_path, audit=LEDGER / 'ratings.csv', out=output,
    ))
    # Compare CSV semantically across Windows and Unix.
    for name in ('metrics.csv', 'scored_items.csv'):
        actual = (output / name).read_text(encoding='utf-8-sig')
        expected = (EXPECTED / name).read_text(encoding='utf-8-sig')
        if actual != expected:
            raise ValueError(f"Official output differs: {name}")

    actual = score_final.read_json(output / 'summary.json')
    expected = score_final.read_json(EXPECTED / 'summary.json')
    # Portable paths and the reduced ledger alter provenance fields only.
    for field in ('input_hashes', 'audit_sha256'):
        del actual[field], expected[field]
    if actual != expected:
        raise ValueError('Official summary values differ')
    print('Verified: official metrics, all 100 scored items, and report summary.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Keep results in a new output directory')
    args = parser.parse_args()
    try:
        if args.out:
            verify(args.out)
        else:
            with tempfile.TemporaryDirectory(prefix='d9-score-') as directory:
                verify(Path(directory) / 'official')
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Reproduction failed: {error}\n')


if __name__ == '__main__':
    main()

