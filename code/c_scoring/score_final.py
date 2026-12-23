"""Prepare blind review and score the D9 frozen v1.0-final test using Python 3."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


VERSION = 'v1.0-final'
BLIND_HASH = '13605d23777be6f5ebc4591753983b195024c575c93d385b531edf73ba1106d0'
GOLD_HASH = '36354a84c351dca0e6540a4ade1b2556e21e328cc1c4f35c4cfc0be8ad5861bc'
QIDS = [f'q_{i:03d}' for i in range(1, 51)]
SYSTEMS = ('G0', 'G1')
TYPES = {'outdated_premise': 'T1', 'missing_evidence': 'T2'}
LABELS = {'correct': 1, 'partial': 0.5, 'incorrect': 0, 'abstained': 0}
COUNTS = {
    'citation_completeness': ('cited_sentences', 'total_sentences'),
    'citation_recall': ('supported_sentences', 'total_sentences'),
    'citation_precision': ('valid_citations', 'total_citations'),
    'claim_support_rate': ('supported_claims', 'total_claims'),
}
BASE_FIELDS = ('audit_id', 'question_id', 'task', 'question', 'answer', 'reference_answer',
               'reference_evidence', 'citations')
REVIEW_FIELDS = ('reviewer_1', 'label_1', 'reviewer_2', 'label_2', 'adjudicated_label',
                 'total_sentences', 'cited_sentences', 'supported_sentences', 'total_citations',
                 'valid_citations', 'total_claims', 'supported_claims', 'failure_stage', 'notes')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def by_id(rows, field='question_id'):
    output = {}
    for row in rows:
        key = row[field]
        require(key not in output, f'Duplicate {field}: {key}')
        output[key] = row
    return output


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def spreadsheet_text(value):
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def load_predictions(paths):
    predictions = {}
    for path in paths:
        for row in read_jsonl(path):
            qid = row['question_id']
            system = row.get('system') or row.get('mode')
            key = (qid, system)
            require(key not in predictions, f'Duplicate prediction: {key}')
            require(isinstance(row.get('answer'), str) and row['answer'].strip(), f'{key}: missing answer')
            require(type(row.get('abstained')) is bool, f'{key}: abstained must be a boolean')
            require(not row.get('errors'), f'{key}: prediction has errors: {row.get("errors")}')
            require(row.get('benchmark_version', VERSION) == VERSION, f'{key}: wrong prediction version')
            for field in ('citations', 'retrieved'):
                require(isinstance(row.get(field), list), f'{key}: {field} must be a list')
            predictions[key] = row
    require(set(predictions) == {(qid, system) for qid in QIDS for system in SYSTEMS},
            'Expected exactly one G0 and one G1 prediction for each q_001–q_050. Exclude smoke runs.')
    return predictions


def retrieval_metrics(hits, reference):
    relevant = {item['chunk_id'] for item in reference}
    ranks = [rank for rank, hit in enumerate(hits, 1) if hit['chunk_id'] in relevant]
    return {'exact_hit_at_10': int(bool(ranks)), 'reciprocal_rank': 1 / ranks[0] if ranks else 0}


def load_release(args):
    manifest = read_json(args.manifest)
    hashes = manifest['sha256']
    require(manifest['version'] == VERSION and manifest['test_items'] == 50, 'Wrong final manifest')
    require(sha(args.blind) == hashes['blind_test_public'] == BLIND_HASH, 'Final blind SHA-256 mismatch')
    require(sha(args.gold) == hashes['test_gold'] == GOLD_HASH, 'Final gold SHA-256 mismatch')

    blind = by_id(read_jsonl(args.blind))
    gold = by_id(read_jsonl(args.gold))
    mapping = read_json(args.qid_map)
    require(list(blind) == QIDS and set(mapping) == set(QIDS), 'Final qid coverage mismatch')
    mapped_ids = [mapping[qid]['original_question_id'] for qid in QIDS]
    require(len(set(mapped_ids)) == len(QIDS) and set(mapped_ids) == set(gold), 'Invalid gold mapping')
    for qid, original in zip(QIDS, mapped_ids):
        require(blind[qid]['question'] == gold[original]['question'], f'{qid}: mapped gold question mismatch')
    group_overrides = {qid: str(group) for group, members in manifest['t2_same_source_groups'].items()
                       for qid in members}
    require(group_overrides == {'t2_0016': '25817888', 't2_0018': '25817888'}, 'Unexpected T2 groups')
    groups = {qid: group_overrides.get(qid, str(row.get('document_id') or row.get('group_id') or ''))
              for qid, row in gold.items() if row['category'] == 'missing_evidence'}
    require(len(groups) == 11 and len(set(groups.values())) == 10 and all(groups.values()),
            'Final T2 should have 11 items in 10 source groups')
    require(Counter(row['category'] for row in gold.values()) == {'outdated_premise': 39, 'missing_evidence': 11},
            'Unexpected T1/T2 counts')
    return blind, gold, mapping, groups


def prepare(args):
    blind, gold, mapping, groups = load_release(args)
    evidence = by_id(read_jsonl(args.evidence))
    require(set(evidence) == set(QIDS), 'Evidence question coverage mismatch')
    predictions = load_predictions(args.predictions)
    rows, key = [], {}
    rng = random.Random(20261210)
    for qid in QIDS:
        question = blind[qid]['question']
        gid = mapping[qid]['original_question_id']
        answer_key = gold[gid]
        task = TYPES[answer_key['category']]
        ev = evidence[qid]
        require(ev['question'] == question and ev['benchmark_version'] == VERSION and
                ev['embedding_model'] == 'intfloat/e5-large-v2', f'{qid}: evidence release mismatch')
        require(all(len(ev[mode]) == 10 for mode in ('raw', 'reranked')), f'{qid}: expected E5 Top-10')
        hits = {hit['chunk_id']: hit for mode in ('raw', 'reranked') for hit in ev[mode]}
        valid_orders = [[hit['chunk_id'] for hit in ev[mode]] for mode in ('raw', 'reranked')]
        orders = [[hit['chunk_id'] for hit in predictions[qid, system]['retrieved']] for system in SYSTEMS]
        require(orders[0] == orders[1] and orders[0] in valid_orders, f'{qid}: unequal or unexpected retrieval context')
        reference = answer_key.get('gold_evidence') or []
        systems = rng.sample(SYSTEMS, len(SYSTEMS))
        for slot, system in zip(('A', 'B'), systems):
            p = predictions[qid, system]
            require(p.get('question', question) == question, f'{qid} {system}: prediction question mismatch')
            for hit in p['retrieved']:
                source = hits[hit['chunk_id']]
                require(hit.get('text', source['text']) == source['text'], f'{qid} {system}: context text changed')
            audit_id = f'{qid}_{slot}'
            context = set(orders[0])
            quote_checks = []
            temporal = False
            for citation in p['citations']:
                chunk = citation.get('chunk_id')
                quoted = citation.get('supporting_quote')
                quote_checks.append(bool(chunk in context and quoted and quoted in hits[chunk]['text']))
                if task == 'T1' and chunk in context and hits[chunk].get('year') and answer_key.get('gold_year'):
                    temporal |= (int(hits[chunk]['year']) >= int(answer_key['gold_year']) and
                                 hits[chunk].get('version_role') == 'new')
            key[audit_id] = {
                'qid': qid, 'system': system, 'task': task, 'source_group': groups.get(gid),
                'abstained': p['abstained'], 'citations': len(quote_checks), 'exact_quotes': sum(quote_checks),
                'temporal': int(temporal) if task == 'T1' else None,
                'retrieval': {mode: retrieval_metrics(ev[mode], reference) for mode in ('raw', 'reranked')}
                if task == 'T1' and reference else None,
            }
            prompt = dict(zip(BASE_FIELDS, (audit_id, qid, task, question, p['answer'],
                                           answer_key.get('gold_answer'),
                                           json.dumps(reference, ensure_ascii=False),
                                           json.dumps(p['citations'], ensure_ascii=False))))
            rows.append({field: spreadsheet_text(value) for field, value in prompt.items()})
    paths = [args.manifest, args.blind, args.gold, args.qid_map, args.evidence, *args.predictions]
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / 'audit.csv', (*BASE_FIELDS, *REVIEW_FIELDS), rows)
    write_json(args.out / 'grading_key.private.json', {
        'version': VERSION, 'input_hashes': [{'file': str(path), 'sha256': sha(path)} for path in paths],
        'items': key,
    })
    print(f'Prepared {len(rows)} blinded review rows at {args.out / "audit.csv"}')


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def review_label(entry, info):
    ident = entry['audit_id']
    first, second, decision = (entry[field].strip().lower() for field in
                               ('label_1', 'label_2', 'adjudicated_label'))
    require(first in LABELS and entry['reviewer_1'].strip(), f'{ident}: missing or invalid first review')
    if second:
        require(second in LABELS and entry['reviewer_2'].strip() and
                entry['reviewer_2'].strip().casefold() != entry['reviewer_1'].strip().casefold(),
                f'{ident}: invalid second review')
    if second and first != second:
        require(decision in LABELS and entry['notes'].strip(), f'{ident}: resolve reviewer disagreement in notes')
    if decision:
        require(second and decision in LABELS, f'{ident}: adjudication requires a valid second review')
    result = decision or first
    if info['task'] == 'T1' and info['abstained']:
        require(result in {'incorrect', 'abstained'}, f'{ident}: T1 abstention must score zero')
    require(result != 'abstained' or (info['task'] == 'T1' and info['abstained']),
            f'{ident}: use correct, partial or incorrect for T2 and non-abstained answers')
    return first, second, result


def review_counts(entry):
    counts = {}
    for field in dict.fromkeys(field for fields in COUNTS.values() for field in fields):
        value = entry[field].strip()
        require(not value or value.isascii() and value.isdecimal(), f'{entry["audit_id"]}: invalid {field}')
        counts[field] = int(value) if value else None
    for numerator, denominator in (*COUNTS.values(), ('supported_sentences', 'cited_sentences')):
        a, b = counts[numerator], counts[denominator]
        require(a is None or b is None or a <= b, f'{entry["audit_id"]}: {numerator} exceeds {denominator}')
    return counts


def summarize(items):
    answered = [x for x in items if not x['abstained']]
    result = {'n': len(items), 'answered': len(answered), 'coverage': len(answered) / len(items),
              'abstention_rate': 1 - len(answered) / len(items),
              'weighted_correctness': mean(x['score'] for x in items),
              'n_correct': sum(x['score'] == 1 for x in items),
              'n_partial': sum(x['score'] == 0.5 for x in items)}
    result['error_rate_all'] = 1 - result['weighted_correctness']
    result['error_rate_answered'] = 1 - mean(x['score'] for x in answered) if answered else None
    if items[0]['task'] == 'T2':
        groups = defaultdict(list)
        for item in items:
            groups[item['source_group']].append(item['score'])
        result.update(t2_accuracy=result['weighted_correctness'], false_answer_rate=result['error_rate_all'],
                      t2_groups=len(groups), source_group_accuracy=mean(mean(g) for g in groups.values()),
                      t2_any_citation_rate=mean(bool(x['citations']) for x in items))
    else:
        result['temporal_accuracy'] = mean(x['temporal'] for x in items)
        result['exact_quote_rate'] = ratio(sum(x['exact_quotes'] for x in items), sum(x['citations'] for x in items))
        for name, (num, den) in COUNTS.items():
            rated = [x['counts'] for x in answered if x['counts'][num] is not None and x['counts'][den] is not None]
            result[f'{name}_rated_answers'] = len(rated)
            result[name] = ratio(sum(x[num] for x in rated), sum(x[den] for x in rated)) if len(rated) == len(answered) else None
    return result


def agreement(pairs):
    if not pairs:
        return {'n': 0, 'agreement': None, 'cohens_kappa': None}
    left, right = (Counter(pair[i] for pair in pairs) for i in (0, 1))
    observed = mean(a == b for a, b in pairs)
    expected = sum(left[score] * right[score] for score in set(LABELS.values())) / len(pairs) ** 2
    return {'n': len(pairs), 'agreement': observed,
            'cohens_kappa': (observed - expected) / (1 - expected) if expected < 1 else None}


def score(args):
    prepared = read_json(args.key)
    require(prepared['version'] == VERSION, 'Wrong grading key version')
    key = prepared['items']
    with args.audit.open(encoding='utf-8-sig', newline='') as stream:
        audit = by_id(csv.DictReader(stream), 'audit_id')
    require(set(audit) == set(key), 'Audit review IDs do not match the grading key')
    groups = defaultdict(list)
    pairs, scored = [], []
    for ident, info in key.items():
        entry = audit[ident]
        require(entry['question_id'] == info['qid'] and entry['task'] == info['task'],
                f'{ident}: audit question or task was changed')
        first, second, label = review_label(entry, info)
        if second:
            pairs.append((LABELS[first], LABELS[second]))
        record = {**info, 'score': LABELS[label], 'counts': review_counts(entry)}
        groups[info['system'], info['task']].append(record)
        scored.append({'audit_id': ident, 'question_id': info['qid'], 'system': info['system'],
                       'task': info['task'], 'source_group': info['source_group'], 'label': label,
                       'score': LABELS[label], 'abstained': info['abstained'],
                       'failure_stage': spreadsheet_text(entry['failure_stage']),
                       'notes': spreadsheet_text(entry['notes'])})
    metrics = [{'system': sys, 'task': task, **summarize(rows)} for (sys, task), rows in sorted(groups.items())]
    t1 = groups['G0', 'T1']
    retrieval = {mode: {'n': len(rows), **{metric: mean(r[metric] for r in rows)
                                          for metric in ('exact_hit_at_10', 'reciprocal_rank')}}
                 for mode in ('raw', 'reranked')
                 if (rows := [x['retrieval'][mode] for x in t1 if x['retrieval']])}
    t2 = {row['system']: row for row in metrics if row['task'] == 'T2'}
    contrasts = {field: t2['G1'][field] - t2['G0'][field]
                 for field in ('t2_accuracy', 'source_group_accuracy')}
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / 'scored_items.csv', tuple(scored[0]), scored)
    write_csv(args.out / 'metrics.csv', tuple(dict.fromkeys(field for row in metrics for field in row)), metrics)
    write_json(args.out / 'summary.json', {
        'benchmark_version': VERSION, 'input_hashes': prepared['input_hashes'],
        'audit_sha256': sha(args.audit), 'metrics': metrics, 't2_delta_g1_minus_g0': contrasts,
        'review_agreement': agreement(pairs), 't1_retrieval': retrieval,
    })
    print(f'Scored {len(scored)} answers. Results: {args.out}')


def template(args):
    require(sha(args.blind) == BLIND_HASH, 'Final blind SHA-256 mismatch')
    rows = ({'audit_id': f'{row["question_id"]}_{slot}', 'question_id': row['question_id'],
             'question': spreadsheet_text(row['question'])}
            for row in read_jsonl(args.blind) for slot in ('A', 'B'))
    write_csv(args.out, (*BASE_FIELDS, *REVIEW_FIELDS), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, action, required in (
        ('template', template, ('blind', 'out')),
        ('prepare', prepare, ('blind', 'gold', 'qid-map', 'manifest', 'evidence', 'out')),
        ('score', score, ('audit', 'key', 'out')),
    ):
        command = commands.add_parser(name)
        for field in required:
            command.add_argument(f'--{field}', required=True, type=Path)
        if name == 'prepare':
            command.add_argument('--predictions', required=True, nargs='+', type=Path)
        command.set_defaults(action=action)
    args = parser.parse_args()
    try:
        args.action(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f'Scoring error: {error}\n')


if __name__ == '__main__':
    main()
