"""Verify archived hard-pairs outcomes on CPU without models or API calls.

This recomputes accuracies and paired counts from saved scorer decisions.
It does not independently rescore answers or estimate training-seed variance.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

TASKS = ('piqa', 'hellaswag', 'ifeval', 'gsm8k')


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row['split'], row['arm']
        if row['task'] not in TASKS or type(row['correct']) is not bool:
            raise ValueError('Unknown task or nonboolean outcome')
        if row['id'] in groups[key]:
            raise ValueError('Duplicate outcome ID')
        groups[key][row['id']] = row
    result = {}
    for split in sorted({key[0] for key in groups}):
        arms = {arm: values for (part, arm), values in groups.items() if part == split}
        if 'sft' not in arms:
            raise ValueError('Missing SFT comparison arm')
        scores, comparisons = {}, {}
        for arm, index in arms.items():
            if set(index) != set(arms['sft']):
                raise ValueError('Arms have mismatched question IDs')
            task_scores = {}
            paired = {}
            for task in TASKS:
                subset = [r for r in index.values() if r['task'] == task]
                if not subset:
                    raise ValueError('Missing task')
                changes = []
                for row in subset:
                    reference = arms['sft'][row['id']]
                    if reference['task'] != task:
                        raise ValueError('Task changed between arms')
                    changes.append(int(row['correct']) - int(reference['correct']))
                task_scores[task] = 100 * sum(r['correct'] for r in subset) / len(subset)
                paired[task] = dict(n=len(subset), gained=changes.count(1), lost=changes.count(-1))
            task_scores['mean'] = math.fsum(task_scores.values()) / len(TASKS)
            scores[arm] = task_scores
            comparisons[arm] = paired
        result[split] = dict(scores=scores, paired_against_sft=comparisons)
    return result


def verify(folder):
    manifest = json.loads((folder / 'evidence-manifest.json').read_text(encoding='utf-8'))
    for name, expected in [('outcomes.jsonl.gz', manifest['sha256']),
                           ('metrics.json', manifest['metrics_sha256'])]:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
    with gzip.open(folder / 'outcomes.jsonl.gz', 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != manifest['rows']:
        raise ValueError('Outcome count mismatch')
    actual = summarize(rows)
    published = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))['results']
    if set(actual) != set(published):
        raise ValueError('Result split mismatch')
    for split, result in actual.items():
        if set(result['scores']) != set(published[split]['scores']):
            raise ValueError('Published arm mismatch')
        for arm, values in result['scores'].items():
            for metric, value in values.items():
                if not math.isclose(value, published[split]['scores'][arm][metric], abs_tol=1e-9):
                    raise ValueError(f'Published score mismatch: {split}/{arm}/{metric}')
        for task, counts in result['paired_against_sft']['dpo'].items():
            if counts != {k: published[split]['dpo']['tasks'][task][k] for k in counts}:
                raise ValueError('Published DPO paired counts mismatch')
    return actual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('docs/hard-pairs-v3-results'))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(dict(verified=True, results=verify(args.data_dir)), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
