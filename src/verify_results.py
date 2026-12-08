"""Check saved batch times and recompute extraction scores from the model responses."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median

from dataset import FIELDS, load_pages, quality


ROOT = Path(__file__).resolve().parents[1]
CONFIGURATIONS = {
    'eager_1': ('Eager', 1),
    'sdpa_1': ('SDPA', 1),
    'fa2_1': ('FlashAttention-2', 1),
    'sdpa_4': ('SDPA', 4),
    'fa2_4': ('FlashAttention-2', 4),
}


def same_scores(computed, saved):
    if isinstance(computed, dict):
        return computed.keys() == saved.keys() and all(
            same_scores(value, saved[key]) for key, value in computed.items()
        )
    if isinstance(computed, float):
        return isclose(computed, saved, rel_tol=0, abs_tol=1e-12)
    return computed == saved


def verify(results_path, data_dir):
    samples = load_pages(data_dir)
    result = json.loads(results_path.read_text(encoding='utf8'))
    pages = len(samples)
    if not result['complete'] or result['pages'] != pages or result['repeats'] != 3:
        raise ValueError('Use a completed benchmark with three passes and the matching set of pages.')
    if set(result['runs']) != set(CONFIGURATIONS):
        raise ValueError('Expected all five backend and batch-size configurations.')

    print(f'{"Configuration":<27} {"Pages/min":>9} {"Median s/batch":>14} {"Peak GiB":>9} {"Correct":>9}')
    for key, (backend, batch_size) in CONFIGURATIONS.items():
        passes = result['runs'][key]['passes']
        if len(passes) != result['repeats']:
            raise ValueError(f'{key}: missing timed passes')
        for i, record in enumerate(passes, 1):
            times = record['batch_seconds']
            label = f'{key}, pass {i}'
            if len(times) != pages // batch_size or any(t <= 0 for t in times):
                raise ValueError(f'{label}: expected one positive time per batch')
            if not isclose(sum(times), record['seconds'], rel_tol=1e-9):
                raise ValueError(f'{label}: batch timings do not sum to pass time')
            outputs = record['outputs']
            if len(outputs) != pages or not same_scores(quality(samples, outputs), record['quality']):
                raise ValueError(f'{label}: extraction scores do not match the reference')

        rate = pages * 60 / median(record['seconds'] for record in passes)
        latency = median(t for record in passes for t in record['batch_seconds'])
        memory = max(record['peak_gib'] for record in passes)
        correct = sum(field['correct'] for field in passes[-1]['quality']['scores'].values())
        count = f'{correct}/{pages * len(FIELDS)}'
        name = f'{backend}, batch {batch_size}'
        print(f'{name:<27} {rate:9.2f} {latency:14.2f} {memory:9.2f} {count:>9}')
    print(f'Checked batch times and extraction scores for {len(CONFIGURATIONS) * result["repeats"]} saved passes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/benchmark.json',
                        help='completed benchmark JSON (default: results/benchmark.json)')
    parser.add_argument('--data', type=Path, default=ROOT / 'data',
                        help='folder with reference.json and page images (default: data/)')
    args = parser.parse_args()
    verify(args.results, args.data)
