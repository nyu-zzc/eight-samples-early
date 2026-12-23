"""Separate training range, sampling distribution and assignment using saved counts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from audit import counts, OFFSETS, SEEDS, IDS, WINDOWS

ROOT = Path(__file__).resolve().parent / 'results'
BANDS = {'aligned': (0,), 'near': (-2, 2, -4, 4, -8, 8),
         'far': (-16, 16), 'shifted': OFFSETS[1:]}
PAIRS = [('fixed16','fixed8'), ('radius16','fixed8'),
         ('radius16','fixed16'), ('radius16','batch_replay'),
         ('batch_replay','fixed16')]


def group(x, band):
    return x[..., [OFFSETS.index(s) for s in BANDS[band]]]


def read_replays(root):
    """Axes are replay, training seed, held-out participant and test shift."""
    a = np.full((5, len(SEEDS['loso']), len(IDS['loso']), len(OFFSETS)), -1, dtype=int)
    with (root/'loso_replay'/'scores.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            r, s, i, d = (int(row[k]) for k in ('repeat', 'seed', 'subject', 'offset'))
            assert 1 <= r <= 5 and row['arm'] == 'batch_replay'
            key = r-1, SEEDS['loso'].index(s), IDS['loso'].index(i), OFFSETS.index(d)
            hit = int(row['correct'])
            assert a[key] == -1 and int(row['n']) == WINDOWS and 0 <= hit <= WINDOWS
            assert abs(float(row['accuracy']) * WINDOWS - hit) < 1e-8
            a[key] = hit
    assert (a >= 0).all(), 'Incomplete replay grid'
    return a


def load(root):
    # The new analysis follows the candidate selected in the archived development run.
    selected = json.loads((root/'selection.json').read_text(encoding='utf-8-sig'))['primary']
    if selected != 'radius16':
        raise ValueError('The comparison is defined for the loss-guided radius16 candidate.')
    held = counts(root/'test'/'scores.csv', 'test')
    held.update(counts(root/'batch'/'scores.csv', 'test', batch=True))
    folds = counts(root/'loso'/'scores.csv', 'loso')
    replays = read_replays(root)
    # Each model has equal weight. Never count the five replays as new participants.
    folds['batch_replay'] = replays.mean(axis=0)
    return held, folds, replays


def summarize(root):
    held, folds, replays = load(root)
    for stage, data in [('test', held), ('loso', folds)]:
        for a, b in PAIRS:
            for band in BANDS:
                net = group(data[a] - data[b], band)
                people = net.sum(axis=(0, 2))
                seeds = net.sum(axis=(1, 2))
                n = net.size * WINDOWS
                yield dict(split=stage, treatment=a, comparator=b, offsets=band,
                           decisions_per_run=n, mean_net_correct=round(net.sum(), 6),
                           change_pp=round(100*net.sum()/n, 7),
                           people_up=int((people>1e-8).sum()), people_down=int((people < -1e-8).sum()),
                           seeds_up=int((seeds>1e-8).sum()), seeds_down=int((seeds < -1e-8).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=ROOT)
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    rows = list(summarize(args.results))
    path = args.results/'matching.csv'
    if args.verify_only:
        with path.open(encoding='utf-8-sig', newline='') as f:
            expected = [{k: str(v) for k, v in row.items()} for row in rows]
            assert list(csv.DictReader(f)) == expected, 'Matching analysis is stale'
    else:
        with path.open('w', encoding='utf-8', newline='') as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    for r in rows:
        if r['offsets'] == 'shifted':
            print('{split} {treatment} vs {comparator} {change_pp:+.4f} pp'.format(**r))
    _, folds, replays = load(args.results)
    gains = group(folds['radius16'] - replays, 'shifted').mean(axis=(1, 2, 3))*100/WINDOWS
    print('LOSO differences in pp for five reassignments:', gains.round(5))

if __name__ == '__main__':
    main()
