"""Descriptive paired block bootstrap for existing out-of-fold predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path, model):
    with path.open(newline='') as stream:
        return {r['pair']: (r['block'], r['fold'], int(r['label']), int(r[model]))
                for r in csv.DictReader(stream)}


def compare(a, b, repeats, seed):
    if a.keys() != b.keys() or any(a[k][:3] != b[k][:3] for k in a):
        raise ValueError('Comparisons require the same pairs, blocks, folds and labels')
    keys = sorted(a)
    y = np.array([a[k][2] for k in keys])
    p, q = (np.array([d[k][3] for k in keys]) for d in (a, b))
    blocks, index = np.unique([a[k][0] for k in keys], return_inverse=True)
    stats = np.column_stack([np.bincount(index, weights=t, minlength=len(blocks))
                            for m in (p, q) for t in (y*m, (1-y)*m, y*(1-m))])

    def f1(counts):
        tp = counts[..., 0]
        return 2*tp / np.maximum(1, 2*tp + counts[..., 1] + counts[..., 2])

    rng = np.random.default_rng(seed)
    dates = np.array([g[:10] for g in blocks])
    draws = [rng.choice(i, size=(repeats, len(i))) for d in np.unique(dates)
             for i in [np.flatnonzero(dates == d)]]
    samples = stats[np.concatenate(draws, axis=1)].sum(axis=1)
    delta = (f1(samples[:, :3]) - f1(samples[:, 3:])) * 100
    agg = stats.sum(axis=0)
    return dict(pairs=len(y), blocks=len(blocks), delta_f1_points=float(100*(f1(agg[:3])-f1(agg[3:]))),
                interval_95_points=np.quantile(delta, [.025, .975]).tolist(),
                corrected=int(np.sum((p == y) & (q != y))),
                introduced=int(np.sum((p != y) & (q == y))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('candidate_model')
    parser.add_argument('reference', type=Path)
    parser.add_argument('reference_model')
    parser.add_argument('--repeats', type=int, default=10000)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    print(json.dumps(compare(read(args.candidate, args.candidate_model),
                             read(args.reference, args.reference_model), args.repeats, 744), indent=2))
