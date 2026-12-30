"""Where does the VideoXum strength of visual shot GC alone (tau 0.075, videoxum_shot_check.py) come from? No training,
untrained terms only (identical for every seed), each scored alone, 4000 test videos:
  a  frame GC                 CTVSUM's untrained global consistency per frame (each frame vs all frames)
  b  frame GC pooled          (a) averaged within each KTS shot                          a -> b: smoothing
  c  shot vs frames GC        shot mean vs all frames (long shots still weigh more)      b -> c: shot-mean representation
  d  shot vs shots GC         shot mean vs all shot means, each shot counted once         c -> d: equal weighting of shots
     (d) is the term of videoxum_shot_check.py
Also MoSu (670 distinct test videos) for the same four, to see whether the pattern holds there.
Evaluation: adaptive_gc_mosu_exp.evaluate (tau against the annotators' mean); Wilcoxon between neighbouring steps.

Usage: PYTHONPATH=. python experiments/videoxum_shot_decompose.py [--workers 5]
"""
import argparse
import json
from multiprocessing import Pool

import h5py
import numpy as np
from scipy.stats import wilcoxon

from adaptive_gc_grid import norm01
from shot_level_check import unit

FILES = {'videoxum': 'data/interim/eccv16_dataset_videoxum_clip.h5', 'mosu': 'data/interim/eccv16_dataset_mosu_clip.h5'}
ROWS = ['a frame GC', 'b frame GC pooled in shots', 'c shot mean vs frames GC', 'd shot mean vs shots GC']


def gc_rows(x, shot):
    x = unit(x)
    _, inv = np.unique(shot, return_inverse=True)
    lse = lambda D: np.log(np.exp(-2 * D).mean(1))                     # CTVSUM's uniformity on distances D
    a = norm01(lse(2 - 2 * x @ x.T))
    b = norm01(np.bincount(inv, weights=a)[inv] / np.bincount(inv)[inv])
    S = unit(np.stack([x[inv == i].mean(0) for i in range(inv.max() + 1)]))
    c = norm01(lse(2 - 2 * S @ x.T))[inv]
    d = norm01(lse(2 - 2 * S @ S.T))[inv]
    return dict(zip(ROWS, (a, b, c, d)))


def task(args):
    name, keys = args
    from adaptive_gc_mosu_exp import evaluate
    out = {}
    with h5py.File(FILES[name], 'r') as f:
        for k in keys:
            v = f[k]
            shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
            out[k] = {lb: evaluate(v, s)[1] for lb, s in gc_rows(v['features'][...], shot).items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    for name in ('videoxum', 'mosu'):
        splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
        keys = sorted({k for s in splits for k in s['test_keys']})
        chunks = [(name, keys[i::args.workers * 4]) for i in range(args.workers * 4)]
        res = {}
        with Pool(args.workers) as pool:
            for out in pool.map(task, chunks):
                res.update(out)
        T = {lb: np.array([res[k][lb] for k in keys]) for lb in ROWS}
        print(f'\n== {name}: {len(keys)} distinct test videos, untrained GC variants alone (tau)')
        for i, lb in enumerate(ROWS):
            test = ''
            if i:
                d = T[lb] - T[ROWS[i - 1]]
                d = d[~np.isnan(d)]
                test = f'   vs {ROWS[i - 1][0]}: dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g}'
            print(f'   {lb:28s} tau {np.nanmean(T[lb]):+.4f}{test}', flush=True)


if __name__ == '__main__':
    main()
