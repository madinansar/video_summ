"""Out-of-sample test on VideoXum of the MoSu exploratory finding of mosu_shot_check.py (no training):
adding visual shot GC (typicality of a shot's mean CLIP feature among the video's KTS shots, each shot counted once)
raised MoSu tau 0.0833 -> 0.0968 (+0.013, p 3e-11). VideoXum: 4000 test videos (disjoint fifths, each tested once
per seed), visual CLIP 512-d only, KTS change_points from make_videoxum_h5.py, cached CTVSUM terms (3 seeds).

Pre-specified PRIMARY test: base = trained LD x untrained GC (the recipe VideoXum's nested selection picked on every
split, adaptive_gc_videoxum_analysis.py) + 0.2 visual shot GC; Wilcoxon on per-video tau (mean over seeds).
Secondary (same term, other bases): trained CTVSUM (LD x GC x UNQ); hybrid visual (untrained LD x untrained GC x UNQ,
the visual part of the MoSu base).
Controls / exploratory: + 0.2 pooled frame score (smoothing only), + 0.2 short shots, + 0.2 visual shot LD (K = 2,
expected to hurt in a typicality dataset); alone: shot GC, shot LD, short shots, position 'earlier is better'.
Evaluation: adaptive_gc_mosu_exp.evaluate (tau against the mean of the 10 annotators), as in the VideoXum analysis.

Usage: PYTHONPATH=. python experiments/videoxum_shot_check.py [--workers 5]
"""
import argparse
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
from scipy.stats import wilcoxon

from adaptive_gc_grid import norm01, terms
from shot_level_check import shot_terms

H5 = 'data/interim/eccv16_dataset_videoxum_clip.h5'
W = 0.2
BASES = {'trained LD x GC (nested pick)': ('trained', 'raw', 0), 'trained CTVSUM': ('trained', 'trained', 1),
         'hybrid visual': ('raw', 'raw', 1)}
PRIMARY = 'trained LD x GC (nested pick) | + 0.2 visual shot GC'
G = {}


def init():
    G['cache'] = pickle.load(open('text_exp_logs/adaptive_gc_videoxum.pkl', 'rb'))


def task(args):
    seed, s = args
    from adaptive_gc_mosu_exp import evaluate
    out = {}
    with h5py.File(H5, 'r') as f:
        for k, c in G['cache'][('clip', seed, s)].items():
            v = f[k.lstrip('/')]
            shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
            st = shot_terms(v['features'][...], shot, ks=(2,))
            _, inv = np.unique(shot, return_inverse=True)
            short = 1 - st['length']
            T = len(shot)
            rows = {}
            for bn, rc in BASES.items():
                b = norm01(terms(c, *rc, 1.0))
                pooled = norm01(np.bincount(inv, weights=b)[inv] / np.bincount(inv)[inv])
                rows[f'{bn} | base'] = b
                rows[f'{bn} | + 0.2 visual shot GC'] = b + W * st['GC']
                if bn.startswith('trained LD'):
                    rows[f'{bn} | + 0.2 pooled frame score (control)'] = b + W * pooled
                    rows[f'{bn} | + 0.2 short shots (control)'] = b + W * short
                    rows[f'{bn} | + 0.2 visual shot LD (expected to hurt)'] = b + W * st['LD k2']
            rows['alone | visual shot GC'] = st['GC']
            rows['alone | visual shot LD'] = st['LD k2']
            rows['alone | short shots'] = short
            rows['alone | position: earlier is better'] = 1 - np.arange(T) / max(T - 1, 1)
            out[k] = {lb: evaluate(v, norm01(x))[1] for lb, x in rows.items()}
    return seed, s, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    seeds = sorted({sd for _, sd, _ in pickle.load(open('text_exp_logs/adaptive_gc_videoxum.pkl', 'rb'))})
    with Pool(args.workers, initializer=init) as pool:
        res = pool.map(task, [(sd, s) for sd in seeds for s in range(5)])
    per_video, per_seed = {}, {}
    for seed, _, out in res:
        for k, d in out.items():
            for lb, tau in d.items():
                per_video.setdefault(lb, {}).setdefault(k, []).append(tau)
                per_seed.setdefault(lb, {}).setdefault(seed, []).append(tau)
    with h5py.File(H5, 'r') as f:
        n = [len(f[k.lstrip('/')]['change_points']) for k in per_video[PRIMARY]]
    print(f'VideoXum: {len(n)} test videos, shots per video {min(n)}-{max(n)} (median {int(np.median(n))}), '
          f'seeds {seeds}; Wilcoxon on per-video tau (mean over seeds) vs the row\'s base')
    for lb in per_seed:
        bn = lb.split('|')[0].strip()
        ref = f'{bn} | base' if bn in BASES else None
        m = [np.nanmean(x) for x in per_seed[lb].values()]
        test = ''
        if ref and lb != ref:
            ks = sorted(per_video[ref])
            d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in ks])
            d = d[~np.isnan(d)]
            test = f'   dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g}'
        tag = '   <- PRIMARY' if lb == PRIMARY else ''
        print(f'   {lb:68s} tau {np.mean(m):+.4f} ± {np.std(m):.4f}{test}{tag}', flush=True)


if __name__ == '__main__':
    main()
