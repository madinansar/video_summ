"""Few-shot calibration that chooses the family AND the modalities (no training, no titles).

Why not generic_family_check.py's formula: there shot GC sat inside a product with frame LD; on VideoXum (visual only)
that alone cut typicality from 0.054 to 0.023. Here the visual-only families that work are generalised to a modality
subset M (equal weights over M, the 0.2 shot weight as before):
  typicality(M) = mean_{m in M} (LD_m * GC_m) [frame]  + 0.2 * mean_{m in M} shot GC_m
  rarity(M)     = mean_{m in M} LD_m [frame]           + 0.2 * mean_{m in M} shot LD_m
M = {visual} gives exactly the visual-only families. Untrained terms (generic_family_check.modality_terms).
Options: 2 families x 7 non-empty subsets of {visual, text, audio} = 14 (TVSum, SumMe, MoSu; VideoXum has visual only).
A video lacking every modality of M (no audio) falls back to visual.
Per-video tau of every option is cached (text_exp_logs/calibrate_modalities_{name}.pkl).
Calibration, 2000 random draws per k: k labelled videos choose an option (highest mean tau on them), scored on the rest.
Strategies compared: choose among all 14 options; choose the family only with M = {visual}; choose the family only
with M = all modalities; and the dataset oracle (best option on all videos, an upper bound).

Usage: PYTHONPATH=. python experiments/calibrate_modalities.py [--names tvsum summe mosu] [--workers 5]
"""
import argparse
import itertools
import json
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch

from adaptive_gc_grid import norm01
from generic_family_check import STREAMS, modality_terms

MODS = ['visual', 'text', 'audio']
SUBSETS = [c for r in (1, 2, 3) for c in itertools.combinations(MODS, r)]
OPTIONS = [(fam, s) for fam in ('typicality', 'rarity') for s in SUBSETS]
KS = [1, 2, 3, 5, 10, 20, 50]


def option_score(T, fam, subset):
    ms = [m for m in subset if m in T] or ['visual']
    if fam == 'typicality':
        return np.mean([T[m]['LD frame'] * T[m]['GC frame'] for m in ms], 0) + 0.2 * np.mean([T[m]['GC shot'] for m in ms], 0)
    return np.mean([T[m]['LD frame'] for m in ms], 0) + 0.2 * np.mean([T[m]['LD shot'] for m in ms], 0)


def task(args):
    name, keys = args
    files = {m: h5py.File(p, 'r') for m, p in STREAMS[name].items()}
    if name in ('tvsum', 'summe'):
        from adaptive_gc_exp import make_cfg
        from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
        cfg = make_cfg(name, 0, 'google_pool5', 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()

        def tau(v, s):
            ev.evaluate_scores(v, torch.tensor(s))
            return ev.tau_list[-1]
    else:
        from adaptive_gc_mosu_exp import evaluate

        def tau(v, s):
            return evaluate(v, s)[1]
    out = {}
    for k in keys:
        v = files['visual'][k]
        shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
        T = {}
        for m, f in files.items():
            if k not in f:
                continue
            x = f[k]['features'][...].astype(np.float64)
            if 'mask' in f[k]:
                mk = f[k]['mask'][...].astype(bool)
                if mk.sum() < 5:
                    continue
                x[~mk] = x[mk].mean(0)
            T[m] = modality_terms(x, shot)
        out[k] = np.array([tau(v, norm01(option_score(T, fam, s))) for fam, s in OPTIONS])
    return out


def label(i):
    fam, s = OPTIONS[i]
    return f'{fam} [{"+".join(x[0].upper() for x in s)}]'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu'])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    rng = np.random.RandomState(0)
    for name in args.names:
        path = f'text_exp_logs/calibrate_modalities_{name}.pkl'
        if os.path.exists(path):
            res = pickle.load(open(path, 'rb'))
        else:
            if name == 'mosu':
                sp = json.load(open(f'data/interim/splits/{name}_splits.json'))
                keys = sorted({k for s in sp for k in s['test_keys']})
            else:
                with h5py.File(STREAMS[name]['visual'], 'r') as f:
                    keys = sorted(f)
            chunks = [(name, keys[i::args.workers * 4]) for i in range(args.workers * 4)]
            res = {}
            with Pool(args.workers) as pool:
                for o in pool.map(task, chunks):
                    res.update(o)
            pickle.dump(res, open(path, 'wb'))
        X = np.stack(list(res.values()))
        X = X[~np.isnan(X).any(1)]
        n, mean = len(X), X.mean(0)
        best = int(np.argmax(mean))
        print(f'\n== {name}: {n} videos; mean tau of the 14 options (best = dataset oracle)')
        for i in np.argsort(-mean):
            print(f'   {label(i):28s} {mean[i]:+.4f}{"  <- best" if i == best else ""}')
        fam_vis = [OPTIONS.index((f, ('visual',))) for f in ('typicality', 'rarity')]
        fam_all = [OPTIONS.index((f, tuple(MODS))) for f in ('typicality', 'rarity')]
        strategies = {'family + modalities (14 options)': list(range(len(OPTIONS))),
                      'family only, visual': fam_vis, 'family only, all modalities': fam_all}
        print(f'   calibration: mean tau on the held-out videos (share of draws that pick the oracle option {label(best)})')
        for sname, opts in strategies.items():
            cells = []
            for k in KS:
                if k >= n - 2:
                    continue
                got, hit = [], []
                for _ in range(2000):
                    idx = rng.permutation(n)
                    c = opts[int(np.argmax(X[idx[:k]][:, opts].mean(0)))]
                    got.append(X[idx[k:], c].mean())
                    hit.append(c == best)
                cells.append(f'k={k}: {np.mean(got):.4f} ({np.mean(hit):.0%})')
            print(f'   {sname:34s} ' + ' | '.join(cells), flush=True)
        print(f'   dataset oracle {label(best)}: {mean[best]:.4f}')


if __name__ == '__main__':
    main()
