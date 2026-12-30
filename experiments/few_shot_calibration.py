"""Dataset-level routing by few-shot calibration: how many labelled videos of a new dataset are needed to choose
between a TYPICALITY and a RARITY scoring family? No training, no titles, visual features only.

Two fixed recipes, identical on every dataset (untrained CTVSUM terms on the raw visual features + untrained shot terms):
  typicality  norm01(LD) * norm01(GC) + 0.2 * shot GC     (frame LD x GC, plus shot-vs-shot typicality)
  rarity      norm01(LD)              + 0.2 * shot LD     (frame LD, plus shot-vs-shot distinctiveness)
LD / GC: CTVSUM's untrained L*_align / L*_uniform (k = 10% nearest frames incl. itself; log-mean-exp uniformity);
shot terms: shot_level_check.shot_terms (KTS shots, mean of unit frame features, each shot counted once).
Features: TVSum / SumMe GoogLeNet, MoSu / VideoXum CLIP. Videos: every video that has labels (untrained: no splits needed).
Evaluation: TVSum / SumMe LitModel.evaluate_scores (as everywhere); MoSu / VideoXum adaptive_gc_mosu_exp.evaluate.
Calibration: for k = 1, 2, 3, 5, 10, 20 labelled videos drawn at random (2000 draws), choose the family with the higher
mean tau on them (tie -> typicality) and score it on all other videos. Reported: P(right family) where right = higher
mean tau on the whole dataset, mean tau of the choice vs the right family vs always-typicality.

Usage: PYTHONPATH=. python experiments/few_shot_calibration.py [--workers 5]
"""
import argparse
import json
from multiprocessing import Pool

import h5py
import numpy as np
import torch

from adaptive_gc_grid import norm01
from shot_level_check import shot_terms, unit

DATA = {'tvsum': 'data/interim/eccv16_dataset_tvsum_google_pool5.h5',
        'summe': 'data/interim/eccv16_dataset_summe_google_pool5.h5',
        'mosu': 'data/interim/eccv16_dataset_mosu_clip.h5',
        'videoxum': 'data/interim/eccv16_dataset_videoxum_clip.h5'}
KS = [1, 2, 3, 5, 10, 20]


def untrained_ld_gc(feats, ratio_k1=0.1):
    """CTVSUM's untrained local dissimilarity and global consistency on raw features (lit_aln_uni.get_values)."""
    x = unit(feats)
    S = x @ x.T
    D = 2 - 2 * S
    k1 = max(1, int(len(x) * ratio_k1))
    nn = np.argsort(-S, axis=1)[:, :k1]                       # most similar frames, the frame itself included
    ld = np.take_along_axis(D, nn, axis=1).mean(1)
    gc = np.log(np.exp(-2 * D).mean(1))
    return norm01(ld), norm01(gc)


def recipes(v):
    feats = v['features'][...]
    shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
    ld, gc = untrained_ld_gc(feats)
    st = shot_terms(feats, shot, ks=(2,))
    return {'typicality': norm01(ld * gc + 0.2 * st['GC']), 'rarity': norm01(ld + 0.2 * st['LD k2'])}


def task(args):
    name, keys = args
    out = {}
    with h5py.File(DATA[name], 'r') as f:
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
        for k in keys:
            v = f[k]
            out[k] = {fam: tau(v, s) for fam, s in recipes(v).items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    rng = np.random.RandomState(0)
    for name in DATA:
        if name in ('mosu', 'videoxum'):
            splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
            keys = sorted({k for s in splits for k in s['test_keys']})
        else:
            with h5py.File(DATA[name], 'r') as f:
                keys = sorted(f)
        chunks = [(name, keys[i::args.workers * 4]) for i in range(args.workers * 4)]
        res = {}
        with Pool(args.workers) as pool:
            for out in pool.map(task, chunks):
                res.update(out)
        T = np.array([[res[k]['typicality'], res[k]['rarity']] for k in keys])
        T = T[~np.isnan(T).any(1)]
        n = len(T)
        right = 0 if T[:, 0].mean() >= T[:, 1].mean() else 1
        fam = ['typicality', 'rarity']
        print(f'\n== {name}: {n} videos; mean tau typicality {T[:, 0].mean():.4f}, rarity {T[:, 1].mean():.4f} '
              f'-> right family: {fam[right]} (typicality better on {np.mean(T[:, 0] > T[:, 1]):.2f} of videos)')
        for k in KS:
            if k >= n:
                continue
            hit, got, best, typ = [], [], [], []
            for _ in range(2000):
                idx = rng.permutation(n)
                cal, rest = idx[:k], idx[k:]
                choice = 0 if T[cal, 0].mean() >= T[cal, 1].mean() else 1
                hit.append(choice == right)
                got.append(T[rest, choice].mean())
                best.append(T[rest, right].mean())
                typ.append(T[rest, 0].mean())
            print(f'   k = {k:2d} labelled videos: right family chosen {np.mean(hit):.0%}; tau {np.mean(got):.4f} '
                  f'(right family {np.mean(best):.4f}, always typicality {np.mean(typ):.4f})', flush=True)


if __name__ == '__main__':
    main()
