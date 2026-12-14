"""Shot-level CTVSUM terms, untrained (step 1 of a two-level CTVSUM): compare shots with shots instead of frames
with frames, and add the result to the frame-level score. No training.

Shots: KTS change_points of the h5 (unsupervised, label-free; the same shots the knapsack evaluation uses). A step
belongs to the first shot whose end frame >= its picked frame.
Shot feature: mean of the shot's L2-normalised raw frame features, re-normalised -> every shot counts once, however
long it is (frame-level GC is dominated by long shots; frame-level LD's neighbours are mostly frames of the same shot).
Shot terms (CTVSUM's formulas on the shot means, then each frame gets its shot's value, scaled to [0, 1] per video):
  shot LD   mean of (2 - 2 cos) to the K most similar OTHER shots (K = 2, pre-specified; K = 1, 3 as sensitivity)
  shot GC   log mean_j exp(-2 (2 - 2 cos(s_i, s_j))) over all shots (CTVSUM's uniformity; high = typical shot)
  shot LD*GC
Rows (weights fixed before testing, as for the title / saliency / TRIM terms):
  hybrid + text fixed 0.7 V + 0.3 T, and + 0.2 x each shot term (visual: GoogLeNet; text: Qwen-caption MPNet)
  control 'pooled frame score': fixed + 0.2 * (the fixed score averaged within each shot) = smoothing only
  alone: the shot terms; control 'shot length' (steps per shot) alone
Cached 5-seed CTVSUM terms; per-video Wilcoxon on distinct videos vs the fixed fusion.

Usage: python shot_level_check.py [--names tvsum summe] [--seeds 0 1 2 3 4]
"""
import argparse
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import FEATS, HYBRID, norm01, terms
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel

W = 0.2


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def shot_terms(feats, shot, ks=(1, 2, 3)):
    """feats (T, C), shot (T,) shot index per step -> per-step shot terms and shot length."""
    ids, inv = np.unique(shot, return_inverse=True)
    x = unit(feats)
    S = unit(np.stack([x[inv == i].mean(0) for i in range(len(ids))]))   # one vector per shot
    D = 2 - 2 * (S @ S.T)                                                 # CTVSUM's distance on unit vectors
    n = len(ids)
    out = {}
    if n > 1:
        Dn = D + np.diag(np.full(n, np.inf))                              # exclude the shot itself
        srt = np.sort(Dn, axis=1)
        for k in ks:
            out[f'LD k{k}'] = srt[:, :min(k, n - 1)].mean(1)
        gc = np.log(np.exp(-2 * D).mean(1))
    else:
        for k in ks:
            out[f'LD k{k}'] = np.zeros(1)
        gc = np.zeros(1)
    out['GC'] = gc
    out['LD*GC'] = norm01(out['LD k2']) * norm01(gc)
    out = {k: norm01(v)[inv] for k, v in out.items()}
    out['length'] = norm01(np.bincount(inv).astype(float)[inv])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    for name in args.names:
        (fv, _), (ft, _) = FEATS[name]
        hv = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        ht = h5py.File(f'data/interim/eccv16_dataset_{name}_{ft}.h5', 'r')
        shots, sv, st = {}, {}, {}
        for k in hv:
            shot = np.searchsorted(hv[k]['change_points'][:, 1], hv[k]['picks'][...])
            shots['/' + k] = shot
            sv['/' + k] = shot_terms(hv[k]['features'][...], shot)
            st['/' + k] = shot_terms(ht[k]['features'][...], shot)
        n_shots = [len(np.unique(s)) for s in shots.values()]
        print(f'\n{name}: shots per video {min(n_shots)}-{max(n_shots)} (median {int(np.median(n_shots))})', flush=True)

        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        per_seed, per_video = {}, {}
        for seed in args.seeds:
            for s in range(5):
                cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
                cfg = make_cfg(name, s, fv, 'soft')
                ev = AdaptiveGCLitModel(cfg, cfg.hparams)
                ev.on_test_start()
                for v in DPLDatasetRand(cfg.data, 'test').test_data:
                    k = v.name
                    fixed = 0.7 * norm01(terms(cv[k], *HYBRID[0], 1.0)) + 0.3 * norm01(terms(ct[k], *HYBRID[1], 1.0))
                    shot = shots[k]
                    _, inv = np.unique(shot, return_inverse=True)
                    pooled = norm01(np.bincount(inv, weights=fixed)[inv] / np.bincount(inv)[inv])
                    rows = {'hybrid + text | fixed 0.7 / 0.3': fixed,
                            'hybrid + text | + 0.2 pooled frame score (control)': fixed + W * pooled,
                            'alone         | shot length (control)': sv[k]['length']}
                    for mod, terms_ in (('visual', sv[k]), ('text', st[k])):
                        for tn in ('LD k2', 'GC', 'LD*GC', 'LD k1', 'LD k3'):
                            rows[f'hybrid + text | + 0.2 {mod} shot {tn}'] = fixed + W * terms_[tn]
                            if tn in ('LD k2', 'GC', 'LD*GC'):
                                rows[f'alone         | {mod} shot {tn}'] = terms_[tn]
                    for lb, score in rows.items():
                        ev.evaluate_scores(v, torch.tensor(norm01(score)))
                        per_seed.setdefault(lb, {}).setdefault(seed, []).append(ev.tau_list[-1])
                        per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])

        ref = 'hybrid + text | fixed 0.7 / 0.3'
        ks = sorted(per_video[ref])
        print(f'== {name}: mean tau over seeds {args.seeds}; Wilcoxon vs fixed on {len(ks)} distinct videos')
        for lb in per_seed:
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in ks])
            d = d[~np.isnan(d)]
            test = '' if lb == ref else f'   dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g}'
            print(f'   {lb:52s} tau {np.mean(m):+.4f}{test}', flush=True)


if __name__ == '__main__':
    main()
