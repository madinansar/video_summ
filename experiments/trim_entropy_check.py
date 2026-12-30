"""TRIM's (Mishra et al., ICASSP 2026) label-free signals as untrained per-frame terms, no training.

TRIM's loss pushes the frame score p_t towards (info_losses.py of github.com/pmishra-ai/TRIM):
  H_t   entropy of softmax over the feature dimensions of frame t
  PTRIM  r_t = |H_t - H_{t-1}| / H_t                       local relative entropy change      (diversity loss 1 / mean(p r))
  PCTRIM c_t = |H_t - mean(H_1 .. H_{t-1})| / H_t          change vs the running past mean    (SumMe only in TRIM)
Here they are scored directly (each scaled to [0, 1], r_0 = c_0 = 0) on the same GoogLeNet features as CTVSUM:
  alone           r, c, H, -H, and the position control 'earlier' = 1 - t/T (c's running mean is noisy early on)
  + term          hybrid + text fixed fusion + 0.2 term (weight fixed in advance, as for the title / saliency terms)
Mean tau over seeds of the cached CTVSUM terms; per-video Wilcoxon (each distinct video once) vs the fixed fusion.

Usage: PYTHONPATH=. python experiments/trim_entropy_check.py [--names tvsum summe] [--seeds 0 1 2 3 4]
"""
import argparse
import pickle

import h5py
import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import wilcoxon

from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import FEATS, HYBRID, norm01, terms
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel, gc_weight
from video_stats import video_stats

W = 0.2


def trim_signals(x):
    p = softmax(np.asarray(x, dtype=np.float64), axis=1)
    H = -(p * np.log(p + 1e-12)).sum(1)
    r = np.r_[0, np.abs(H[1:] - H[:-1]) / H[1:]]
    past = np.cumsum(H)[:-1] / np.arange(1, len(H))
    c = np.r_[0, np.abs(H[1:] - past) / H[1:]]
    T = len(H)
    return {'PTRIM r': norm01(r), 'PCTRIM c': norm01(c), 'entropy H': norm01(H), 'neg entropy -H': norm01(-H),
            'position earlier': 1 - np.arange(T) / T}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    for name in args.names:
        (fv, dv), (ft, _) = FEATS[name]
        f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        sig = {'/' + k: trim_signals(f[k]['features'][...]) for k in f}
        gc_cfg = dict(make_cfg(name, 0, fv, 'soft', d_inp=dv).adaptive_gc)
        w_soft = {'/' + k: gc_weight(video_stats(f[k]['features'][...]), gc_cfg) for k in f}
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
                    fixed = 0.7 * norm01(terms(cv[k], *HYBRID[0], w_soft[k])) + 0.3 * norm01(terms(ct[k], *HYBRID[1], 1.0))
                    rows = {'hybrid + text | fixed 0.7 / 0.3': fixed}
                    for tn, t in sig[k].items():
                        rows[f'alone         | {tn}'] = t
                        rows[f'hybrid + text | + 0.2 {tn}'] = fixed + W * t
                    for lb, score in rows.items():
                        ev.evaluate_scores(v, torch.tensor(norm01(score)))
                        per_seed.setdefault(lb, {}).setdefault(seed, []).append(ev.tau_list[-1])
                        per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])
        ref = 'hybrid + text | fixed 0.7 / 0.3'
        ks = sorted(per_video[ref])
        print(f'\n== {name}: mean tau over seeds {args.seeds}; Wilcoxon vs fixed on {len(ks)} distinct videos')
        for lb in sorted(per_seed, key=lambda x: (not x.startswith('hybrid'), x)):
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in ks])
            d = d[~np.isnan(d)]
            test = '' if lb == ref else f'   dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g}'
            print(f'   {lb:42s} tau {np.mean(m):+.4f}{test}', flush=True)


if __name__ == '__main__':
    main()
