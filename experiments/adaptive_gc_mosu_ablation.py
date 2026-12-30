"""Ablation of CTVSUM's score terms on the MoSu subsample, visual (CLIP) features only.

Same cached models as adaptive_gc_mosu_exp.py (5 splits, seeds; no retraining), only the importance score changes:
  ld*gc*unq      local dissimilarity * global consistency * uniqueness (original CTVSUM, gc = closer to average)
  ld*gc          local dissimilarity * global consistency
  ld*unq         local dissimilarity * uniqueness
  ld*gc±*unq     gc flipped (1 - gc, farther from average) for spike videos: hard, wvar_cv > 0.8
  ld*gc~*unq     same with the soft rule (sigmoid on wvar_cv, thresh 0.8, temp 0.1), the current method
plus random scores as the floor. F1 is uninformative on MoSu (random scores reach ~54%), tau / rho are the metrics.

Usage: PYTHONPATH=. python experiments/adaptive_gc_mosu_ablation.py [--seeds 0 1 2] [--thresh 0.8]
"""
import argparse

import h5py
import numpy as np

from adaptive_gc_exp import cached_components, make_cfg
from adaptive_gc_mosu_exp import evaluate
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import gc_term, gc_weight
from video_stats import video_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--thresh', type=float, default=0.8)
    args = parser.parse_args()

    gc_cfg = {**make_cfg('mosu', 0, 'clip', 'soft', d_inp=768).adaptive_gc, 'thresh': args.thresh}
    with h5py.File('data/interim/eccv16_dataset_mosu_clip.h5', 'r') as f:
        cv = {'/' + v: video_stats(f[v]['features'][...])['wvar_cv'] for v in f}
    rules = {
        'ld*gc*unq': lambda c, v: c['laln'] * c['lunif'] * c['unq'],
        'ld*gc': lambda c, v: c['laln'] * c['lunif'],
        'ld*unq': lambda c, v: c['laln'] * c['unq'],
        'ld*gc±*unq': lambda c, v: c['laln'] * gc_term(c['lunif'], float(cv[v] <= args.thresh)) * c['unq'],
        'ld*gc~*unq': lambda c, v: c['laln'] * gc_term(c['lunif'], gc_weight({'wvar_cv': cv[v]}, gc_cfg)) * c['unq'],
    }
    results = {r: [] for r in list(rules) + ['random']}
    rng = np.random.default_rng(0)
    for seed in args.seeds:
        per_split = {r: [] for r in results}
        for split in range(5):
            comps = cached_components('mosu', split, 'clip', seed, 768)
            videos = DPLDatasetRand(make_cfg('mosu', split, 'clip', 'soft', d_inp=768).data, 'test').test_data
            for r, fn in rules.items():
                per_split[r].append(np.nanmean([evaluate(v, fn(comps[v.name], v.name)) for v in videos], axis=0))
            per_split['random'].append(np.nanmean([evaluate(v, rng.random(len(v['gtscore']))) for v in videos], axis=0))
        for r in results:
            results[r].append(np.mean(per_split[r], axis=0))

    n_spike = np.mean(np.array(list(cv.values())) > args.thresh)
    print(f'== MoSu ablation, CLIP visual, 5 splits, mean ± std over seeds {args.seeds}; '
          f'{n_spike:.0%} of videos spike (wvar_cv > {args.thresh})')
    for r in results:
        m, sd = np.mean(results[r], axis=0), np.std(results[r], axis=0)
        print(f'{r:11s} tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f} ± {sd[2]:.4f}  F1 {m[0]:.2%} ± {sd[0]:.2%}')


if __name__ == '__main__':
    main()
