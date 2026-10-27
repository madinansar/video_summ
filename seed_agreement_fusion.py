"""Late fusion of the visual and caption CTVSUM models, weighted by how much each model agrees with itself across seeds.

Step 1 (slow, cached): for every seed and split, train a visual model and a caption model (same as fuse_scores.py)
        and save each test video's per-frame scores, scaled to [0, 1], to text_exp_logs/seed_scores_{name}.pkl.
Step 2 (seconds): for every test video, average each modality over seeds and fuse:
    confidence = 1 / variance across seeds          (seeds agree -> confident)
    w_visual   = conf_visual / (conf_visual + conf_caption)
  per video: variance averaged over the video's frames -> one weight per video
  per frame: one weight per frame (lightly smoothed over time)
Baselines use the same seed-averaged scores, so all rows are comparable.

Usage: python seed_agreement_fusion.py [--names tvsum summe] [--seeds 0 1 2]
"""
import argparse
import os
import pickle

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from datasets import DPLDatasetRand
from fuse_scores import FEATURES, make_cfg, norm01, train, video_scores
from lit_models.lit_aln_uni import LitModel

EPS = 1e-4          # keeps 1/variance finite when all seeds agree exactly


def collect(name, seeds):
    """{split: {modality: {video: [T, n_seeds] scores in [0, 1]}}}, cached on disk."""
    path = f'text_exp_logs/seed_scores_{name}.pkl'
    cache = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    for seed in seeds:
        for split in range(5):
            for key, (features, d_inp) in FEATURES.items():
                if (seed, split, key) in cache:
                    continue
                cfg = make_cfg(name, split, features, d_inp)
                model = train(cfg, seed)
                cache[(seed, split, key)] = {v: norm01(s) for v, s in video_scores(model, cfg).items()}
                pickle.dump(cache, open(path, 'wb'))
            print(f'{name} seed {seed} split {split} cached', flush=True)
    return {split: {key: {v: np.stack([cache[(s, split, key)][v] for s in seeds], 1)
                          for v in cache[(seeds[0], split, key)]}
                    for key in FEATURES}
            for split in range(5)}


def fuse(sv, sc, method):
    """sv, sc: [T, n_seeds] -> fused [T] scores and the mean visual weight used."""
    mv, mc = sv.mean(1), sc.mean(1)
    if method == 'visual only':
        return mv, 1.0
    if method == 'caption only':
        return mc, 0.0
    if method.startswith('fixed'):
        w = float(method.split()[1]) / 100
        return w * mv + (1 - w) * mc, w
    if method.startswith('sharpness'):
        # a model whose (seed-averaged) scores single out a few frames gets more weight on that video
        def sharp(m):
            m = norm01(m)
            if method == 'sharpness / std':
                return m.std()
            top = m >= np.quantile(m, 0.85)            # top 15% = summary length
            return m[top].mean() - m[~top].mean()
        cv, cc = sharp(mv), sharp(mc)
        w = cv / (cv + cc + 1e-12)
        return w * mv + (1 - w) * mc, float(w)
    var_v, var_c = sv.var(1), sc.var(1)
    if method == 'agreement / video':
        var_v, var_c = var_v.mean(), var_c.mean()
    else:                                              # per frame, smoothed over ~2 s so single frames do not flip
        var_v, var_c = uniform_filter1d(var_v, 5), uniform_filter1d(var_c, 5)
    cv, cc = 1 / (var_v + EPS), 1 / (var_c + EPS)
    w = cv / (cv + cc)
    return w * mv + (1 - w) * mc, float(np.mean(w))


METHODS = ['visual only', 'caption only', 'fixed 50', 'fixed 70', 'agreement / video', 'agreement / frame',
           'sharpness / std', 'sharpness / top15']


def evaluate(name, scores):
    cfg = make_cfg(name, 0, *FEATURES['visual'])
    evaluator = LitModel(cfg, cfg.hparams)              # evaluate_scores only needs the dataset settings
    rows = {}
    for method in METHODS:
        per_split, weights = [], []
        for split in range(5):
            cfg = make_cfg(name, split, *FEATURES['visual'])
            evaluator.on_test_start()
            for v in DPLDatasetRand(cfg.data, 'test').test_data:
                s, w = fuse(scores[split]['visual'][v.name], scores[split]['caption'][v.name], method)
                weights.append(w)
                evaluator.evaluate_scores(v, torch.tensor(s))
            per_split.append((np.mean(evaluator.fms), np.mean(evaluator.tau_list), np.mean(evaluator.r_list)))
        rows[method] = (*np.mean(per_split, 0), np.mean(weights), np.std(weights))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()
    for name in args.names:
        rows = evaluate(name, collect(name, args.seeds))
        print(f'\n== {name}: seed-averaged scores, seeds {args.seeds} (mean over 5 splits)')
        for m, (f1, tau, rho, w, wsd) in rows.items():
            print(f'{m:18s} F1 {f1:.2%}  tau {tau:.4f}  rho {rho:.4f}   visual weight {w:.2f} ± {wsd:.2f}')


if __name__ == '__main__':
    main()
