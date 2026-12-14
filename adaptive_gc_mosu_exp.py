"""Adaptive global consistency on a MoSu subsample (TripleSumm), a large dataset with ground truth.

Data: data/interim/mosu_raw_1000.h5, written by CA-SUM/tools/make_mosu_subset.py (1000 random MoSu videos, CLIP visual
`features` + RoBERTa `features_text`, 1 step per second, 5 random 80/20 splits in data/interim/splits/mosu_splits.json).
It is split here into eccv16_dataset_mosu_clip.h5 and eccv16_dataset_mosu_roberta.h5 so CTVSUM reads either modality.
Ground truth is a single 'most replayed' curve per video: gtscore (continuous) and gtsummary (binary, one 'user').

CTVSUM is trained as before (original losses, 5 splits, seeds) on the CLIP features. Evaluation (CTVSUM's evaluation
only knows tvsum / summe): scores smoothed as in CTVSUM, F1 of the 15% knapsack summary against gtsummary, Kendall tau
and Spearman rho against gtscore.
Rules: ctvsum (laln * unq), off (CTVSUM with gc), spike (every video), soft@thresh (current rule: soft sigmoid on the
visual wvar_cv, temp 0.1; the threshold is swept since CLIP features have their own wvar_cv scale).
Hypothesis test, per video (each video averaged over the splits it is tested in): d = metric(spike) - metric(off)
against wvar_cv (Spearman), and how well wvar_cv predicts which of the two is better (AUC), plus the per-video oracle
(best of off / spike) as the head room of any video-level detector.

Usage: python adaptive_gc_mosu_exp.py [--seeds 0 1 2] [--threshs 0.4 0.6 0.8 1.0]
"""
import argparse
import os
from collections import defaultdict

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, rankdata, spearmanr

import vsum_tools
from adaptive_gc_exp import cached_components, make_cfg
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import gc_term, gc_weight
from video_stats import video_stats

RAW = 'data/interim/mosu_raw_1000.h5'
MODALITIES = {'clip': 'features', 'roberta': 'features_text'}
GT_KEYS = ['change_points', 'gtscore', 'gtsummary', 'n_frame_per_seg', 'n_frames', 'n_steps', 'picks', 'user_summary',
           'video_name']


def ensure_modality_files():
    for feat, src_key in MODALITIES.items():
        path = f'data/interim/eccv16_dataset_mosu_{feat}.h5'
        if os.path.exists(path):
            continue
        with h5py.File(RAW, 'r') as src, h5py.File(path, 'w') as out:
            for vid in src:
                g = out.create_group(vid)
                g['features'] = src[vid][src_key][...]
                for k in GT_KEYS:
                    g[k] = src[vid][k][()]


def auc(scores, y):
    """ROC AUC via ranks (Mann-Whitney U)."""
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan
    r = rankdata(scores)
    return (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())


def evaluate(video, scores):
    """F1 against gtsummary, tau / rho against gtscore."""
    scores = gaussian_filter1d(np.asarray(scores, dtype=np.float64), 1)
    machine = vsum_tools.generate_summary(scores, video['change_points'][...], video['n_frames'][()],
                                          video['n_frame_per_seg'][...].tolist(), video['picks'][...])
    fm = vsum_tools.evaluate_summary(machine, video['user_summary'][...], 'avg')[0]
    gt = video['gtscore'][...]
    return fm, kendalltau(gt, scores)[0], spearmanr(gt, scores)[0]


def score(c, rule, w):
    if rule == 'ctvsum':
        return c['laln'] * c['unq']
    return c['laln'] * gc_term(c['lunif'], w) * c['unq']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--threshs', nargs='+', type=float, default=[0.4, 0.6, 0.8, 1.0])
    args = parser.parse_args()
    ensure_modality_files()

    cfg = make_cfg('mosu', 0, 'clip', 'soft', d_inp=768)
    with h5py.File('data/interim/eccv16_dataset_mosu_clip.h5', 'r') as f:
        cv = {'/' + v: video_stats(f[v]['features'][...])['wvar_cv'] for v in f}
    x = np.array(list(cv.values()))
    print(f'{len(cv)} MoSu videos; wvar_cv quantiles 10/50/90%: {np.quantile(x, [.1, .5, .9]).round(2)}')

    rules = ['ctvsum', 'off', 'spike'] + [f'soft@{t:g}' for t in args.threshs]
    results = {r: [] for r in rules}
    per_video = defaultdict(lambda: defaultdict(list))         # video -> rule -> [(F1, tau, rho), ...]
    for seed in args.seeds:
        per_split = {r: [] for r in rules}
        for split in range(5):
            comps = cached_components('mosu', split, 'clip', seed, 768)
            videos = DPLDatasetRand(make_cfg('mosu', split, 'clip', 'soft', d_inp=768).data, 'test').test_data
            for r in rules:
                m = []
                for v in videos:
                    w = {'off': 1.0, 'spike': 0.0, 'ctvsum': None}.get(r)
                    if r.startswith('soft'):
                        w = gc_weight({'wvar_cv': cv[v.name]}, {**cfg.adaptive_gc, 'thresh': float(r[5:])})
                    m.append(evaluate(v, score(comps[v.name], r, w)))
                    per_video[v.name][r].append(m[-1])
                per_split[r].append(np.nanmean(m, axis=0))
        for r in rules:
            results[r].append(np.mean(per_split[r], axis=0))
        print(f'seed {seed} done', flush=True)

    print(f'\n== MoSu subsample, CLIP visual, 5 splits; mean ± std over seeds {args.seeds}')
    for r in rules:
        m, sd = np.mean(results[r], axis=0), np.std(results[r], axis=0)
        print(f'{r:9s} F1 {m[0]:.2%} ± {sd[0]:.2%}  tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f} ± {sd[2]:.4f}')

    vids = sorted(per_video)
    off = np.array([np.nanmean(per_video[v]['off'], axis=0) for v in vids])
    spk = np.array([np.nanmean(per_video[v]['spike'], axis=0) for v in vids])
    s = np.array([cv[v] for v in vids])
    print(f'\n== per video ({len(vids)} test videos, each averaged over its splits and seeds): spike vs off')
    for i, name in enumerate(['F1', 'tau', 'rho']):
        d = spk[:, i] - off[:, i]
        ok = ~np.isnan(d)
        rho, p = spearmanr(s[ok], d[ok])
        print(f'{name:4s} spike better for {np.mean(d[ok] > 0):.0%} of videos; Spearman(wvar_cv, d) {rho:+.3f} '
              f'(p {p:.3g}); AUC(wvar_cv -> spike better) {auc(s[ok], (d[ok] > 0).astype(int)):.3f}; '
              f'oracle {np.nanmean(np.maximum(spk[:, i], off[:, i])):.4f} vs off {np.nanmean(off[:, i]):.4f} '
              f'/ spike {np.nanmean(spk[:, i]):.4f}')


if __name__ == '__main__':
    main()
