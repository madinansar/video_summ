"""Weighted visual-text fusion driven by aligned CLIP features (CLIP_aligned_features_colab.ipynb), no training.

The scores stay those of the 5-seed grid (cached CTVSUM terms on GoogLeNet / MPNet-caption features, adaptive_gc_exp.py);
the aligned CLIP features (frames: image tower, captions + title: text tower of the same ViT-L/14) only decide how much
to trust the text and add training-free cross-modal terms:
  a_t   frame-caption agreement cos(v_t, c_t)
  coh   video coherence: mean a_t minus mean cos to the other captions of the video (how well the text describes it)
  rel_t title relevance cos(v_t, title)
  rar_t cross-modal rarity from untrained cross attention A = softmax_j(100 * cos(v_t, c_j)) (CLIP logit scale): a
        caption's load = sum_t A_tj (how many frames it explains); rar_t = sum_j A_tj / load_j (frame matches a
        caption few other frames match)
Fusion of visual score V and text score T (both norm01), every weight fixed before testing, not tuned:
  fixed        0.7 V + 0.3 T                                         (the earlier fusion)
  video coh    w = 0.3 * coh / median coh over the dataset's videos, clipped [0, 0.6]; (1 - w) V + w T
  frame agr    w_t = 0.3 * a_t / mean_t a_t, clipped [0, 0.6]; per frame
  + title      fixed + 0.2 norm01(rel)
  + rarity     fixed + 0.2 norm01(rar)
for two base recipes: trained CTVSUM + text, and the pre-specified hybrid + text. Mean tau over seeds; per-video
Wilcoxon against the fixed fusion of the same recipe. The alignment check of the notebook is repeated first.

Usage: PYTHONPATH=. python experiments/adaptive_gc_aligned_fusion.py [--names tvsum summe] [--seeds 0 1 2 3 4] [--cap qwen_short]
"""
import argparse
import os
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import CTVSUM_TEXT, FEATS, HYBRID, norm01, terms
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel, gc_weight
from video_stats import video_stats

BASES = {'CTVSUM + text': CTVSUM_TEXT, 'hybrid + text': HYBRID}


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def aligned_signals(name, cap):
    fv = h5py.File(f'data/interim/eccv16_dataset_{name}_clip-img.h5', 'r')
    fc = h5py.File(f'data/interim/eccv16_dataset_{name}_clip-cap-{cap}.h5', 'r')
    tp = f'data/interim/clip_titles_{name}.npz'
    title = None
    if os.path.exists(tp):
        T = np.load(tp)
        title = dict(zip(T['keys'], unit(T['emb'])))
    else:
        print(f'({tp} missing: no title relevance)')
    out = {}
    for k in fv:
        v, c = unit(fv[k]['features'][...]), unit(fc[k]['features'][...])
        S = v @ c.T
        a = np.diag(S)
        n = len(a)
        A = np.exp(100 * (S - S.max(1, keepdims=True)))
        A /= A.sum(1, keepdims=True)
        out['/' + k] = {'a': a, 'coh': a.mean() - (S.sum() - a.sum()) / (n * n - n),
                        'rank': np.mean((S > a[:, None]).sum(1) / n),
                        'rel': None if title is None else v @ title[k], 'rar': (A / A.sum(0, keepdims=True)).sum(1)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--cap', default='qwen_short')
    args = parser.parse_args()

    for name in args.names:
        (fv, dv), (ft, _) = FEATS[name]
        sig = aligned_signals(name, args.cap)
        coh = np.array([s['coh'] for s in sig.values()])
        print(f'\n===== {name} (captions {args.cap}): alignment check, cos matched '
              f'{np.mean([s["a"].mean() for s in sig.values()]):.3f}, coherence {coh.mean():.3f} '
              f'(range {coh.min():.3f}..{coh.max():.3f}), own-caption rank '
              f'{np.mean([s["rank"] for s in sig.values()]):.3f} (0.5 = chance)', flush=True)
        med = np.median(coh)
        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        gc_cfg = dict(make_cfg(name, 0, fv, 'soft', d_inp=dv).adaptive_gc)
        w_soft = {'/' + k: gc_weight(video_stats(f[k]['features'][...]), gc_cfg) for k in f}

        def fusions(V, T, s):
            w_v = np.clip(0.3 * s['coh'] / med, 0, 0.6)
            w_t = np.clip(0.3 * s['a'] / s['a'].mean(), 0, 0.6)
            fixed = 0.7 * V + 0.3 * T
            out = {'fixed 0.7 / 0.3': fixed, 'video coherence weight': (1 - w_v) * V + w_v * T,
                   'frame agreement weight': (1 - w_t) * V + w_t * T,
                   'fixed + 0.2 cross-modal rarity': fixed + 0.2 * norm01(s['rar'])}
            if s['rel'] is not None:
                out['fixed + 0.2 title relevance'] = fixed + 0.2 * norm01(s['rel'])
            return out

        per_seed, per_video = {}, {}
        for seed in args.seeds:
            for s in range(5):
                cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
                cfg = make_cfg(name, s, fv, 'soft')
                ev = AdaptiveGCLitModel(cfg, cfg.hparams)
                ev.on_test_start()
                for v in DPLDatasetRand(cfg.data, 'test').test_data:
                    k = v.name
                    for bname, (vr, tr) in BASES.items():
                        V = norm01(terms(cv[k], *vr, w_soft[k]))
                        T = norm01(terms(ct[k], *tr, 1.0))
                        for fname, score in fusions(V, T, sig[k]).items():
                            ev.evaluate_scores(v, torch.tensor(score))
                            lb = f'{bname:14s} | {fname}'
                            per_seed.setdefault(lb, {}).setdefault(seed, []).append(ev.tau_list[-1])
                            per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])
        print(f'mean tau over seeds {args.seeds} (± std over seeds); Wilcoxon per video vs the fixed fusion')
        for lb in per_seed:
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            ref = lb.split('|')[0] + '| fixed 0.7 / 0.3'
            ks = sorted(per_video[lb])
            d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in ks])
            d = d[~np.isnan(d)]
            test = '' if lb == ref else (f'   dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, '
                                         f'p {wilcoxon(d).pvalue if np.any(d) else 1.0:.3g}')
            print(f'   {lb:50s} tau {np.mean(m):.4f} ± {np.std(m):.4f}{test}', flush=True)


if __name__ == '__main__':
    main()
