"""Barbakos-style text saliency as a fixed late-fusion term (no RL, no training).

An instruction LLM rated every shot from its Qwen caption, in the context of the whole video, 1-10
(LLM_saliency_kaggle.ipynb or LLM_saliency_colab.ipynb -> data/interim/saliency/{name}_llm_saliency_{notitle,title}.json;
Kaggle input: make_saliency_inputs.py). Each step gets the score
of its shot (KTS change_points; unparsed shots get the video median), scaled to [0, 1] per video.
Scores (all on the cached 5-seed CTVSUM terms of adaptive_gc_exp.py; weights fixed before testing, as for the title):
  fixed                 0.7 V + 0.3 T (the earlier fusion)
  + saliency            fixed + 0.2 sal        notitle: the LLM saw only captions; title: it also saw the title
  + title               fixed + 0.2 rel        rel = CLIP image-title cosine (adaptive_gc_aligned_fusion.py)
  + title + saliency    fixed + 0.2 rel + 0.2 sal(notitle): does saliency add anything beyond the title?
  alone                 sal / rel without the base
for two bases: trained CTVSUM + text, and the hybrid + text. Mean tau over seeds; per-video Wilcoxon vs the fixed
fusion of the same base, and '+ title + saliency' also vs '+ title'.

Usage: python text_saliency_fusion.py [--names tvsum summe] [--seeds 0 1 2 3 4] [--sal_dir data/interim/saliency]
"""
import argparse
import json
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
W = 0.2


def step_saliency(name, sal_dir, cond):
    """'/video_k' -> per-step saliency in [0, 1] (shot score of each sampled frame); also the share of unparsed shots."""
    res = json.load(open(f'{sal_dir}/{name}_llm_saliency_{cond}.json'))
    out, miss, tot = {}, 0, 0
    with h5py.File(f'data/interim/eccv16_dataset_{name}_google_pool5.h5', 'r') as f:
        for k in f:
            shot = np.searchsorted(f[k]['change_points'][:, 1], f[k]['picks'][...])
            r = res[k]
            sc = np.array([np.nan if x is None else x for x in r['scores']], dtype=np.float64)
            miss, tot = miss + np.isnan(sc).sum(), tot + len(sc)
            sc[np.isnan(sc)] = np.nanmedian(sc) if (~np.isnan(sc)).any() else 5.0
            lookup = dict(zip(r['shot_ids'], sc))
            out['/' + k] = norm01(np.array([lookup[s] for s in shot]))
    return out, miss / tot


def title_relevance(name):
    T = np.load(f'data/interim/clip_titles_{name}.npz')
    unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
    title = dict(zip(T['keys'], unit(T['emb'])))
    with h5py.File(f'data/interim/eccv16_dataset_{name}_clip-img.h5', 'r') as f:
        return {'/' + k: norm01(unit(f[k]['features'][...]) @ title[k]) for k in f}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--sal_dir', default='data/interim/saliency')
    args = parser.parse_args()

    for name in args.names:
        (fv, dv), (ft, _) = FEATS[name]
        sal = {}
        for cond in ('notitle', 'title'):
            sal[cond], miss = step_saliency(name, args.sal_dir, cond)
            print(f'{name} saliency {cond}: {miss:.1%} of shots unparsed (median-filled)')
        rel = title_relevance(name)
        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        gc_cfg = dict(make_cfg(name, 0, fv, 'soft', d_inp=dv).adaptive_gc)
        w_soft = {'/' + k: gc_weight(video_stats(f[k]['features'][...]), gc_cfg) for k in f}

        per_seed, per_video = {}, {}

        def add(lb, seed, k, tau):
            per_seed.setdefault(lb, {}).setdefault(seed, []).append(tau)
            per_video.setdefault(lb, {}).setdefault(k, []).append(tau)

        for seed in args.seeds:
            for s in range(5):
                cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
                cfg = make_cfg(name, s, fv, 'soft')
                ev = AdaptiveGCLitModel(cfg, cfg.hparams)
                ev.on_test_start()
                for v in DPLDatasetRand(cfg.data, 'test').test_data:
                    k = v.name
                    rows = {'alone | saliency (notitle)': sal['notitle'][k], 'alone | saliency (title)': sal['title'][k],
                            'alone | title relevance': rel[k]}
                    for bname, (vr, tr) in BASES.items():
                        fixed = 0.7 * norm01(terms(cv[k], *vr, w_soft[k])) + 0.3 * norm01(terms(ct[k], *tr, 1.0))
                        rows.update({f'{bname} | fixed 0.7 / 0.3': fixed,
                                     f'{bname} | + saliency (notitle)': fixed + W * sal['notitle'][k],
                                     f'{bname} | + saliency (title)': fixed + W * sal['title'][k],
                                     f'{bname} | + title': fixed + W * rel[k],
                                     f'{bname} | + title + saliency (notitle)': fixed + W * rel[k] + W * sal['notitle'][k]})
                    for lb, score in rows.items():
                        ev.evaluate_scores(v, torch.tensor(norm01(score)))
                        add(lb, seed, k, ev.tau_list[-1])

        def compare(lb, ref):
            ks = sorted(per_video[lb])
            d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in ks])
            d = d[~np.isnan(d)]
            return f'dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue if np.any(d) else 1.0:.3g}'

        print(f'\n== {name}: mean tau over seeds {args.seeds} (± std over seeds); Wilcoxon per video')
        for lb in per_seed:
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            base = lb.split('|')[0]
            ref = 'hybrid + text | fixed 0.7 / 0.3' if base.startswith('alone') else base + '| fixed 0.7 / 0.3'
            test = '' if lb == ref else f'   vs fixed: {compare(lb, ref)}'
            if lb.endswith('+ title + saliency (notitle)'):
                test += f'   vs + title: {compare(lb, base + "| + title")}'
            print(f'   {lb:45s} tau {np.mean(m):.4f} ± {np.std(m):.4f}{test}', flush=True)


if __name__ == '__main__':
    main()
