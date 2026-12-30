"""Exploratory: is the LLM saliency (text_saliency_fusion.py) the same signal as text shot GC (shot_level_followup.py)?
TVSum, hybrid + text base, no title anywhere; cached 5-seed terms; Wilcoxon on distinct videos.
Rows: + 0.2 saliency, + 0.2 text shot GC (Qwen MPNet), + both; per-video Spearman between the two shot-level terms.

Usage: PYTHONPATH=. python experiments/saliency_vs_shotgc.py
"""
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import FEATS, HYBRID, norm01, terms
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
from shot_level_check import shot_terms
from text_saliency_fusion import step_saliency

name, W = 'tvsum', 0.2
(fv, _), (ft, _) = FEATS[name]
sal, _ = step_saliency(name, 'data/interim/saliency', 'notitle')
hv, ht = (h5py.File(f'data/interim/eccv16_dataset_{name}_{x}.h5', 'r') for x in (fv, ft))
sgc = {}
for k in hv:
    shot = np.searchsorted(hv[k]['change_points'][:, 1], hv[k]['picks'][...])
    sgc['/' + k] = shot_terms(ht[k]['features'][...], shot, ks=(2,))['GC']
r = [spearmanr(sal[k], sgc[k])[0] for k in sal]
print(f'per-video Spearman(saliency, text shot GC): median {np.nanmedian(r):.2f}, mean {np.nanmean(r):.2f}')
cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
per_video = {}
for seed in range(5):
    for s in range(5):
        cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
        cfg = make_cfg(name, s, fv, 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()
        for v in DPLDatasetRand(cfg.data, 'test').test_data:
            k = v.name
            fixed = 0.7 * norm01(terms(cv[k], *HYBRID[0], 1.0)) + 0.3 * norm01(terms(ct[k], *HYBRID[1], 1.0))
            rows = {'base': fixed, '+ saliency': fixed + W * sal[k], '+ text shot GC': fixed + W * sgc[k],
                    '+ saliency + text shot GC': fixed + W * sal[k] + W * sgc[k]}
            for lb, sc in rows.items():
                ev.evaluate_scores(v, torch.tensor(norm01(sc)))
                per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])
ks = sorted(per_video['base'])
T = {lb: np.array([np.nanmean(d[k]) for k in ks]) for lb, d in per_video.items()}
print(f'TVSum, {len(ks)} distinct videos (tau per video averaged over seeds and overlapping splits)')
for lb, t in T.items():
    extra = ''
    if lb != 'base':
        extra = f'   vs base {t.mean() - T["base"].mean():+.4f} (p {wilcoxon(t - T["base"]).pvalue:.3g})'
    if lb == '+ saliency + text shot GC':
        for one in ('+ saliency', '+ text shot GC'):
            extra += f' | vs {one} {t.mean() - T[one].mean():+.4f} (p {wilcoxon(t - T[one]).pvalue:.3g})'
    print(f'   {lb:28s} tau {t.mean():.4f}{extra}')
