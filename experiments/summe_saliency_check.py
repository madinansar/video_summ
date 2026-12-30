"""Exploratory: does LLM saliency help SumMe on a base that suits SumMe (distinctiveness), not the hybrid + text base?
Bases: untrained frame LD (best simple SumMe recipe, 0.096); untrained LD + 0.2 visual shot LD (shot_level_followup.py).
Rows: + 0.2 saliency (no title / with title); per-video Spearman between saliency and visual shot LD / text shot GC.
No training; cached 5-seed terms; tau per distinct video (mean over seeds and overlapping splits); Wilcoxon vs base.

Usage: PYTHONPATH=. python experiments/summe_saliency_check.py
"""
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import FEATS, norm01, terms
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
from shot_level_check import shot_terms
from text_saliency_fusion import step_saliency

name, W = 'summe', 0.2
(fv, _), (ft, _) = FEATS[name]
sal = {c: step_saliency(name, 'data/interim/saliency', c)[0] for c in ('notitle', 'title')}
hv, ht = (h5py.File(f'data/interim/eccv16_dataset_{name}_{x}.h5', 'r') for x in (fv, ft))
vld, tgc = {}, {}
for k in hv:
    shot = np.searchsorted(hv[k]['change_points'][:, 1], hv[k]['picks'][...])
    vld['/' + k] = shot_terms(hv[k]['features'][...], shot, ks=(2,))['LD k2']
    tgc['/' + k] = shot_terms(ht[k]['features'][...], shot, ks=(2,))['GC']
for nm, other in (('visual shot LD (distinctive)', vld), ('text shot GC (typical)', tgc)):
    r = [spearmanr(sal['notitle'][k], other[k])[0] for k in sal['notitle']]
    print(f'per-video Spearman(saliency no title, {nm}): mean {np.nanmean(r):+.2f}')
cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
per_video = {}
for seed in range(5):
    for s in range(5):
        cv = cache[(fv, seed, s)]
        cfg = make_cfg(name, s, fv, 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()
        for v in DPLDatasetRand(cfg.data, 'test').test_data:
            k = v.name
            ld = norm01(terms(cv[k], 'raw', 'none', 0, 1.0))
            bases = {'untrained LD': ld, 'untrained LD + shot LD': ld + W * vld[k]}
            rows = {}
            for bn, b in bases.items():
                rows[f'{bn} | base'] = b
                rows[f'{bn} | + saliency (no title)'] = b + W * sal['notitle'][k]
                rows[f'{bn} | + saliency (with title)'] = b + W * sal['title'][k]
            for lb, sc in rows.items():
                ev.evaluate_scores(v, torch.tensor(norm01(sc)))
                per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])
ks = sorted(per_video['untrained LD | base'])
T = {lb: np.array([np.nanmean(d[k]) for k in ks]) for lb, d in per_video.items()}
print(f'SumMe, {len(ks)} distinct videos')
for lb, t in T.items():
    ref = lb.split('|')[0] + '| base'
    x = '' if lb == ref else f'   vs base {t.mean() - T[ref].mean():+.4f}, better on {np.mean(t > T[ref]):.2f}, p {wilcoxon(t - T[ref]).pvalue:.3g}'
    print(f'   {lb:48s} tau {t.mean():+.4f}{x}')
