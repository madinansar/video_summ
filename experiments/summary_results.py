"""One consistent table of the label-free results so far on TVSum / SumMe (no titles anywhere, no training).

All rows from the cached 5-seed CTVSUM terms (adaptive_gc_exp.py) plus untrained shot terms and the no-title LLM saliency.
Combination: every term is scaled to [0, 1] per video; frame-level recipes are fused 0.7 visual + 0.3 text; each extra
shot-level term (constant within a KTS shot) is added with weight 0.2; the sum is rescaled to [0, 1] and goes through
CTVSUM's own evaluation (LitModel.evaluate_scores: dataset transform, Gaussian sigma 1, knapsack 15%, F1, tau).
Reported: tau and F1 as mean over seeds of the mean over the 5 splits (the usual protocol); Wilcoxon on per-video tau
(each distinct video once: 34 TVSum / 18 SumMe) against 'hybrid + text'.

Usage: PYTHONPATH=. python experiments/summary_results.py [--names tvsum summe]
"""
import argparse
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import CTVSUM, CTVSUM_TEXT, FEATS, HYBRID, RAW_LD, norm01, terms
from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
from shot_level_check import shot_terms
from text_saliency_fusion import step_saliency

W = 0.2
BASE = 'hybrid + text (base)'


def recipe(cv, ct, rc):
    v = norm01(terms(cv, *rc[0], 1.0))
    return v if rc[1] is None else 0.7 * v + 0.3 * norm01(terms(ct, *rc[1], 1.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    args = parser.parse_args()
    for name in args.names:
        (fv, _), (ft, _) = FEATS[name]
        sal, _ = step_saliency(name, 'data/interim/saliency', 'notitle')
        hv, ht = (h5py.File(f'data/interim/eccv16_dataset_{name}_{x}.h5', 'r') for x in (fv, ft))
        vst, tst = {}, {}
        for k in hv:
            shot = np.searchsorted(hv[k]['change_points'][:, 1], hv[k]['picks'][...])
            vst['/' + k] = shot_terms(hv[k]['features'][...], shot, ks=(2,))
            tst['/' + k] = shot_terms(ht[k]['features'][...], shot, ks=(2,))
        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        per_seed, per_video = {}, {}
        for seed in range(5):
            split_means = {}
            for s in range(5):
                cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
                cfg = make_cfg(name, s, fv, 'soft')
                ev = AdaptiveGCLitModel(cfg, cfg.hparams)
                for v in DPLDatasetRand(cfg.data, 'test').test_data:
                    k = v.name
                    base = recipe(cv[k], ct[k], HYBRID)
                    rawld = recipe(cv[k], ct[k], RAW_LD)
                    T = len(base)
                    rows = {
                        'CTVSUM visual (trained)': recipe(cv[k], ct[k], CTVSUM),
                        'CTVSUM + text (trained, 0.7/0.3)': recipe(cv[k], ct[k], CTVSUM_TEXT),
                        'untrained frame LD (Pang et al.)': rawld,
                        BASE: base,
                        '+ text shot GC': base + W * tst[k]['GC'],
                        '+ LLM saliency (no title)': base + W * sal[k],
                        '+ text shot GC + LLM saliency': base + W * tst[k]['GC'] + W * sal[k],
                        '+ visual shot LD': base + W * vst[k]['LD k2'],
                        'untrained frame LD + visual shot LD': rawld + W * vst[k]['LD k2'],
                        'baseline: earlier is better': 1 - np.arange(T) / max(T - 1, 1),
                        'baseline: shorter shot is better': 1 - vst[k]['length'],
                    }
                    for lb, sc in rows.items():
                        ev.on_test_start()
                        ev.evaluate_scores(v, torch.tensor(norm01(sc)))
                        split_means.setdefault(lb, {}).setdefault(s, []).append((ev.fms[-1], ev.tau_list[-1]))
                        per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])
            for lb, d in split_means.items():
                per_seed.setdefault(lb, []).append(np.mean([np.mean(x, axis=0) for x in d.values()], axis=0))
        ks = sorted(per_video[BASE])
        tv = {lb: np.array([np.nanmean(d[k]) for k in ks]) for lb, d in per_video.items()}
        print(f'\n== {name}: tau / F1 = mean over 5 seeds of the 5-split mean; Wilcoxon on {len(ks)} distinct videos vs base')
        for lb, r in per_seed.items():
            r = np.array(r)
            x = '' if lb == BASE else (f'   dtau {tv[lb].mean() - tv[BASE].mean():+.4f}, better on '
                                       f'{np.mean(tv[lb] > tv[BASE]):.2f}, p {wilcoxon(tv[lb] - tv[BASE]).pvalue:.3g}')
            print(f'   {lb:38s} tau {r[:, 1].mean():.4f} ± {r[:, 1].std():.4f}  F1 {r[:, 0].mean():.2%}{x}', flush=True)


if __name__ == '__main__':
    main()
