"""Checks of the two exploratory findings of shot_level_check.py (TVSum: + text shot GC; SumMe: + visual shot LD),
no training, same evaluation (cached 5-seed CTVSUM terms, Wilcoxon on distinct videos vs the base):
  short-shot control   base + 0.2 (1 - shot length): do the shot terms beat 'shorter shots are more important'?
  other encoders       text shot GC from Qwen-short captions (MPNet) and from the Qwen captions with CLIP text;
                       visual shot LD (K = 2) from CLIP image features instead of GoogLeNet
  stronger base        untrained visual frame LD alone (best simple SumMe recipe) + 0.2 shot term
  both                 base + 0.2 text shot GC + 0.2 visual shot LD
Base = hybrid + text fixed 0.7 V + 0.3 T (as in shot_level_check.py).

Usage: PYTHONPATH=. python experiments/shot_level_followup.py [--names tvsum summe] [--seeds 0 1 2 3 4]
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
from shot_level_check import shot_terms

W = 0.2
SOURCES = {'GoogLeNet': 'google_pool5', 'CLIP img': 'clip-img', 'Qwen MPNet': 'cap-mpnet-qwen',
           'Qwen-short MPNet': 'cap-mpnet-qwen_short', 'Qwen CLIP-text': 'clip-cap-qwen'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    for name in args.names:
        (fv, _), (ft, _) = FEATS[name]
        hv = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        shots = {'/' + k: np.searchsorted(hv[k]['change_points'][:, 1], hv[k]['picks'][...]) for k in hv}
        ST = {}
        for lbl, feat in SOURCES.items():
            with h5py.File(f'data/interim/eccv16_dataset_{name}_{feat}.h5', 'r') as h:
                ST[lbl] = {'/' + k: shot_terms(h[k]['features'][...], shots['/' + k], ks=(2,)) for k in h}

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
                    raw_ld = norm01(terms(cv[k], 'raw', 'none', 0, 1.0))
                    short = 1 - ST['GoogLeNet'][k]['length']
                    tgc = {lbl: ST[lbl][k]['GC'] for lbl in ('Qwen MPNet', 'Qwen-short MPNet', 'Qwen CLIP-text')}
                    vld = {lbl: ST[lbl][k]['LD k2'] for lbl in ('GoogLeNet', 'CLIP img')}
                    rows = {'base            | hybrid + text': fixed,
                            'base            | + 0.2 short shots (control)': fixed + W * short}
                    for lbl, t in tgc.items():
                        rows[f'base            | + 0.2 text shot GC [{lbl}]'] = fixed + W * t
                    for lbl, t in vld.items():
                        rows[f'base            | + 0.2 visual shot LD [{lbl}]'] = fixed + W * t
                    rows['base            | + 0.2 text shot GC + 0.2 visual shot LD'] = \
                        fixed + W * tgc['Qwen MPNet'] + W * vld['GoogLeNet']
                    rows['untrained LD    | alone'] = raw_ld
                    rows['untrained LD    | + 0.2 short shots (control)'] = raw_ld + W * short
                    rows['untrained LD    | + 0.2 visual shot LD [GoogLeNet]'] = raw_ld + W * vld['GoogLeNet']
                    rows['untrained LD    | + 0.2 text shot GC [Qwen MPNet]'] = raw_ld + W * tgc['Qwen MPNet']
                    for lb, score in rows.items():
                        ev.evaluate_scores(v, torch.tensor(norm01(score)))
                        per_seed.setdefault(lb, {}).setdefault(seed, []).append(ev.tau_list[-1])
                        per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])

        print(f'\n== {name}: mean tau over seeds {args.seeds}; Wilcoxon on distinct videos vs the row\'s base')
        for lb in per_seed:
            base = lb.split('|')[0]
            ref = 'base            | hybrid + text' if base.startswith('base') else 'untrained LD    | alone'
            ks = sorted(per_video[ref])
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in ks])
            d = d[~np.isnan(d)]
            test = '' if lb == ref else f'   dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g}'
            print(f'   {lb:62s} tau {np.mean(m):+.4f}{test}', flush=True)


if __name__ == '__main__':
    main()
