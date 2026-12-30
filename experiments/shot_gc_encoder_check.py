"""Is the TVSum gain of text shot GC + LLM saliency also reachable with VISUAL shot GC alone, if the visual features
are semantic (CLIP, as on MoSu / VideoXum) instead of GoogLeNet? No training; hybrid + text base; cached 5-seed terms;
tau per distinct video (mean over seeds and overlapping splits); Wilcoxon vs base and vs 'saliency + text shot GC'.
Rows: + 0.2 visual shot GC [GoogLeNet], [CLIP img]; + 0.2 text shot GC [Qwen MPNet]; + 0.2 saliency (no title);
+ saliency + text shot GC; + saliency + text shot GC + visual shot GC [CLIP]; alone: visual shot GC [CLIP], [GoogLeNet].

Usage: PYTHONPATH=. python experiments/shot_gc_encoder_check.py [--names tvsum summe]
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
from text_saliency_fusion import step_saliency

W = 0.2
parser = argparse.ArgumentParser()
parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
args = parser.parse_args()
for name in args.names:
    (fv, _), (ft, _) = FEATS[name]
    sal, _ = step_saliency(name, 'data/interim/saliency', 'notitle')
    H = {lbl: h5py.File(f'data/interim/eccv16_dataset_{name}_{x}.h5', 'r')
         for lbl, x in (('GoogLeNet', 'google_pool5'), ('CLIP', 'clip-img'), ('text', 'cap-mpnet-qwen'))}
    gc = {lbl: {} for lbl in H}
    for k in H['GoogLeNet']:
        shot = np.searchsorted(H['GoogLeNet'][k]['change_points'][:, 1], H['GoogLeNet'][k]['picks'][...])
        for lbl, h in H.items():
            gc[lbl]['/' + k] = shot_terms(h[k]['features'][...], shot, ks=(2,))['GC']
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
                b = 0.7 * norm01(terms(cv[k], *HYBRID[0], 1.0)) + 0.3 * norm01(terms(ct[k], *HYBRID[1], 1.0))
                st = b + W * sal[k] + W * gc['text'][k]
                rows = {'base (hybrid + text)': b,
                        '+ visual shot GC [GoogLeNet]': b + W * gc['GoogLeNet'][k],
                        '+ visual shot GC [CLIP]': b + W * gc['CLIP'][k],
                        '+ text shot GC': b + W * gc['text'][k],
                        '+ saliency': b + W * sal[k],
                        '+ saliency + text shot GC': st,
                        '+ saliency + text shot GC + visual shot GC [CLIP]': st + W * gc['CLIP'][k],
                        'alone: visual shot GC [CLIP]': gc['CLIP'][k],
                        'alone: visual shot GC [GoogLeNet]': gc['GoogLeNet'][k]}
                for lb, sc in rows.items():
                    ev.evaluate_scores(v, torch.tensor(norm01(sc)))
                    per_video.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])
    ks = sorted(per_video['base (hybrid + text)'])
    T = {lb: np.array([np.nanmean(d[k]) for k in ks]) for lb, d in per_video.items()}
    ref2 = '+ saliency + text shot GC'
    print(f'\n== {name}: {len(ks)} distinct videos; tau per video averaged over seeds and overlapping splits')
    for lb, t in T.items():
        x = ''
        if lb != 'base (hybrid + text)':
            x = f'   vs base {t.mean() - T["base (hybrid + text)"].mean():+.4f} (p {wilcoxon(t - T["base (hybrid + text)"]).pvalue:.3g})'
        if lb not in ('base (hybrid + text)', ref2):
            x += f' | vs saliency+text shot GC {t.mean() - T[ref2].mean():+.4f} (p {wilcoxon(t - T[ref2]).pvalue:.3g})'
        print(f'   {lb:52s} tau {t.mean():+.4f}{x}', flush=True)
