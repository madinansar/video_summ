"""Untrained visual LD (CTVSUM's L*_align, no training) as the visual base, late-fused with the text model.

On SumMe the best CTVSUM score is local dissimilarity on the raw GoogLeNet features (tau 0.0960, = the paper); every
fusion so far used the trained visual model. Here: score = w * norm01(LD_raw visual) + (1 - w) * norm01(text), text one
of
  raw LD            untrained LD on the caption / transcript features
  LD / LD*GC / LD*GC*UNQ   the trained text model's terms (cached CTVSUM models, adaptive_gc_exp.py)
w = 0.7 is the weight fixed in the earlier fusion experiments; the other weights are a sweep on the test videos
(optimistic). References: raw visual LD alone, trained visual CTVSUM fused at 0.7 (the earlier base).
Visual raw LD does not depend on the seed; the trained text model does. TVSum / SumMe: GoogLeNet + Qwen captions,
CTVSUM's evaluation; MoSu: CLIP + RoBERTa transcripts.

Usage: PYTHONPATH=. python experiments/adaptive_gc_rawld_fusion.py [--names summe tvsum mosu] [--seeds 0 1 2]
"""
import argparse
import json

import h5py
import numpy as np
import torch

from adaptive_gc_exp import cached_components, make_cfg
from adaptive_gc_mosu_exp import evaluate
from datasets import DPLDatasetRand
from fuse_scores import norm01
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel

FEATS = {'tvsum': (('google_pool5', 1024), ('cap-mpnet-qwen', 768)),
         'summe': (('google_pool5', 1024), ('cap-mpnet-qwen', 768)),
         'mosu': (('clip', 768), ('roberta', 768))}
n_ = lambda c, k: np.nan_to_num(np.asarray(c[k], dtype=np.float64))
TEXT = {'raw LD': lambda c: n_(c, 'laln_raw'), 'LD': lambda c: n_(c, 'laln'),
        'LD*GC': lambda c: n_(c, 'laln') * n_(c, 'lunif'),
        'LD*GC*UNQ': lambda c: n_(c, 'laln') * n_(c, 'lunif') * n_(c, 'unq')}
WEIGHTS = [0.5, 0.6, 0.7, 0.8, 0.9]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['summe', 'tvsum', 'mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()

    for name in args.names:
        (fv, dv), (ft, dt) = FEATS[name]
        f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
        labels = ['raw visual LD alone', 'trained visual CTVSUM fused 0.7 (earlier base)'] + \
                 [f'raw LD + text {t} w={w:g}' for t in TEXT for w in WEIGHTS]
        results = {lb: [] for lb in labels}
        for seed in args.seeds:
            per_split = {lb: [] for lb in labels}
            for s in range(5):
                cv, ct = cached_components(name, s, fv, seed, dv), cached_components(name, s, ft, seed, dt)
                if name == 'mosu':
                    keys = splits[s]['test_keys']
                    run = lambda fn: np.nanmean([evaluate(f[k], fn('/' + k)) for k in keys], axis=0)
                else:
                    cfg = make_cfg(name, s, fv, 'soft')
                    ev = AdaptiveGCLitModel(cfg, cfg.hparams)
                    vids = DPLDatasetRand(cfg.data, 'test').test_data

                    def run(fn):
                        ev.on_test_start()
                        for v in vids:
                            ev.evaluate_scores(v, torch.tensor(fn(v.name)))
                        return np.array([np.mean(ev.fms), np.nanmean(ev.tau_list), np.nanmean(ev.r_list)])
                vis = lambda k: norm01(n_(cv[k], 'laln_raw'))
                full = lambda c: n_(c, 'laln') * n_(c, 'lunif') * n_(c, 'unq')
                fns = {'raw visual LD alone': vis,
                       'trained visual CTVSUM fused 0.7 (earlier base)':
                           lambda k: 0.7 * norm01(full(cv[k])) + 0.3 * norm01(full(ct[k]))}
                for t, tf in TEXT.items():
                    for w in WEIGHTS:
                        fns[f'raw LD + text {t} w={w:g}'] = \
                            lambda k, tf=tf, w=w: w * vis(k) + (1 - w) * norm01(tf(ct[k]))
                for lb in labels:
                    per_split[lb].append(run(fns[lb]))
            for lb in labels:
                results[lb].append(np.mean(per_split[lb], axis=0))
            print(f'{name} seed {seed} done', flush=True)

        print(f'\n== {name}: untrained visual LD late-fused with text; mean ± std over seeds {args.seeds}')
        for lb in labels:
            m, sd = np.mean(results[lb], axis=0), np.std(results[lb], axis=0)
            print(f'{lb:48s} tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f} ± {sd[2]:.4f}  F1 {m[0]:.2%} ± {sd[0]:.2%}',
                  flush=True)


if __name__ == '__main__':
    main()
