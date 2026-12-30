"""Hybrid CTVSUM score: LD / GC from the untrained features, UNQ from the trained model (cached terms, no training).

In CTVSUM's own table, training (feature refinement) makes LD and LD * GC worse on TVSum and SumMe; its benefit comes
from the uniqueness head, which only exists after training. So: take each term where it works best,
  LD_raw, GC_raw   CTVSUM's L*_align / L*_uniform on the pretrained features (no training)
  UNQ              the trained model's uniqueness head
and the soft spike flip on the untrained GC: gc = w * GC_raw + (1 - w) * (1 - GC_raw), w from the visual wvar_cv
(config rule, thresh 0.8 / temp 0.1). Visual rows, and late fusion with the trained text model (70% visual; text
LD * GC or the full text score). References: trained CTVSUM (visual, fused, fused + soft flip on both models, = the
earlier chosen configuration) and untrained LD alone.

Usage: PYTHONPATH=. python experiments/adaptive_gc_hybrid.py [--names summe tvsum mosu] [--seeds 0 1 2]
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
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel, gc_term, gc_weight
from video_stats import video_stats

FEATS = {'tvsum': (('google_pool5', 1024), ('cap-mpnet-qwen', 768)),
         'summe': (('google_pool5', 1024), ('cap-mpnet-qwen', 768)),
         'mosu': (('clip', 768), ('roberta', 768))}
n_ = lambda c, k: np.nan_to_num(np.asarray(c[k], dtype=np.float64))
full = lambda c, w=1.0: n_(c, 'laln') * gc_term(n_(c, 'lunif'), w) * n_(c, 'unq')
VISUAL = {                                               # (visual components, soft weight) -> score
    'trained LD*GC*UNQ (CTVSUM)': lambda c, w: full(c),
    'raw LD': lambda c, w: n_(c, 'laln_raw'),
    'raw LD * raw GC': lambda c, w: n_(c, 'laln_raw') * n_(c, 'lunif_raw'),
    'raw LD * soft raw GC': lambda c, w: n_(c, 'laln_raw') * gc_term(n_(c, 'lunif_raw'), w),
    'raw LD * UNQ': lambda c, w: n_(c, 'laln_raw') * n_(c, 'unq'),
    'raw LD * raw GC * UNQ (hybrid)': lambda c, w: n_(c, 'laln_raw') * n_(c, 'lunif_raw') * n_(c, 'unq'),
    'raw LD * soft raw GC * UNQ (hybrid soft)': lambda c, w: n_(c, 'laln_raw') * gc_term(n_(c, 'lunif_raw'), w)
                                                             * n_(c, 'unq')}
TEXT = {'text LD*GC': lambda c: n_(c, 'laln') * n_(c, 'lunif'), 'text full': lambda c: full(c)}
W_FUSE = 0.7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['summe', 'tvsum', 'mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()

    for name in args.names:
        (fv, dv), (ft, dt) = FEATS[name]
        f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
        gc_cfg = dict(make_cfg(name, 0, fv, 'soft', d_inp=dv).adaptive_gc)
        w_soft = {'/' + k: gc_weight(video_stats(f[k]['features'][...]), gc_cfg) for k in f}
        labels = [f'{v} | visual' for v in VISUAL] + [f'{v} | + {t}' for v in VISUAL for t in TEXT] + \
                 ['trained CTVSUM + soft flip, both models | + text full (earlier chosen)']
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
                fns = {}
                for vn, vf in VISUAL.items():
                    fns[f'{vn} | visual'] = lambda k, vf=vf: norm01(vf(cv[k], w_soft[k]))
                    for tn, tf in TEXT.items():
                        fns[f'{vn} | + {tn}'] = lambda k, vf=vf, tf=tf: (W_FUSE * norm01(vf(cv[k], w_soft[k]))
                                                                         + (1 - W_FUSE) * norm01(tf(ct[k])))
                fns[labels[-1]] = lambda k: (W_FUSE * norm01(full(cv[k], w_soft[k]))
                                             + (1 - W_FUSE) * norm01(full(ct[k], w_soft[k])))
                for lb in labels:
                    per_split[lb].append(run(fns[lb]))
            for lb in labels:
                results[lb].append(np.mean(per_split[lb], axis=0))
            print(f'{name} seed {seed} done', flush=True)

        print(f'\n== {name}: hybrid scores (untrained LD / GC, trained UNQ); mean ± std over seeds {args.seeds}')
        for lb in labels:
            m, sd = np.mean(results[lb], axis=0), np.std(results[lb], axis=0)
            print(f'{lb:62s} tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f} ± {sd[2]:.4f}  F1 {m[0]:.2%} ± {sd[0]:.2%}',
                  flush=True)


if __name__ == '__main__':
    main()
