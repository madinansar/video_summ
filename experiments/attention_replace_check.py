"""Can received attention REPLACE CTVSUM's untrained LD / GC (instead of being added on top)? No training, no titles.

Received attention per modality (and_attention_check.received): r_j = sum_i softmax_{j != i}(cos(x_i, x_j) / tau)_j.
  GC  -> R_typ = norm01(log r),  tau 0.2   (soft: 'how big is the group I belong to')
  LD  -> R_rar = norm01(-log r), tau 0.05  (sharp: 'nobody has me as a close match')
Main taus fixed before this run (0.2 was the best added term in and_attention_check.py on the same videos, so the
GC row is mildly optimistic); neighbours tau 0.1 shown as a sensitivity row. Shot terms and fusion unchanged.
Per modality m, typicality family:
  base           norm01(LD * GC)       + 0.2 shot GC
  GC -> R        norm01(LD * R_typ)    + 0.2 shot GC
  LD -> R        norm01(R_rar * GC)    + 0.2 shot GC
  both -> R      norm01(R_rar * R_typ) + 0.2 shot GC
rarity family:
  base           norm01(LD)    + 0.2 shot LD
  LD -> R        norm01(R_rar) + 0.2 shot LD
Fused 0.7 visual + 0.3 text (VideoXum visual only). Distinct held-out videos of level_grid, Wilcoxon vs base.

Usage: PYTHONPATH=. python experiments/attention_replace_check.py [--names tvsum summe mosu videoxum] [--workers 4]
"""
import argparse
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from adaptive_gc_grid import norm01
from and_attention_check import received, terms
from generic_family_check import STREAMS

W_SHOT, W_V = 0.2, 0.7
TYP = {'base': ('LD', 'GC'), 'GC -> R': ('LD', 'Rt0.2'), 'GC -> R (tau 0.1)': ('LD', 'Rt0.1'),
       'LD -> R': ('Rr0.05', 'GC'), 'LD -> R (tau 0.1)': ('Rr0.1', 'GC'), 'both -> R': ('Rr0.05', 'Rt0.2')}
RAR = {'base': 'LD', 'LD -> R': 'Rr0.05', 'LD -> R (tau 0.1)': 'Rr0.1'}


def add_r(T, x):
    S = x @ x.T
    for tau in (0.05, 0.1, 0.2):
        lr = np.log(received(S, tau) + 1e-12)
        T[f'Rt{tau}'], T[f'Rr{tau}'] = norm01(lr), norm01(-lr)


def rows(T):
    out = {}
    for fam, spec in (('typicality', TYP), ('rarity', RAR)):
        for r, terms_ in spec.items():
            def score(Tm):
                frame = Tm[terms_[0]] * Tm[terms_[1]] if fam == 'typicality' else Tm[terms_]
                return norm01(frame) + W_SHOT * Tm['shot GC' if fam == 'typicality' else 'shot LD']
            s = norm01(score(T['visual']))
            if 'text' in T:
                s = W_V * s + (1 - W_V) * norm01(score(T['text']))
            out[f'{fam} | {r}'] = s
    return out


def task(args):
    name, keys = args
    files = {m: h5py.File(p, 'r') for m, p in STREAMS[name].items() if m != 'audio'}
    if name in ('tvsum', 'summe'):
        from adaptive_gc_exp import make_cfg
        from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
        cfg = make_cfg(name, 0, 'google_pool5', 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()

        def tau(v, s):
            ev.evaluate_scores(v, torch.tensor(s))
            return ev.tau_list[-1]
    else:
        from adaptive_gc_mosu_exp import evaluate

        def tau(v, s):
            return evaluate(v, s)[1]
    out = {}
    for k in keys:
        h = k.lstrip('/')
        v = files['visual'][h]
        shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
        T = {}
        for m, f in files.items():
            if h in f:
                T[m], x = terms(f[h]['features'][...], shot)
                add_r(T[m], x)
        out[k] = {r: tau(v, norm01(s)) for r, s in rows(T).items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for name in args.names:
        path = f'text_exp_logs/attention_replace_{name}.pkl'
        if os.path.exists(path):
            res = pickle.load(open(path, 'rb'))
        else:
            keys = sorted(pickle.load(open(f'text_exp_logs/level_grid_{name}.pkl', 'rb')))
            nch = args.workers * 6
            res = {}
            with Pool(args.workers) as pool:
                for o in pool.map(task, [(name, keys[i::nch]) for i in range(nch)]):
                    res.update(o)
            pickle.dump(res, open(path, 'wb'))
        rs = list(next(iter(res.values())))
        R = np.array([[res[k][r] for r in rs] for k in sorted(res)])
        R = R[np.isfinite(R).all(1)]
        col = {r: i for i, r in enumerate(rs)}
        default = 'rarity' if name == 'summe' else 'typicality'
        print(f'\n== {name}: {len(R)} distinct held-out videos', flush=True)
        for fam in (default, 'rarity' if default == 'typicality' else 'typicality'):
            b = R[:, col[f'{fam} | base']]
            print(f'   -- {fam}{" (default)" if fam == default else ""}: base tau {b.mean():+.4f}')
            for r in rs:
                if r.startswith(fam + ' |') and not r.endswith('base'):
                    d = R[:, col[r]] - b
                    print(f'      {r.split(" | ")[1]:20s} {R[:, col[r]].mean():+.4f}  d {d.mean():+.4f}  '
                          f'better on {np.mean(d > 0):.2f}  p {wilcoxon(d).pvalue:.2g}', flush=True)


if __name__ == '__main__':
    main()
