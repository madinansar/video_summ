"""Supervised weighting of ALL our components (continuous, supervised version of nested selection).

Every component gets a weight learned from gtscore of the split's training videos:
  columns per frame (each norm01 within the video):
    visual  raw LD, raw GC, trained LD, trained GC, UNQ      text  the same five
    add-ons visual shot GC, visual shot LD, text shot GC, text shot LD, LLM saliency (no title)
  models
    additive        s = sum_i w_i x_i                         (weighted sum, like the + 0.2 add-ons)
    multiplicative  s = sum_i w_i log(x_i + 0.01)             (= prod x_i^w_i, learned exponents, like LD * GC * UNQ)
    both            the two together
  loss  1 - Pearson(s, gtscore) per training video, mean over videos, + ridge 1e-3 |w|^2. Adam, 300 steps.
  Pearson is scale-free, so only the ranking direction of each component matters (tau / rho are rank metrics).

Terms come from the cached label-free CTVSUM models (text_exp_logs/adaptive_gc_{name}.pkl): a split-s test video is
scored by model (seed, s); a training video by the model of another split j that held it out. So the training pool is
exactly nested selection's validation pool (other splits' test videos; TVSum ~24, SumMe ~12). No retraining. Labels of split s's test videos are never used. Label curve: first k training videos of the same
permutation as ctvsum_supervised.py.

Baseline = our full method (nested pick, same cached terms; reproduces nested_tvsum.log 0.1741 / 0.1067).
Usage: .venv/bin/python supervised_weights.py   -> text_exp_logs/supervised_weights.log
"""
import json
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from adaptive_gc_grid import FEATS
from ctvsum_supervised import evaluate, full_recipe, n01

COMP = ['laln_raw', 'lunif_raw', 'laln', 'lunif', 'unq']
CNAME = ['raw LD', 'raw GC', 'trained LD', 'trained GC', 'UNQ']
ADDONS = ['visual shot GC', 'visual shot LD', 'text shot GC', 'text shot LD', 'saliency']
COLS = [f'visual {c}' for c in CNAME] + [f'text {c}' for c in CNAME] + ADDONS
KS = {'tvsum': [5, 10, 20], 'summe': [5, 10]}
STEPS, LR, RIDGE = 300, 0.05, 1e-3


def to_np(c):
    return {k: n01(v.numpy() if hasattr(v, 'numpy') else v) for k, v in c.items()}


def columns(cv, ct, ad):
    x = [cv[c] for c in COMP] + [ct[c] for c in COMP] + [n01(ad[a]) for a in ADDONS]
    return np.stack(x, 1)                                                   # (T, 15)


def design(X, kind):
    if kind == 'additive':
        return X
    L = np.log(X + 0.01)
    return L if kind == 'multiplicative' else np.concatenate([X, L], 1)


def fit(Xs, gs, seed):
    torch.manual_seed(seed)
    Xt = [torch.tensor(x, dtype=torch.float64) for x in Xs]
    gt = [torch.tensor(g - g.mean(), dtype=torch.float64) for g in gs]
    gt = [g / (g.norm() + 1e-12) for g in gt]
    w = torch.zeros(Xs[0].shape[1], dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        w += 0.01 * torch.randn_like(w)
    opt = torch.optim.Adam([w], lr=LR)
    for _ in range(STEPS):
        loss = 0
        for x, g in zip(Xt, gt):
            s = x @ w
            s = s - s.mean()
            loss = loss + 1 - (s @ g) / (s.norm() + 1e-12)
        loss = loss / len(Xt) + RIDGE * (w @ w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach().numpy()


def run(name, w_log):
    (fv, _), (ft, _) = FEATS[name]
    cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
    addon = pickle.load(open(f'text_exp_logs/nested_{name}_addons.pkl', 'rb'))
    picks = json.load(open(f'text_exp_logs/nested_{name}_picks.json'))
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    h5 = h5py.File(f'data/interim/eccv16_dataset_{name}_google_pool5.h5', 'r')
    seeds = sorted({k[1] for k in cache if k[0] == fv and (fv, k[1], 0) in cache and k[2] == 0})
    seeds = [sd for sd in seeds if all((fv, sd, s) in cache and (ft, sd, s) in cache for s in range(5))]
    rows = ['ours: full method (nested pick)'] + [f'supervised weights, {kd}' for kd in
                                                  ('additive', 'multiplicative', 'both')]
    rows += [f'supervised weights, both, k = {k}' for k in KS[name]]
    res = {r: {} for r in rows}                     # row -> {(sd, s): {video: metrics}}
    W = {r: [] for r in rows[1:4]}
    for sd in seeds:
        for s in range(5):
            test = splits[s]['test_keys']
            terms = {}
            for k in test:
                terms[k] = (to_np(cache[(fv, sd, s)]['/' + k]), to_np(cache[(ft, sd, s)]['/' + k]))
            train = sorted({k for j in range(5) if j != s for k in splits[j]['test_keys'] if k not in test})
            for k in train:
                j = next(j for j in range(5) if j != s and k in splits[j]['test_keys'])
                terms[k] = (to_np(cache[(fv, sd, j)]['/' + k]), to_np(cache[(ft, sd, j)]['/' + k]))
            X = {k: columns(*terms[k], addon['/' + k]) for k in terms}
            G = {k: h5[k]['gtscore'][...].astype(np.float64) for k in terms}
            pk = picks[f'{sd}_{s}']
            res[rows[0]][(sd, s)] = {k: evaluate(name, h5[k], full_recipe(pk, *terms[k], addon['/' + k]))
                                     for k in test}
            perm = list(np.random.RandomState(100 * sd + s).permutation(train))
            jobs = [(r, kd, None) for r, kd in zip(rows[1:4], ('additive', 'multiplicative', 'both'))]
            jobs += [(f'supervised weights, both, k = {k}', 'both', k) for k in KS[name]]
            for r, kd, kk in jobs:
                tr = perm[:kk] if kk else perm
                w = fit([design(X[k], kd) for k in tr], [G[k] for k in tr], sd)
                if kk is None:
                    W[r].append(w)
                res[r][(sd, s)] = {k: evaluate(name, h5[k], n01(design(X[k], kd) @ w)) for k in test}
        print(f'   {name} seed {sd} done', flush=True)

    def summ(r):
        per_seed = np.array([np.mean([m for s in range(5) for m in res[r][(sd, s)].values()], 0) for sd in seeds])
        pv = {}
        for d in res[r].values():
            for k, m in d.items():
                pv.setdefault(k, []).append(m[1])
        return per_seed, {k: np.mean(v) for k, v in pv.items()}

    base_ps, base_v = summ(rows[0])
    ks = sorted(base_v)
    w_log(f'\n== {name}: {len(seeds)} seeds x 5 splits, {len(ks)} distinct test videos; baseline = {rows[0]}')
    w_log(f'   {"row":38s} {"F1":>6s} {"tau":>16s} {"rho":>7s} {"mAP@5":>6s} {"shotAP":>6s} {"dtau":>8s} '
          f'{"better":>6s} {"p":>8s}')
    for r in rows:
        ps, pv = summ(r)
        d = np.array([pv[k] - base_v[k] for k in ks])
        p = wilcoxon(d).pvalue if r != rows[0] else np.nan
        m, sdv = ps.mean(0), ps.std(0)
        w_log(f'   {r:38s} {m[0]:6.2%} {m[1]:.4f} ± {sdv[1]:.4f} {m[2]:.4f} {m[3]:6.3f} {m[4]:6.3f} '
              f'{m[1] - base_ps[:, 1].mean():+8.4f} {np.mean(d > 0) if r != rows[0] else np.nan:6.2f} {p:8.2g}')
    for r in rows[1:4]:
        wm = np.mean(W[r], 0)
        names = COLS if 'additive' in r else [f'log {c}' for c in COLS] if 'multi' in r else \
            COLS + [f'log {c}' for c in COLS]
        sign = np.mean(np.sign(W[r]) == np.sign(wm), 0)
        w_log(f'   learned weights, {r.split(", ")[1]} (mean over {len(W[r])} models; sign agreement):')
        for n, v, a in sorted(zip(names, wm, sign), key=lambda t: -abs(t[1])):
            w_log(f'      {n:28s} {v:+.3f}  ({a:.2f})')


def main():
    with open('text_exp_logs/supervised_weights.log', 'w') as log:
        w = lambda t: (print(t, flush=True), log.write(t + '\n'))
        for name in ('tvsum', 'summe'):
            run(name, w)


if __name__ == '__main__':
    main()
