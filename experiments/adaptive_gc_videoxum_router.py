"""Content-based per-video recipe router on VideoXum (weakly supervised: labels only train the router).

Candidates: the 20 visual CTVSUM recipes (adaptive_gc_grid.py V_GRID), cached unsupervised terms (train_videoxum.py).
Target per video: the tau of every recipe (mean over 3 seeds) against the 10-annotator ground truth. The router predicts
the 20 taus from the video and picks the recipe with the highest prediction.
Router inputs (no labels):
  stats    13 video statistics (as adaptive_gc_videoxum_analysis.py)
  content  mean and std of the CLIP frame features (1024)
  curves   per recipe: std, top-15% contrast, mean correlation with the other recipes of its score curve (60)
Routers: ridge regression (alpha chosen on an inner split of the training folds) and a one-hidden-layer MLP (early
stopping on an inner split), each on stats / content / content + curves / all.
Cross-validation over the 5 test splits: train on 3200 videos, route the held-out 800. References: best fixed recipe
chosen on the training folds (= nested selection), per-video oracle. Per-video Wilcoxon router vs fixed; share of the
oracle gap recovered.

Usage: PYTHONPATH=. python experiments/adaptive_gc_videoxum_router.py [--workers 5]
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, wilcoxon

import adaptive_gc_videoxum_analysis as A
from adaptive_gc_grid import label, n_, norm01, terms
from video_stats import STATS, video_stats

TAU_CACHE = 'text_exp_logs/videoxum_recipe_taus.pkl'


def recipe_taus(workers):
    if os.path.exists(TAU_CACHE):
        return pickle.load(open(TAU_CACHE, 'rb'))
    from adaptive_gc_exp import make_cfg
    from lit_models.lit_aln_uni_adaptive import gc_weight
    f = h5py.File(A.H5, 'r')
    splits = json.load(open('data/interim/splits/videoxum_splits.json'))
    gc_cfg = dict(make_cfg('videoxum', 0, 'clip', 'soft', d_inp=512).adaptive_gc)
    w_soft = {'/' + k: gc_weight(video_stats(f[k]['features'][...]), gc_cfg) for s in splits for k in s['test_keys']}
    seeds = sorted({sd for _, sd, _ in pickle.load(open('text_exp_logs/adaptive_gc_videoxum.pkl', 'rb'))})
    with Pool(workers, initializer=A.init, initargs=(w_soft,)) as pool:
        res = pool.map(A.task, [(sd, s) for sd in seeds for s in range(5)])
    acc, split_of = {}, {}
    for sd, s, out in res:
        for k, (m, _) in out.items():
            acc.setdefault(k, []).append(m[:len(A.REC), 1])
            split_of[k] = s
    out = {'vids': sorted(acc), 'tau': np.array([np.nanmean(acc[k], 0) for k in sorted(acc)]),
           'split': np.array([split_of[k] for k in sorted(acc)]), 'w_soft': w_soft}
    pickle.dump(out, open(TAU_CACHE, 'wb'))
    return out


def features(vids, w_soft):
    f = h5py.File(A.H5, 'r')
    cache = pickle.load(open('text_exp_logs/adaptive_gc_videoxum.pkl', 'rb'))
    comp = {}
    for (_, sd, s), d in cache.items():
        if sd == 0:
            comp.update(d)
    S, C, R = [], [], []
    for k in vids:
        x = f[k.lstrip('/')]['features'][...].astype(np.float64)
        st = video_stats(x)
        c = comp[k]
        T = len(n_(c, 'laln'))
        S.append([st[s] for s in STATS] + [np.log(T),
                  np.sort(n_(c, 'laln_raw'))[::-1][:max(1, T // 20)].mean() / (n_(c, 'laln_raw').mean() + 1e-12),
                  spearmanr(n_(c, 'laln_raw'), n_(c, 'laln'))[0], n_(c, 'unq').std(), n_(c, 'lunif_raw').std()])
        xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        C.append(np.concatenate([xn.mean(0), xn.std(0)]))
        curves = np.array([norm01(terms(c, *vr, w_soft[k])) for vr, _ in A.REC])
        q = np.quantile(curves, 0.85, axis=1, keepdims=True)
        top = [r[r >= qq].mean() - r[r < qq].mean() if (r < qq).any() else 0 for r, qq in zip(curves, q[:, 0])]
        cc = np.nan_to_num(np.corrcoef(curves))
        R.append(np.concatenate([curves.std(1), top, (cc.sum(1) - 1) / (len(curves) - 1)]))
    return {'stats': np.nan_to_num(np.array(S)), 'content': np.array(C), 'curves': np.nan_to_num(np.array(R))}


def standardise(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-8
    return (tr - mu) / sd, (te - mu) / sd


def ridge(Xtr, Ytr, Xte, alpha):
    Xa = np.c_[Xtr, np.ones(len(Xtr))]
    Rg = alpha * np.eye(Xa.shape[1])
    Rg[-1, -1] = 0
    W = np.linalg.solve(Xa.T @ Xa + Rg, Xa.T @ Ytr)
    return np.c_[Xte, np.ones(len(Xte))] @ W


def fit_ridge(Xtr, Ytr, Xte, rng):
    inner = rng.permutation(len(Xtr)) < 0.8 * len(Xtr)
    best = min([0.1, 1, 10, 100, 1000, 10000],
               key=lambda a: -np.mean(Ytr[~inner][np.arange((~inner).sum()),
                                                  ridge(Xtr[inner], Ytr[inner], Xtr[~inner], a).argmax(1)]))
    return ridge(Xtr, Ytr, Xte, best)


def fit_mlp(Xtr, Ytr, Xte, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    inner = rng.permutation(len(Xtr)) < 0.85 * len(Xtr)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, Ytr.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt, Yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
    best, state, bad = -1e9, None, 0
    for ep in range(300):
        net.train()
        for b in np.array_split(rng.permutation(np.where(inner)[0]), max(1, inner.sum() // 128)):
            loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(Xt[~inner]).numpy()
        val = np.mean(Ytr[~inner][np.arange((~inner).sum()), p.argmax(1)])
        if val > best + 1e-5:
            best, state, bad = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 20:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        return net(torch.tensor(Xte, dtype=torch.float32)).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    D = recipe_taus(args.workers)
    vids, TAU, sp = D['vids'], np.nan_to_num(D['tau']), D['split']
    F = features(vids, D['w_soft'])
    inputs = {'stats': F['stats'], 'content': F['content'], 'content + curves': np.c_[F['content'], F['curves']],
              'all (stats + content + curves)': np.c_[F['stats'], F['content'], F['curves']]}
    labels = [label(r) for r in A.REC]
    n = np.arange(len(vids))
    fixed = np.zeros(len(vids))
    fixed_pick = {}
    for s in range(5):
        j = int(np.argmax(TAU[sp != s].mean(0)))
        fixed[sp == s] = TAU[sp == s, j]
        fixed_pick[s] = labels[j]
    oracle = TAU.max(1)
    print(f'== VideoXum content router: {len(vids)} videos, {TAU.shape[1]} recipes, 5-fold CV over the test splits')
    print(f'   best fixed recipe (chosen on training folds): tau {fixed.mean():.4f}  picks {set(fixed_pick.values())}')
    print(f'   per-video oracle: tau {oracle.mean():.4f}  (gap {oracle.mean() - fixed.mean():+.4f})')
    for iname, X in inputs.items():
        for rname in ('ridge', 'MLP'):
            routed = np.zeros(len(vids))
            chosen = np.zeros(len(vids), int)
            for s in range(5):
                tr, te = sp != s, sp == s
                Xtr, Xte = standardise(X[tr], X[te])
                P = fit_ridge(Xtr, TAU[tr], Xte, np.random.default_rng(s)) if rname == 'ridge' else \
                    fit_mlp(Xtr, TAU[tr], Xte, s)
                chosen[te] = P.argmax(1)
                routed[te] = TAU[te][np.arange(te.sum()), chosen[te]]
            d = routed - fixed
            rec = (routed.mean() - fixed.mean()) / (oracle.mean() - fixed.mean())
            top = np.bincount(chosen, minlength=len(labels))
            print(f'   {rname:5s} on {iname:30s} tau {routed.mean():.4f}  vs fixed {d.mean():+.4f} (better on '
                  f'{np.mean(d > 0):.2f}, worse on {np.mean(d < 0):.2f}, p {wilcoxon(d).pvalue if np.any(d) else 1:.2g}); '
                  f'oracle gap recovered {rec:+.1%}; most chosen: ' +
                  ', '.join(f'{labels[i]} {top[i] / len(vids):.0%}' for i in np.argsort(-top)[:3]), flush=True)


if __name__ == '__main__':
    main()
