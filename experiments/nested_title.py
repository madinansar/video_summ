"""Nested selection with the LLM saliency score swapped (title / wrong-title control), everything else unchanged.

The 14,208 recipes, splits, seeds, cached CTVSUM terms, weight 0.2 and selection rule are those of nested_tvsum.py.
Only the 7,104 recipes that use saliency are rescored; the others are read from the old cache.
Conditions = data/interim/saliency/{name}_llm_saliency_{cond}.json: title, wrongtitle1, wrongtitle2, ...
Writes text_exp_logs/nested_{name}_taus_{cond}.pkl and prints the comparison; no old file is changed.

Usage: NESTED_NAME=summe PYTHONPATH=. .venv/bin/python experiments/nested_title.py [--conds title] [--workers 6]
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

import nested_tvsum as N
from nested_tvsum import A_GRID, ADDONS, CANDS, FRAME, NAME, label
from text_saliency_fusion import step_saliency

SAL = ADDONS.index('saliency')
ON = np.array([bool(c[1][SAL]) for c in CANDS])
G = {}


def init(sal):
    N.init()
    G['sal'] = sal


def task(args):
    cond, seed, s, keys = args
    (fv, _), (ft, _) = N.FEATS[NAME]
    cv, ct = N.G['cache'][(fv, seed, s)], N.G['cache'][(ft, seed, s)]
    out = {}
    for k in keys:
        MR = N.kendall_mat(N.user_targets(N.G['h5'][k[1:]]))
        addon = {**N.G['addon'][k], 'saliency': G['sal'][cond][k]}
        out[k] = N.batch_tau(N.video_scores(cv[k], ct[k], addon)[ON], MR).astype(np.float32)
    return cond, seed, s, out


def evaluate(E, splits, allowed):
    """nested pick per (seed, split) -> per-seed (tau, rho), per-video tau, picks."""
    seeds = sorted({sd for sd, _ in E})
    per_seed, per_vid, picks = {sd: [] for sd in seeds}, {}, []
    for sd, s in sorted(E):
        test = set(splits[s]['test_keys'])
        m = np.nanmean([E[(sd, j)]['/' + k][:, 0] for j in range(5) if j != s
                        for k in splits[j]['test_keys'] if k not in test], axis=0)
        i = allowed[int(np.nanargmax(m[allowed]))]
        picks.append(i)
        for k in splits[s]['test_keys']:
            per_seed[sd].append(E[(sd, s)]['/' + k][i])
            per_vid.setdefault(k, []).append(E[(sd, s)]['/' + k][i])
    r = np.array([np.mean(per_seed[sd], 0) for sd in seeds])
    return r, {k: np.mean(v, 0) for k, v in per_vid.items()}, picks


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--conds', nargs='+', default=['title'])
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    splits = json.load(open(f'data/interim/splits/{NAME}_splits.json'))
    old = pickle.load(open(f'text_exp_logs/nested_{NAME}_taus.pkl', 'rb'))
    addon = pickle.load(open(f'text_exp_logs/nested_{NAME}_addons.pkl', 'rb'))
    sal = {c: step_saliency(NAME, 'data/interim/saliency', c)[0] for c in ['notitle'] + a.conds}
    d = max(np.abs(sal['notitle'][k] - addon[k]['saliency']).max() for k in addon)
    print(f'{NAME}: no-title saliency file vs the one used in the paper: max |diff| {d:.1e}')
    path = lambda c: f'text_exp_logs/nested_{NAME}_taus_{c}.pkl'
    todo = [c for c in a.conds if not os.path.exists(path(c))]
    jobs = [(c, sd, s, ['/' + k for k in splits[s]['test_keys']]) for c in todo for sd, s in sorted(old)]
    jobs = [('notitle', 0, 0, ['/' + splits[0]['test_keys'][0]])] + jobs            # check: must reproduce the cache
    new = {c: {} for c in todo}
    with Pool(a.workers, initializer=init, initargs=(sal,)) as pool:
        for n, (c, sd, s, out) in enumerate(pool.imap_unordered(task, jobs)):
            if c == 'notitle':
                k, x = next(iter(out.items()))
                print(f'rescoring no-title reproduces the old cache: max |diff| {np.nanmax(np.abs(x - old[(sd, s)][k][ON])):.1e}')
                continue
            new[c][(sd, s)] = {k: np.where(ON[:, None], 0, old[(sd, s)][k]).astype(np.float32) for k in out}
            for k, x in out.items():
                new[c][(sd, s)][k][ON] = x
            print(f'{n}/{len(jobs) - 1}', flush=True)
    for c in todo:
        pickle.dump(new[c], open(path(c), 'wb'))
    every, off = np.arange(len(CANDS)), np.flatnonzero(~ON)
    res = {'no saliency': evaluate(old, splits, off), 'saliency, no title': evaluate(old, splits, every)}
    for c in a.conds:
        res[f'saliency, {c}'] = evaluate(pickle.load(open(path(c), 'rb')), splits, every)
    ks = sorted(res['no saliency'][1])
    t = {lb: np.array([v[1][k] for k in ks]) for lb, v in res.items()}
    print(f'\n== {NAME}: nested selection, {len(ks)} distinct test videos, p = per-video Wilcoxon on tau')
    for lb, (r, _, picks) in res.items():
        s = f'{lb:26s} tau {r[:, 0].mean():.4f} ± {r[:, 0].std():.4f}  rho {r[:, 1].mean():.4f}  in picks {ON[picks].sum():2d}/25'
        for ref in list(res)[:3]:
            if ref == lb:
                break
            x = t[lb][:, 0] - t[ref][:, 0]
            s += f' | vs {ref}: {r[:, 0].mean() - res[ref][0][:, 0].mean():+.4f} (better {np.mean(x > 0):.2f}, p {wilcoxon(x).pvalue:.3g})'
        print(s)
    for lb in list(res)[2:]:
        u, n = np.unique(res[lb][2], return_counts=True)
        print(f'-- picks, {lb}')
        for i, m in sorted(zip(u, n), key=lambda x: -x[1])[:6]:
            print(f'   {m:2d}x {label(CANDS[i])}')
    # one fixed recipe, no selection involved: hybrid + 0.2 saliency
    f = N.HYBRID[0]
    i = CANDS.index((f, tuple(int(n == 'saliency') for n in ADDONS)))
    src = {'no title': old, **{c: pickle.load(open(path(c), 'rb')) for c in a.conds}}
    v = {c: np.array([np.mean([E[(sd, s)]['/' + k][i, 0] for sd, s in E if k in splits[s]['test_keys']]) for k in ks])
         for c, E in src.items()}
    for c in a.conds:
        x = v[c] - v['no title']
        print(f'-- fixed recipe (hybrid + 0.2 saliency), {c} vs no title: {x.mean():+.4f} per video, p {wilcoxon(x).pvalue:.3g}')


if __name__ == '__main__':
    main()
