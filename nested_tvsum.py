"""TVSum (or SumMe, NESTED_NAME=summe) recipe chosen by nested selection only (no recipe, weight or add-on picked on the test split).

Candidate recipes (all label-free terms, no titles):
  frame   visual LD {raw, trained} x GC {none, raw, trained} x UNQ {no, yes}                          (12)
          text   none, or LD {raw, trained} x GC {none, raw, trained} x UNQ {no, yes}                 (13)
          fusion w * norm01(visual) + (1 - w) * norm01(text), w in {0.6, 0.7, 0.8}
  add-on  any subset of {visual shot GC, visual shot LD, text shot GC, text shot LD, LLM saliency (no title)},
          each + 0.2 (shot terms constant within a KTS shot, untrained, per video)                   (32)
  -> 12 * (1 + 12 * 3) * 32 = 14208 candidates. Soft spike flip is left out (it flags no TVSum video).
Selection: for seed and split s, the candidate with the best mean tau on the test videos of the other splits that are
not in split s's test set, scored by the models of those splits (they never trained on those videos; CTVSUM training
is label-free anyway). The pick is then evaluated on split s. Labels of split s are never used for choosing.
tau and rho are CTVSUM's evaluator (exp(s - 1), Gaussian sigma 1, Kendall tau-b / Spearman per annotator, mean) computed
exactly in batch; selection uses tau only; F1 comes from the original evaluator for the chosen recipe only.

Usage: [NESTED_NAME=summe] .venv/bin/python nested_tvsum.py [--workers 5]
"""
import argparse
import itertools
import json
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata, wilcoxon

from adaptive_gc_grid import FEATS, norm01, terms

NAME = os.environ.get('NESTED_NAME', 'tvsum')                         # tvsum or summe
V_GRID = list(itertools.product(['raw', 'trained'], ['none', 'raw', 'trained'], [0, 1]))
T_GRID = [None] + V_GRID
W_GRID = [0.6, 0.7, 0.8]
ADDONS = ['visual shot GC', 'visual shot LD', 'text shot GC', 'text shot LD', 'saliency']
A_GRID = list(itertools.product([0, 1], repeat=len(ADDONS)))
FRAME = [(v, None, None) for v in V_GRID] + [(v, t, w) for v in V_GRID for t in V_GRID for w in W_GRID]
CANDS = [(f, a) for f in FRAME for a in A_GRID]
W_ADD = 0.2
NONE = (0,) * len(ADDONS)
CTVSUM = ((('trained', 'trained', 1), None, None), NONE)
HYBRID = ((('raw', 'raw', 1), ('trained', 'trained', 1), 0.7), NONE)
G = {}


def label(c):
    (v, t, w), a = c
    f = lambda r: f'{r[0]} LD' + ('' if r[1] == 'none' else f' * {r[1]} GC') + (' * UNQ' if r[2] else '')
    s = f(v) if t is None else f'{w:.1f} [{f(v)}] + {1 - w:.1f} text [{f(t)}]'
    return s + ''.join(f' + 0.2 {n}' for n, on in zip(ADDONS, a) if on)


def kendall_mat(user_scores):
    """weights M so that mean_u tau_b(user_u, x) = <sign(x_i - x_j), M> / (2 sqrt(n0 - n1(x)))."""
    us = torch.tensor(user_scores, dtype=torch.float64)
    T = us.shape[1]
    n0 = T * (T - 1) / 2
    M = torch.zeros(T, T, dtype=torch.float64)
    for u in us:
        s = torch.sign(u[:, None] - u[None, :])
        n2 = (n0 * 2 - (s != 0).sum().item()) / 2                # tied pairs (diagonal is 0 in s, not counted)
        M += s / np.sqrt(n0 - n2)
    r = rankdata(user_scores, axis=1)
    r = r - r.mean(1, keepdims=True)
    R = (r / np.linalg.norm(r, axis=1, keepdims=True)).mean(0)   # mean_u rho(user_u, x) = <z(rank x), R>
    return (M / len(us), n0, R)


def user_targets(v):
    """what CTVSUM's evaluator correlates with: TVSum per-step scores, SumMe binary summaries every 15th frame."""
    return v['user_scores'][...] if NAME == 'tvsum' else v['user_summary'][...][:, ::15]


def batch_tau(scores, MR, bs=64):
    """scores (N, T) in [0, 1] -> CTVSUM TVSum (tau, rho) for each row, shape (N, 2)."""
    M, n0, R = MR
    x = gaussian_filter1d(np.exp(scores - 1) if NAME == 'tvsum' else scores + 0.05, 1, axis=1)
    rx = rankdata(x, axis=1)
    rx = rx - rx.mean(1, keepdims=True)
    rho = (rx @ R) / np.linalg.norm(rx, axis=1)
    x = torch.tensor(x, dtype=torch.float64)
    T = x.shape[1]
    out = []
    for i in range(0, len(x), bs):
        s = torch.sign(x[i:i + bs, :, None] - x[i:i + bs, None, :])
        n1 = ((s == 0).sum((1, 2)) - T) / 2
        out.append((s * M).sum((1, 2)) / 2 / torch.sqrt(n0 - n1))
    return np.stack([torch.cat(out).numpy(), rho], 1)


def video_scores(cv, ct, addon):
    vis = {r: norm01(terms(cv, *r, 1.0)) for r in V_GRID}
    txt = {r: norm01(terms(ct, *r, 1.0)) for r in V_GRID}
    frame = np.stack([vis[v] if t is None else w * vis[v] + (1 - w) * txt[t] for v, t, w in FRAME])
    add = np.stack([sum((W_ADD * addon[n] for n, on in zip(ADDONS, a) if on), np.zeros(frame.shape[1]))
                    for a in A_GRID])
    s = frame[:, None, :] + add[None, :, :]
    s = s.reshape(-1, s.shape[-1])
    mn, mx = s.min(1, keepdims=True), s.max(1, keepdims=True)
    return ((s - mn) / (mx - mn + 1e-12)).astype(np.float64)


def init():
    torch.set_num_threads(2)
    G['cache'] = pickle.load(open(f'text_exp_logs/adaptive_gc_{NAME}.pkl', 'rb'))
    G['addon'] = pickle.load(open(f'text_exp_logs/nested_{NAME}_addons.pkl', 'rb'))
    G['h5'] = h5py.File(f'data/interim/eccv16_dataset_{NAME}_google_pool5.h5', 'r')


def task(args):
    seed, s, keys = args
    (fv, _), (ft, _) = FEATS[NAME]
    cv, ct = G['cache'][(fv, seed, s)], G['cache'][(ft, seed, s)]
    out = {}
    for k in keys:
        MR = kendall_mat(user_targets(G['h5'][k[1:]]))
        out[k] = batch_tau(video_scores(cv[k], ct[k], G['addon'][k]), MR).astype(np.float32)
    return seed, s, out


def build_addons():
    from shot_level_check import shot_terms
    from text_saliency_fusion import step_saliency
    (fv, _), (ft, _) = FEATS[NAME]
    sal, _ = step_saliency(NAME, 'data/interim/saliency', 'notitle')
    hv, ht = (h5py.File(f'data/interim/eccv16_dataset_{NAME}_{x}.h5', 'r') for x in (fv, ft))
    out = {}
    for k in hv:
        shot = np.searchsorted(hv[k]['change_points'][:, 1], hv[k]['picks'][...])
        v, t = shot_terms(hv[k]['features'][...], shot, ks=(2,)), shot_terms(ht[k]['features'][...], shot, ks=(2,))
        out['/' + k] = {'visual shot GC': v['GC'], 'visual shot LD': v['LD k2'], 'text shot GC': t['GC'],
                        'text shot LD': t['LD k2'], 'saliency': sal['/' + k]}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    splits = json.load(open(f'data/interim/splits/{NAME}_splits.json'))
    if not os.path.exists(f'text_exp_logs/nested_{NAME}_addons.pkl'):
        pickle.dump(build_addons(), open(f'text_exp_logs/nested_{NAME}_addons.pkl', 'wb'))
    path = f'text_exp_logs/nested_{NAME}_taus.pkl'
    if os.path.exists(path):
        E = pickle.load(open(path, 'rb'))
    else:
        jobs = [(sd, s, ['/' + k for k in splits[s]['test_keys']]) for sd in args.seeds for s in range(5)]
        with Pool(args.workers, initializer=init) as pool:
            E = {(sd, s): out for sd, s, out in pool.imap_unordered(task, jobs)}
        pickle.dump(E, open(path, 'wb'))
    print(f'{NAME}: {len(CANDS)} candidates, {len(E)} (seed, split) entries', flush=True)
    idx = {c: i for i, c in enumerate(CANDS)}

    def pick(seed, s, allowed):
        test = set(splits[s]['test_keys'])
        val = [E[(seed, j)]['/' + k][:, 0] for j in range(5) if j != s for k in splits[j]['test_keys'] if k not in test]
        m = np.nanmean(val, axis=0)
        return allowed[int(np.nanargmax(m[allowed]))]

    restricted = [idx[(f, NONE)] for f in FRAME if f[2] in (None, 0.7)]       # = old 260-grid space minus soft flip
    no_add = [idx[(f, NONE)] for f in FRAME]
    every = list(range(len(CANDS)))
    rows = {'trained CTVSUM (visual)': lambda sd, s: idx[CTVSUM],
            'hybrid + text (pre-specified)': lambda sd, s: idx[HYBRID],
            'nested: frame grid, w 0.7': lambda sd, s: pick(sd, s, restricted),
            'nested: frame grid, w nested': lambda sd, s: pick(sd, s, no_add),
            'nested: full grid (main)': lambda sd, s: pick(sd, s, every)}

    from adaptive_gc_exp import make_cfg
    from datasets import DPLDatasetRand
    from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
    (fv, _), (ft, _) = FEATS[NAME]
    cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{NAME}.pkl', 'rb'))
    addon = pickle.load(open(f'text_exp_logs/nested_{NAME}_addons.pkl', 'rb'))
    seeds = sorted({sd for sd, _ in E})
    res, pv, pr, picks, check = {}, {}, {}, {}, []
    for s in range(5):
        cfg = make_cfg(NAME, s, fv, 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        vids = {v.name: v for v in DPLDatasetRand(cfg.data, 'test').test_data}
        for sd in seeds:
            for lb, ch in rows.items():
                i = ch(sd, s)
                picks.setdefault(lb, []).append(i)
                (v, t, w), a = CANDS[i]
                for k, vid in vids.items():
                    cv, ct = cache[(fv, sd, s)][k], cache[(ft, sd, s)][k]
                    sc = norm01(terms(cv, *v, 1.0))
                    if t is not None:
                        sc = w * sc + (1 - w) * norm01(terms(ct, *t, 1.0))
                    sc = norm01(sc + sum((W_ADD * addon[k][n] for n, on in zip(ADDONS, a) if on), 0))
                    ev.on_test_start()
                    ev.evaluate_scores(vid, torch.tensor(sc))
                    check.append(np.abs(np.array([ev.tau_list[-1], ev.r_list[-1]]) - E[(sd, s)][k][i]).max())
                    res.setdefault(lb, {}).setdefault(sd, []).append((ev.fms[-1], ev.tau_list[-1], ev.r_list[-1]))
                    pr.setdefault(lb, {}).setdefault(k, []).append(ev.r_list[-1])
                    pv.setdefault(lb, {}).setdefault(k, []).append(ev.tau_list[-1])
    print(f'batch tau/rho vs CTVSUM evaluator: max |diff| {max(check):.2e} over {len(check)} evaluations')
    print(f'\n== {NAME}: tau / F1 = mean over {len(seeds)} seeds of the mean over the 5 splits\' test videos')
    ks = sorted(pv['trained CTVSUM (visual)'])
    tv = {lb: np.array([np.mean(d[k]) for k in ks]) for lb, d in pv.items()}
    rv = {lb: np.array([np.mean(d[k]) for k in ks]) for lb, d in pr.items()}
    for lb in rows:
        r = np.array([np.mean(res[lb][sd], axis=0) for sd in seeds])
        print(f'   {lb:30s} tau {r[:, 1].mean():.4f} ± {r[:, 1].std():.4f}  rho {r[:, 2].mean():.4f} ± '
              f'{r[:, 2].std():.4f}  F1 {r[:, 0].mean():.2%}   '
              f'per seed ' + ' '.join(f'{x:.4f}' for x in r[:, 1]))
    print(f'-- per-video Wilcoxon on {len(ks)} distinct videos (tau averaged over seeds and splits per video)')
    for lb in list(rows)[2:]:
        for ref in list(rows)[:2]:
            d, e = tv[lb] - tv[ref], rv[lb] - rv[ref]
            print(f'   {lb:30s} vs {ref:30s} dtau {d.mean():+.4f} (better on {np.mean(d > 0):.2f}, '
                  f'p {wilcoxon(d).pvalue:.3g})  drho {e.mean():+.4f} (p {wilcoxon(e).pvalue:.3g})')
    print('-- picks of the main nested selection (seed x split)')
    u, c = np.unique(picks['nested: full grid (main)'], return_counts=True)
    for i, n in sorted(zip(u, c), key=lambda x: -x[1]):
        print(f'   {n:2d}x  {label(CANDS[i])}')
    m = np.nanmean([a for e in E.values() for a in e.values()], axis=0)
    i = int(m[:, 0].argmax())
    print(f'-- descriptive only (chosen on test, optimistic): best candidate tau {m[i, 0]:.4f} rho {m[i, 1]:.4f}  '
          f'{label(CANDS[i])}')


if __name__ == '__main__':
    main()
