"""Is typical (TVSum) vs rare (SumMe) caused by the label FORMAT? Swap the formats and repeat the comparison.

Targets (fixed before running)
  tvsum graded    20 annotators' 1-5 scores                        (the benchmark)
  tvsum binary    the benchmark's own 15% user_summary per annotator, every 15th frame  (MAIN test: SumMe's format)
  tvsum binary4   score >= 4 per annotator (about 12% of frames), no shots, no knapsack (robustness)
  summe binary    user_summary every 15th frame                    (the benchmark)
  summe graded    share of annotators who kept the frame (one graded target)
Comparisons
  A  untrained visual families of few_shot_calibration.py, all videos: typicality vs rarity
  B  trained CTVSUM (LD * GC * UNQ) vs untrained LD, held-out videos
  C  nested selection over the 14,208 recipes with the swapped labels used for choosing AND testing; component shares
The claim "the annotation task decides, not the label format" is supported if tvsum binary still prefers typicality.
It does not separate the task from the video content: TVSum and SumMe also contain different videos.
Evaluator: exp(s-1) for TVSum scores, s+0.05 for binary / SumMe targets, Gaussian sigma 1, tau-b per annotator, mean.
For binary targets tau-b only needs ranks: S = sum_{i in summary} (2 rank_i - T - 1); checked against the stored taus.
Writes text_exp_logs/label_format_{name}.pkl only; no existing result file is changed.

Usage: PYTHONPATH=. python experiments/label_format_check.py --name tvsum|summe --stage families|nested [--workers 3]
"""
import argparse, json, os, pickle, sys, time
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True, choices=['tvsum', 'summe'])
ap.add_argument('--stage', required=True, choices=['families', 'nested'])
ap.add_argument('--workers', type=int, default=3)
ARGS = ap.parse_args() if __name__ == '__main__' else None
if ARGS: os.environ['NESTED_NAME'] = ARGS.name

import h5py
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, rankdata, wilcoxon

import nested_tvsum as N

NAME = N.NAME
BIN = {'tvsum': ['binary', 'binary4'], 'summe': ['binary']}[NAME]
ALL = {'tvsum': ['graded', 'binary', 'binary4'], 'summe': ['binary', 'graded']}[NAME]


def target(v, kind):
    if NAME == 'tvsum' and kind == 'graded': return v['user_scores'][...]
    if NAME == 'tvsum' and kind == 'binary4': return (v['user_scores'][...] > 0.7).astype(float)
    T = len(v['picks'])
    us = v['user_summary'][...][:, ::15][:, :T]
    return us.mean(0, keepdims=True) if kind == 'graded' else us


def transform(s, kind):
    return gaussian_filter1d(np.exp(s - 1) if (NAME, kind) == ('tvsum', 'graded') else s + 0.05, 1, axis=-1)


def rank_tau(x, users):
    """mean over annotators of tau-b for BINARY users (U, T); x (N, T). Annotators with constant labels are skipped."""
    T = x.shape[1]; n0 = T * (T - 1) / 2
    r = rankdata(x, axis=1)
    xs = np.sort(x, axis=1)
    new = np.concatenate([np.ones((len(x), 1), bool), xs[:, 1:] != xs[:, :-1]], 1)
    n1 = np.zeros(len(x))
    for i in np.flatnonzero(~new.all(1)):
        c = np.diff(np.append(np.flatnonzero(new[i]), T)); n1[i] = (c * (c - 1) / 2).sum()
    k = users.sum(1); u = users[(k > 0) & (k < T)]; k = u.sum(1)
    S = (2 * r - T - 1) @ u.T
    return (S / np.sqrt(k * (T - k))[None]).mean(1) / np.sqrt(n0 - n1)


def tau_one(v, s, kind):
    x = transform(s, kind); u = target(v, kind)
    return float(np.nanmean([kendalltau(a, x)[0] for a in u]))


def comp_line(d, lab):
    return f'{lab} {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g}'


def families():
    from few_shot_calibration import recipes
    with h5py.File(f'data/interim/eccv16_dataset_{NAME}_google_pool5.h5') as f:
        R = {k: recipes(f[k]) for k in f}
        for kind in ALL:
            t = {fam: np.array([tau_one(f[k], R[k][fam], kind) for k in R]) for fam in ('typicality', 'rarity')}
            d = t['typicality'] - t['rarity']
            print(f'A {NAME:5s} {kind:8s} n {len(d)}  typicality {t["typicality"].mean():+.4f}  rarity {t["rarity"].mean():+.4f}  '
                  + comp_line(d, 'typ-rar') + f'  | positive share of labels {np.mean([(target(f[k], kind) > 0).mean() for k in R]):.3f}', flush=True)


def task(job):
    torch.set_num_threads(1)
    seed, s, k = job
    (fv, _), (ft, _) = N.FEATS[NAME]
    S = N.video_scores(N.G['cache'][(fv, seed, s)][k], N.G['cache'][(ft, seed, s)][k], N.G['addon'][k])
    v = N.G['h5'][k[1:]]; out = {}
    if BIN:
        x = transform(S, 'binary')
        a, b = [], []
        for i in range(0, len(x), 2048):
            for kind in BIN: out.setdefault(kind, []).append(rank_tau(x[i:i + 2048], target(v, kind)))
        out = {q: np.concatenate(z).astype(np.float32) for q, z in out.items()}
    if NAME == 'summe':
        out['graded'] = N.batch_tau(S, N.kendall_mat(target(v, 'graded')))[:, 0].astype(np.float32)
    return seed, s, k, out


COMP = {'visual LD untrained': lambda f, a: f[0][0] == 'raw', 'visual GC': lambda f, a: f[0][1] != 'none',
        'visual UNQ': lambda f, a: f[0][2] == 1, 'text UNQ': lambda f, a: f[1] is not None and f[1][2] == 1,
        'text GC': lambda f, a: f[1] is not None and f[1][1] != 'none', 'visual shot GC': lambda f, a: a[0], 'visual shot LD': lambda f, a: a[1],
        'text shot GC': lambda f, a: a[2], 'text shot LD': lambda f, a: a[3], 'saliency': lambda f, a: a[4]}


def nested(workers):
    splits = json.load(open(f'data/interim/splits/{NAME}_splits.json'))
    path = f'text_exp_logs/label_format_{NAME}.pkl'
    if os.path.exists(path): E = pickle.load(open(path, 'rb'))
    else:
        jobs = [(sd, s, '/' + k) for sd in range(5) for s in range(5) for k in splits[s]['test_keys']]
        E, t0 = {}, time.time()
        with Pool(workers, initializer=N.init) as pool:
            for i, (sd, s, k, o) in enumerate(pool.imap_unordered(task, jobs), 1):
                E[(sd, s, k)] = o
                if i % 25 == 0: print(f'  {i}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
        pickle.dump(E, open(path, 'wb'))
    old = pickle.load(open(f'text_exp_logs/nested_{NAME}_taus.pkl', 'rb'))
    bench = ALL[0]
    if bench in next(iter(E.values())):
        print('check: rank formula vs stored benchmark taus, max |diff| %.1e' % max(np.nanmax(np.abs(E[(sd, s, k)][bench] - old[(sd, s)][k][:, 0])) for sd, s, k in E))
    get = lambda sd, s, k, kind: E[(sd, s, k)][kind] if kind in E[(sd, s, k)] else old[(sd, s)][k][:, 0]
    idx = {c: i for i, c in enumerate(N.CANDS)}
    ld = idx[((('raw', 'none', 0), None, None), N.NONE)]
    picks = {}
    for kind in ALL:
        for sd in range(5):
            for s in range(5):
                test = set(splits[s]['test_keys'])
                val = [get(sd, j, '/' + k, kind) for j in range(5) if j != s for k in splits[j]['test_keys'] if k not in test]
                picks[(kind, sd, s)] = int(np.nanargmax(np.nanmean(val, 0)))
    keys = sorted({k for _, _, k in E})
    def per_video(ch, kind):
        return np.array([np.mean([get(sd, s, k, kind)[ch(sd, s)] for sd, s, q in E if q == k]) for k in keys])
    for kind in ALL:
        a, b = per_video(lambda *_: idx[N.CTVSUM], kind), per_video(lambda *_: ld, kind)
        print(f'B {NAME:5s} {kind:8s} n {len(keys)}  trained CTVSUM {a.mean():+.4f}  untrained LD {b.mean():+.4f}  ' + comp_line(a - b, 'CTVSUM-LD'))
    for kind in ALL:
        ps = [N.CANDS[picks[(kind, sd, s)]] for sd in range(5) for s in range(5)]
        print(f'C {NAME:5s} {kind:8s} picks/25: ' + ', '.join(f'{c} {sum(bool(g(f, a)) for f, a in ps)}' for c, g in COMP.items()))
        own = per_video(lambda sd, s: picks[(kind, sd, s)], kind); base = per_video(lambda sd, s: picks[(ALL[0], sd, s)], kind)
        print(f'    tau on {kind} labels: recipe chosen on {kind} labels {own.mean():.4f}, recipe chosen on the benchmark labels ({ALL[0]}) {base.mean():.4f}')


if __name__ == '__main__':
    rng = np.random.default_rng(0)                                    # rank formula vs scipy, with ties
    x = np.round(rng.random((20, 80)), 1); u = (rng.random((4, 80)) < .15).astype(float)
    ref = [np.mean([kendalltau(a, r)[0] for a in u]) for r in x]
    assert np.allclose(rank_tau(x, u), ref), 'rank formula'
    families() if ARGS.stage == 'families' else nested(ARGS.workers)
