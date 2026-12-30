"""Is per-video routing learnable at all? Do unsupervised video statistics predict which scoring path wins on a video?

Per video, tau of each path from the 5-seed grid (adaptive_gc_grid.py cache), averaged over seeds and the splits the
video is tested in. Routing decisions (label = which side has the higher tau on this video):
  novelty      untrained LD alone          vs  trained CTVSUM (LD * GC * UNQ)
  flip         trained CTVSUM with soft GC vs  trained CTVSUM
  text         trained CTVSUM + text       vs  trained CTVSUM
  unq          raw LD * raw GC * UNQ       vs  raw LD * raw GC
  hybrid       hybrid + text               vs  trained CTVSUM + text
Video statistics (no labels): video_stats.py on the visual and the text features (wvar_cv = the spike statistic,
dist_*, top10), the length, and from the cached terms: peakiness of the untrained LD curve, correlation of raw / trained
LD, std of UNQ, visual-text agreement of the LD curves (Spearman over time) and of the self-similarity structure
(correlation of the two frame x frame similarity matrices: needs no aligned features).
Outputs per decision: base rate, AUC of each statistic for the label (0.5 = no information; reported as max(AUC,
1 - AUC) with the direction), a permutation null for the best of all statistics (multiple comparisons), and a
leave-one-video-out logistic router on all statistics (uses labels: an upper estimate of what a learned router could
do) vs the best fixed side and the oracle.

Usage: PYTHONPATH=. python experiments/adaptive_gc_route_auc.py [--names tvsum summe mosu]
"""
import argparse
import pickle

import h5py
import numpy as np
from scipy.stats import rankdata, spearmanr

from adaptive_gc_grid import CTVSUM, CTVSUM_TEXT, FEATS, HYBRID, RAW_LD, RECIPES, n_
from video_stats import STATS, video_stats

DECISIONS = {'novelty': (RAW_LD, CTVSUM),
             'flip': ((('trained', 'trained-soft', 1), None), CTVSUM),
             'text': (CTVSUM_TEXT, CTVSUM),
             'unq': ((('raw', 'raw', 1), None), (('raw', 'raw', 0), None)),
             'hybrid': (HYBRID, CTVSUM_TEXT)}


def logistic(X, y, lam=10.0, iters=500):
    """L2-regularised logistic regression on standardised X (Newton steps) -> predict function."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Z.shape[1])
    R = lam * np.eye(Z.shape[1])
    R[-1, -1] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + R
        w -= np.linalg.solve(H, Z.T @ (p - y) + R @ w)
    return lambda x: (np.c_[(x - mu) / sd, np.ones(len(x))] @ w > 0).astype(int)


def auc(score, y):
    r = rankdata(score)
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def self_sim(x, n=200):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.linspace(0, len(x) - 1, min(n, len(x))).astype(int)]
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x @ x.T


def stats_for(name, videos, comps_v, comps_t):
    (fv, _), (ft, _) = FEATS[name]
    hv = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
    ht = h5py.File(f'data/interim/eccv16_dataset_{name}_{ft}.h5', 'r')
    rows = []
    for k in videos:
        xv, xt = hv[k]['features'][...], ht[k]['features'][...]
        sv, st = video_stats(xv), video_stats(xt)
        cv, ct = comps_v[k], comps_t[k]
        ld = n_(cv, 'laln_raw')
        m = min(len(xv), len(xt))
        Sv, St = self_sim(xv[:m]), self_sim(xt[:m])
        iu = np.triu_indices(len(Sv), 1)
        row = {f'vis {s}': sv[s] for s in STATS} | {f'txt {s}': st[s] for s in STATS} | {
            'log length': np.log(len(xv)),
            'raw LD peak (top5% / mean)': np.sort(ld)[::-1][:max(1, len(ld) // 20)].mean() / (ld.mean() + 1e-12),
            'raw vs trained LD corr': spearmanr(ld, n_(cv, 'laln'))[0],
            'UNQ std': n_(cv, 'unq').std(),
            'raw GC std': n_(cv, 'lunif_raw').std(),
            'vis-txt LD curve agreement': spearmanr(ld[:m], n_(ct, 'laln_raw')[:m])[0],
            'vis-txt self-sim agreement': np.corrcoef(Sv[iu], St[iu])[0, 1]}
        rows.append(row)
    names = list(rows[0])
    return names, np.nan_to_num(np.array([[r[s] for s in names] for r in rows]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu'])
    args = parser.parse_args()
    idx = {rc: i for i, rc in enumerate(RECIPES)}
    rng = np.random.default_rng(0)
    for name in args.names:
        grid = pickle.load(open(f'text_exp_logs/adaptive_gc_grid_{name}.pkl', 'rb'))
        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        (fv, _), (ft, _) = FEATS[name]
        acc, comps_v, comps_t = {}, {}, {}
        for (sd, s), vids in grid.items():
            for k, arr in vids.items():
                acc.setdefault(k, []).append(arr[:, 1])
                if k not in comps_v:
                    comps_v[k], comps_t[k] = cache[(fv, sd, s)][k], cache[(ft, sd, s)][k]
        videos = sorted(acc)
        tau = np.array([np.nanmean(acc[k], axis=0) for k in videos])          # videos x recipes
        snames, X = stats_for(name, videos, comps_v, comps_t)
        print(f'\n===== {name}: {len(videos)} tested videos, {len(snames)} statistics', flush=True)
        for dname, (a, b) in DECISIONS.items():
            ta, tb = tau[:, idx[a]], tau[:, idx[b]]
            keep = ~(np.isnan(ta) | np.isnan(tb))
            ta, tb, Xd = ta[keep], tb[keep], X[keep]
            y = (ta > tb).astype(int)
            if y.min() == y.max():
                print(f'-- {dname}: one side always wins, nothing to route')
                continue
            aucs = np.array([auc(Xd[:, j], y) for j in range(Xd.shape[1])])
            strength = np.maximum(aucs, 1 - aucs)
            null = [max(max(q, 1 - q) for q in (auc(Xd[:, j], yp) for j in range(Xd.shape[1])))
                    for yp in (rng.permutation(y) for _ in range(500))]
            p_best = np.mean(np.array(null) >= strength.max())
            pred = np.zeros(len(y))
            for i in range(len(y)):
                tr = np.arange(len(y)) != i
                if y[tr].min() == y[tr].max():
                    pred[i] = y[tr][0]
                    continue
                pred[i] = logistic(Xd[tr], y[tr])(Xd[i:i + 1])[0]
            routed = np.where(pred == 1, ta, tb)
            fixed = max(ta.mean(), tb.mean())
            print(f'-- {dname}: side A wins on {y.mean():.2f} of videos; tau A {ta.mean():.4f}, B {tb.mean():.4f}, '
                  f'oracle {np.maximum(ta, tb).mean():.4f}')
            for j in np.argsort(-strength)[:4]:
                print(f'     {snames[j]:30s} AUC {strength[j]:.3f} ({"high" if aucs[j] > 0.5 else "low"} -> A)')
            print(f'     best-statistic AUC {strength.max():.3f}, permutation p (max over {len(snames)} stats) '
                  f'{p_best:.3f}')
            print(f'     LOO logistic router (supervised upper estimate): accuracy {np.mean(pred == y):.2f} '
                  f'(majority {max(y.mean(), 1 - y.mean()):.2f}); tau {routed.mean():.4f} vs best fixed {fixed:.4f}',
                  flush=True)


if __name__ == '__main__':
    main()
