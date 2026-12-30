"""Spike detection with parameter-free attention at the SHOT level vs the frame level (no training, no titles).

Question: does a per-video 'spike' statistic predict on which videos the rarity family beats the typicality family?
Label per video: d = tau(rarity) - tau(typicality), cells 'V+T | frame+shot | {rarity, typicality}' of level_grid.py
(VideoXum: 'V | ...'), no UNQ; y = d > 0. Same distinct held-out videos as level_grid.

Units u = frames, or KTS shots (shot feature = mean of the unit frame features, re-normalised). On unit features:
  received attention  A = softmax_{j != i}(cos(x_i, x_j) / tau), r_j = sum_i A_ij (mean 1)
    att_min   -log(min_j r_j / mean r)     one unit that (almost) nobody attends to
    att_cv    std(r) / mean(r)
  isolation  iso_z = max z-score of 1 - max_{j != i} cos(x_i, x_j)
Cross-modal (aligned CLIP image / CLIP Qwen-caption features, TVSum and SumMe only), A = softmax_j(cos(v_i, c_j) / tc)
with the own caption allowed:
    x_v2c_min  att_min of the attention captions receive from frames / shots
    x_c2v_min  att_min of the attention frames / shots receive from captions
    x_both_min att_min of sqrt(r_visual_self * r_c2v): ignored in BOTH the visual self-attention and by the captions
Baseline: wvar_cv on the visual frames (video_stats.py, the old spike statistic). Fixed in advance: tau 0.1, tc 0.01.
Visual self-attention on GoogLeNet (TVSum / SumMe) or CLIP (MoSu / VideoXum); text on MPNet captions / RoBERTa speech.

Outputs per dataset: base rate of 'rarity wins', AUC of every statistic (max(AUC, 1 - AUC) with the direction) and
Spearman with d, a permutation null for the best statistic (multiple comparisons), and a PRE-SPECIFIED gate:
start from the dataset's better family (mean over videos), switch the q = 10% / 20% videos with the most extreme
statistic towards 'spike -> rarity' (default typicality: spikiest -> rarity; default rarity: least spiky ->
typicality). Gated tau vs default, Wilcoxon over videos.

Usage: PYTHONPATH=. python experiments/shot_spike_xattn.py [--names tvsum summe mosu videoxum]
"""
import argparse
import pickle

import h5py
import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

from generic_family_check import STREAMS
from video_stats import video_stats

TAU, TC = 0.1, 0.01
QS = (0.1, 0.2)
N_PERM = 2000


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def shot_means(x, shot):
    ids = np.unique(shot)
    return unit(np.stack([x[shot == s].mean(0) for s in ids]))


def softmax_rows(S, t, no_diag):
    Z = S / t
    if no_diag:
        np.fill_diagonal(Z, -np.inf)
    Z = np.exp(Z - Z.max(1, keepdims=True))
    return Z / Z.sum(1, keepdims=True)


def received_self(x):
    return softmax_rows(x @ x.T, TAU, True).sum(0)


def att_min(r):
    return -np.log(r.min() / r.mean() + 1e-12)


def self_stats(x, p):
    S = x @ x.T
    np.fill_diagonal(S, -np.inf)
    iso = 1 - S.max(1)
    r = received_self(x)
    return {f'{p} att_min': att_min(r), f'{p} att_cv': r.std() / r.mean(),
            f'{p} iso_z': ((iso - iso.mean()) / (iso.std() + 1e-12)).max()}, r


def cross_stats(v, c, r_vself, p):
    A = softmax_rows(v @ c.T, TC, False)              # visual units attend to captions
    B = softmax_rows(c @ v.T, TC, False)              # captions attend to visual units
    r_c2v = B.sum(0)
    return {f'{p} x_v2c_min': att_min(A.sum(0)), f'{p} x_c2v_min': att_min(r_c2v),
            f'{p} x_both_min': att_min(np.sqrt(r_vself * r_c2v))}


def video_feats(name, h, files):
    v = files['visual'][h]
    shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
    if len(np.unique(shot)) < 3:
        return None
    out = {'wvar_cv (frames)': video_stats(v['features'][...])['wvar_cv']}
    rv = {}
    for m in ('visual', 'text'):
        if m not in files or h not in files[m]:
            continue
        x = unit(files[m][h]['features'][...])
        for lv, u in (('frame', x), ('shot', shot_means(x, shot))):
            s, r = self_stats(u, f'{m[0].upper()} {lv}')
            out.update(s)
            if m == 'visual':
                rv[lv] = r
    if 'clip_v' in files and h in files['clip_v']:
        cv, cc = unit(files['clip_v'][h]['features'][...]), unit(files['clip_c'][h]['features'][...])
        for lv, a, b in (('frame', cv, cc), ('shot', shot_means(cv, shot), shot_means(cc, shot))):
            # r_vself on the CLIP visual units, so x_both_min stays within one aligned space
            out.update(cross_stats(a, b, received_self(a), f'X {lv}'))
    return out


def auc(score, y):
    r = rankdata(score)
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    args = parser.parse_args()
    rng = np.random.RandomState(0)
    for name in args.names:
        res = pickle.load(open(f'text_exp_logs/level_grid_{name}.pkl', 'rb'))
        ms = 'V' if name == 'videoxum' else 'V+T'
        rar, typ = f'{ms} | frame+shot | rarity', f'{ms} | frame+shot | typicality'
        files = {m: h5py.File(p, 'r') for m, p in STREAMS[name].items() if m != 'audio'}
        if name in ('tvsum', 'summe'):
            files['clip_v'] = h5py.File(f'data/interim/eccv16_dataset_{name}_clip-img.h5', 'r')
            files['clip_c'] = h5py.File(f'data/interim/eccv16_dataset_{name}_clip-cap-qwen.h5', 'r')
        keys, F, TR, TT = [], [], [], []
        for k in sorted(res):
            if not (np.isfinite(res[k][rar]) and np.isfinite(res[k][typ])):
                continue
            f = video_feats(name, k.lstrip('/'), files)
            if f is None:
                continue
            keys.append(k), F.append(f), TR.append(res[k][rar]), TT.append(res[k][typ])
        stats = [s for s in F[0] if all(s in f and np.isfinite(f[s]) for f in F)]
        X = np.array([[f[s] for s in stats] for f in F])
        TR, TT = np.array(TR), np.array(TT)
        d = TR - TT
        y = (d > 0).astype(int)
        n = len(y)
        default_rar = TR.mean() > TT.mean()
        base = TR if default_rar else TT
        print(f'\n== {name}: {n} videos, rarity wins on {y.mean():.0%}; typicality {TT.mean():+.4f}, rarity '
              f'{TR.mean():+.4f}, default = {"rarity" if default_rar else "typicality"}, oracle '
              f'{np.maximum(TR, TT).mean():+.4f}', flush=True)
        aucs = np.array([auc(X[:, i], y) for i in range(len(stats))])
        null = []
        for _ in range(N_PERM):
            yp = rng.permutation(y)
            a = np.array([auc(X[:, i], yp) for i in range(len(stats))])
            null.append(np.max(np.maximum(a, 1 - a)))
        null = np.array(null)
        print(f'   {"statistic":22s} {"AUC":>6s} dir   rho(d)    p    | gate q=10%: dtau, p | q=20%: dtau, p')
        for i, s in enumerate(stats):
            a = aucs[i]
            rho, pr = spearmanr(X[:, i], d)
            cells = []
            for q in QS:
                m = max(1, int(round(q * n)))
                order = np.argsort(X[:, i])
                idx = order[:m] if default_rar else order[-m:]   # least spiky -> typicality / spikiest -> rarity
                g = base.copy()
                g[idx] = (TT if default_rar else TR)[idx]
                dd = g - base
                p = wilcoxon(dd[dd != 0]).pvalue if (dd != 0).sum() > 5 else np.nan
                cells.append(f'{dd.mean():+.4f}, {p:.2g}')
            print(f'   {s:22s} {max(a, 1 - a):6.3f} {"+" if a >= 0.5 else "-":>3s} {rho:+7.3f} {pr:6.2g}   | '
                  + ' | '.join(cells), flush=True)
        best = np.max(np.maximum(aucs, 1 - aucs))
        print(f'   best AUC {best:.3f} ({stats[int(np.argmax(np.maximum(aucs, 1 - aucs)))]}), permutation p '
              f'{np.mean(null >= best):.3f} (null 95% {np.quantile(null, 0.95):.3f}); '
              f'"+" = higher statistic -> rarity wins (the spike hypothesis)', flush=True)


if __name__ == '__main__':
    main()
