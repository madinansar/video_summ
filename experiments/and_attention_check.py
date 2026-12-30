"""Two training-free ideas on the untrained V+T families of level_grid.py (no UNQ, no titles).

Base (= level_grid cells 'V+T | frame+shot | typicality / rarity'; VideoXum 'V | ...'), per modality m:
  typicality: norm01(LD_m * GC_m) + 0.2 shot GC_m      rarity: norm01(LD_m) + 0.2 shot LD_m
  fused: 0.7 norm01(visual) + 0.3 norm01(text)
1) SCORE-LEVEL AND of local dissimilarity: a frame counts as locally dissimilar only if it is in both modalities.
   LD_v and LD_t are replaced by one shared LD_and in both modality scores (everything else unchanged):
     AND prod  LD_and = LD_v * LD_t          AND min  LD_and = min(LD_v, LD_t)      (LD_m in [0, 1])
2) RECEIVED ATTENTION r_j = sum_i A_ij, A = softmax_{j != i}(cos(x_i, x_j) / tau) (rows sum to 1, so only the
   column sums carry information). High r = many frames attend to j = typical; low r = nobody does = rare.
     global   all frames               window   |i - j| <= W = 10 steps, r_j divided by the number of frames that
                                                can attend to j (otherwise the first / last frames get less)
     sources  V (visual self), T (text self), X (captions -> frames, aligned CLIP image / CLIP Qwen-caption,
              TVSum and SumMe only; tau_x = tau / 10, CLIP logit scale)
   Added like the shot terms, in the direction of the family: typicality + 0.2 norm01(log r), rarity
   + 0.2 norm01(-log r). tau in {0.05, 0.1, 0.2}, all fixed in advance.
Videos: the distinct held-out videos of level_grid (TVSum 34, SumMe 18, MoSu 670, VideoXum 4000). Untrained terms
-> one tau per video. Wilcoxon per video against the base of the same family. The family named 'default' is the
dataset's better one (TVSum, MoSu, VideoXum typicality; SumMe rarity); the other family is shown for completeness.

Usage: PYTHONPATH=. python experiments/and_attention_check.py [--names tvsum summe mosu videoxum] [--workers 4]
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
from generic_family_check import STREAMS
from few_shot_calibration import untrained_ld_gc
from shot_level_check import shot_terms

FAMS = ('typicality', 'rarity')
W_SHOT, W_V, W_ADD, WIN = 0.2, 0.7, 0.2, 10
TAUS = (0.05, 0.1, 0.2)


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def received(S, tau, window=None, no_diag=True):
    """Column sums of the row-softmax attention of the similarity matrix S (queries = rows)."""
    Z = S / tau
    n, m = Z.shape
    mask = np.zeros_like(Z, dtype=bool)
    if no_diag:
        mask |= np.eye(n, m, dtype=bool)
    if window is not None:
        i, j = np.indices(Z.shape)
        mask |= np.abs(i - j) > window
    Z = np.where(mask, -np.inf, Z)
    Z = np.exp(Z - Z.max(1, keepdims=True))
    A = Z / Z.sum(1, keepdims=True)
    r = A.sum(0)
    if window is not None:
        r = r / (~mask).sum(0)
    return r


def terms(x, shot):
    x = unit(x)
    ld, gc = untrained_ld_gc(x)
    st = shot_terms(x, shot, ks=(2,))
    return {'LD': ld, 'GC': gc, 'shot LD': st['LD k2'], 'shot GC': st['GC']}, x


def mod_score(T, fam, ld=None):
    ld = T['LD'] if ld is None else ld
    frame = ld * T['GC'] if fam == 'typicality' else ld
    return norm01(frame) + W_SHOT * (T['shot GC'] if fam == 'typicality' else T['shot LD'])


def fuse(T, fam, ld_and=None):
    s = norm01(mod_score(T['visual'], fam, ld_and))
    if 'text' in T:
        s = W_V * s + (1 - W_V) * norm01(mod_score(T['text'], fam, ld_and))
    return s


def video_rows(T, X, clip):
    rows = {}
    for fam in FAMS:
        base = fuse(T, fam)
        rows[f'{fam} | base'] = base
        if 'text' in T:
            lv, lt = T['visual']['LD'], T['text']['LD']
            rows[f'{fam} | AND prod'] = fuse(T, fam, lv * lt)
            rows[f'{fam} | AND min'] = fuse(T, fam, np.minimum(lv, lt))
        sign = 1 if fam == 'typicality' else -1
        srcs = {'V': (X['visual'], X['visual'], 1.0)}
        if 'text' in X:
            srcs['T'] = (X['text'], X['text'], 1.0)
        if clip is not None:
            srcs['X c->v'] = (clip[1], clip[0], 0.1)          # caption queries, frame keys: r = per frame
        for src, (q, k, scale) in srcs.items():
            S = q @ k.T
            for win in (None, WIN):
                for tau in TAUS:
                    r = received(S, tau * scale, win, no_diag=(src != 'X c->v'))
                    add = norm01(sign * np.log(r + 1e-12))
                    rows[f'{fam} | + r {src} {"window" if win else "global"} tau {tau}'] = base + W_ADD * add
    return rows


def task(args):
    name, keys = args
    files = {m: h5py.File(p, 'r') for m, p in STREAMS[name].items() if m != 'audio'}
    clipf = None
    if name in ('tvsum', 'summe'):
        clipf = (h5py.File(f'data/interim/eccv16_dataset_{name}_clip-img.h5', 'r'),
                 h5py.File(f'data/interim/eccv16_dataset_{name}_clip-cap-qwen.h5', 'r'))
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
        T, X = {}, {}
        for m, f in files.items():
            if h in f:
                T[m], X[m] = terms(f[h]['features'][...], shot)
        clip = None if clipf is None else (unit(clipf[0][h]['features'][...]), unit(clipf[1][h]['features'][...]))
        out[k] = {r: tau(v, norm01(s)) for r, s in video_rows(T, X, clip).items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for name in args.names:
        path = f'text_exp_logs/and_attention_{name}.pkl'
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
        rows = list(next(iter(res.values())))
        R = np.array([[res[k][r] for r in rows] for k in sorted(res)])
        R = R[np.isfinite(R).all(1)]
        col = {r: i for i, r in enumerate(rows)}
        default = 'rarity' if name == 'summe' else 'typicality'
        print(f'\n== {name}: {len(R)} distinct held-out videos', flush=True)
        for fam in (default, [f for f in FAMS if f != default][0]):
            b = R[:, col[f'{fam} | base']]
            print(f'   -- {fam}{" (default)" if fam == default else ""}: base tau {b.mean():+.4f}')
            for r in rows:
                if not r.startswith(fam + ' |') or r.endswith('base'):
                    continue
                d = R[:, col[r]] - b
                p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
                print(f'      {r.split(" | ")[1]:32s} {R[:, col[r]].mean():+.4f}  d {d.mean():+.4f}  '
                      f'better on {np.mean(d > 0):.2f}  p {p:.2g}', flush=True)


if __name__ == '__main__':
    main()
