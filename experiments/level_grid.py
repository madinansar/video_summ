"""Frame level only vs shot level only vs frame + shot, visual only vs visual + text, hand-picked vs router (no titles).

Per modality m (untrained LD / GC / shot terms, generic_family_check.modality_terms; trained UNQ from the cached
CTVSUM models, held-out only as in calibrate_unq.py):
  frame       typicality: LD_m * GC_m [* UNQ_m]      rarity: LD_m [* UNQ_m]
  shot        typicality: shot GC_m                  rarity: shot LD_m        (UNQ is frame level: not used)
  frame+shot  norm01(frame) + 0.2 * shot (same family; frame rescaled first, as in summary_results.py)
Visual + text: 0.7 * norm01(visual score) + 0.3 * norm01(text score) at the same level (the fixed late fusion).
Options per cell: frame and frame+shot {typicality, rarity} x {UNQ off, on} = 4; shot {typicality, rarity} = 2.
  hand-picked  the best option of the cell on all videos (chosen on the test videos: optimistic)
  router       the option chosen from k labelled videos (2000 random draws), scored on the remaining videos
Videos: distinct held-out test videos (TVSum 34, SumMe 18, MoSu 670, VideoXum 4000; VideoXum has no text);
per-video tau = mean over the (seed, split) models that held the video out. Videos with an undefined tau in any row
(e.g. a single KTS shot -> constant shot score) are dropped.
Wilcoxon (per video): hand-picked frame+shot vs frame only with the same option, and vs shot only, same family.

Usage: PYTHONPATH=. python experiments/level_grid.py [--names tvsum summe mosu videoxum] [--workers 3]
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
from calibrate_unq import load_items
from generic_family_check import STREAMS, modality_terms

FAMS = ('typicality', 'rarity')
LEVELS = ('frame', 'shot', 'frame+shot')
W_SHOT, W_V = 0.2, 0.7
KS = (5, 10, 20)


def options(level):
    return [(f, False) for f in FAMS] if level == 'shot' else [(f, u) for f in FAMS for u in (False, True)]


def msets(name):
    return ('V',) if name == 'videoxum' else ('V', 'V+T')


def label(mset, level, fam, unq):
    return f'{mset} | {level} | {fam}{" x UNQ" if unq else ""}'


def rows_of(name):
    return [label(ms, lv, f, u) for ms in msets(name) for lv in LEVELS for f, u in options(lv)]


def modality_score(Tm, Um, fam, unq, level):
    frame = Tm['LD frame'] * (Tm['GC frame'] if fam == 'typicality' else 1.0) * (Um if unq else 1.0)
    shot = Tm['GC shot'] if fam == 'typicality' else Tm['LD shot']
    return {'frame': frame, 'shot': shot, 'frame+shot': norm01(frame) + W_SHOT * shot}[level]


def cell_score(T, U, mset, fam, unq, level):
    s = norm01(modality_score(T['visual'], U.get('visual', 1.0), fam, unq, level))
    if mset == 'V+T' and 'text' in T:
        s = W_V * s + (1 - W_V) * norm01(modality_score(T['text'], U.get('text', 1.0), fam, unq, level))
    return s


def task(args):
    name, items = args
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
    for k, insts in items.items():
        h = k.lstrip('/')
        v = files['visual'][h]
        shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
        T = {m: modality_terms(f[h]['features'][...].astype(np.float64), shot) for m, f in files.items() if h in f}
        res = {}
        for ms in msets(name):
            for lv in LEVELS:
                for f, u in options(lv):
                    if not u:                                  # untrained: one score per video
                        res[label(ms, lv, f, u)] = tau(v, norm01(cell_score(T, {}, ms, f, u, lv)))
                        continue
                    t = []
                    for cv, ct in insts:                       # every model that held the video out
                        U = {'visual': np.asarray(cv['unq'], np.float64)}
                        if ct is not None:
                            U['text'] = np.asarray(ct['unq'], np.float64)
                        t.append(tau(v, norm01(cell_score(T, U, ms, f, u, lv))))
                    res[label(ms, lv, f, u)] = float(np.nanmean(t)) if np.isfinite(t).any() else np.nan
        out[k] = res
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    rng = np.random.RandomState(0)
    for name in args.names:
        rows = rows_of(name)
        path = f'text_exp_logs/level_grid_{name}.pkl'
        if os.path.exists(path):
            res = pickle.load(open(path, 'rb'))
        else:
            items = load_items(name)
            keys = sorted(items)
            nch = args.workers * 6
            res = {}
            with Pool(args.workers) as pool:
                for o in pool.map(task, [(name, {k: items[k] for k in keys[i::nch]}) for i in range(nch)]):
                    res.update(o)
            pickle.dump(res, open(path, 'wb'))
        X = np.array([[res[k][r] for r in rows] for k in sorted(res)])
        X = X[~np.isnan(X).any(1)]
        n = len(X)
        col = {r: i for i, r in enumerate(rows)}
        print(f'\n== {name}: {n} distinct held-out videos')
        for ms in msets(name):
            hp = {}
            for lv in LEVELS:
                ids = [col[label(ms, lv, f, u)] for f, u in options(lv)]
                mean = X[:, ids].mean(0)
                b = ids[int(np.argmax(mean))]
                hp[lv] = rows[b]
                cells = []
                for k in KS:
                    if k >= n - 2:
                        continue
                    got, hit = [], []
                    for _ in range(2000):
                        idx = rng.permutation(n)
                        c = ids[int(np.argmax(X[idx[:k]][:, ids].mean(0)))]
                        got.append(X[idx[k:], c].mean())
                        hit.append(c == b)
                    cells.append(f'k={k} {np.mean(got):+.4f} ({np.mean(hit):.0%})')
                print(f'   {ms:3s} {lv:10s} hand-picked {X[:, b].mean():+.4f} [{rows[b].split(" | ")[2]}]   router '
                      + ' | '.join(cells), flush=True)
            fused = hp['frame+shot']
            _, _, opt = fused.split(' | ')
            same_frame = label(ms, 'frame', opt.split(' x ')[0], ' x UNQ' in opt)
            same_shot = label(ms, 'shot', opt.split(' x ')[0], False)
            for ref in (same_frame, same_shot):
                d = X[:, col[fused]] - X[:, col[ref]]
                print(f'      frame+shot [{opt}] vs {ref.split(" | ")[1]} [{ref.split(" | ")[2]}]: {d.mean():+.4f} '
                      f'(better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g})', flush=True)


if __name__ == '__main__':
    main()
