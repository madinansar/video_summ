"""Few-shot calibration with CTVSUM's trained uniqueness term added to both families (no labels in training, no titles).

Why: the untrained families (calibrate_modalities.py) score ~0.10 on TVSum, below trained CTVSUM (0.152). The hybrid
recipe (raw LD x raw GC x trained UNQ) showed that UNQ carries most of that gap, so UNQ multiplies the frame term:
  typicality(M) x UNQ = norm01(mean_{m in M} (LD_m * GC_m * UNQ_m)) + 0.2 * mean_{m in M} shot GC_m
  rarity(M)     x UNQ = norm01(mean_{m in M} (LD_m * UNQ_m))        + 0.2 * mean_{m in M} shot LD_m
(the frame term is rescaled before adding the shot term, as in summary_results.py; without it the product of 2-3 terms
in [0, 1] has a small range and the 0.2 shot term dominates)
LD / GC / shot terms untrained (generic_family_check.modality_terms); UNQ_m from the cached CTVSUM models of
adaptive_gc_exp.py (visual everywhere, text on TVSum / SumMe / MoSu; audio has no trained model -> UNQ_audio = 1).
Held-out only: a video is scored by every (seed, split) model whose TEST split holds it (its UNQ never comes from a
model trained on it); per-video tau = mean over those models. Videos: the distinct test videos (TVSum 34, SumMe 18,
MoSu 670, VideoXum 4000), so the no-UNQ rows here differ slightly from calibrate_modalities.py (all videos).
Reference rows (not options): trained CTVSUM visual, hybrid visual, hybrid + text (0.7 / 0.3).
Calibration as before: 2000 random draws per k, k labelled videos choose an option, scored on the remaining videos.

Usage: PYTHONPATH=. python experiments/calibrate_unq.py [--names tvsum summe mosu videoxum] [--workers 5]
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
from scipy.stats import wilcoxon

from adaptive_gc_grid import FEATS, norm01
from generic_family_check import STREAMS, modality_terms

MODS = ['visual', 'text', 'audio']
SUBSETS = [c for r in (1, 2, 3) for c in itertools.combinations(MODS, r)]
FAMS = ('typicality', 'rarity')
KS = [1, 2, 3, 5, 10, 20, 50]
VIS_FEAT = {'tvsum': 'google_pool5', 'summe': 'google_pool5', 'mosu': 'clip', 'videoxum': 'clip'}


def short(s):
    return '+'.join(x[0].upper() for x in s)


def rows_of(name):
    subsets = SUBSETS if name != 'videoxum' else [('visual',)]
    opts = [f'{f} [V]' for f in FAMS] + [f'{f} [{short(s)}] x UNQ' for f in FAMS for s in subsets]
    refs = ['ref: CTVSUM trained, visual', 'ref: hybrid visual (raw LD x raw GC x UNQ)']
    if name != 'videoxum':
        refs.append('ref: hybrid + text (0.7 / 0.3)')
    return opts, refs


def family(T, U, fam, subset, unq):
    ms = [m for m in subset if m in T] or ['visual']
    u = {m: (U.get(m, 1.0) if unq else 1.0) for m in ms}
    if fam == 'typicality':                     # frame term rescaled to [0, 1] before + 0.2 shot (summary_results.py)
        return (norm01(np.mean([T[m]['LD frame'] * T[m]['GC frame'] * u[m] for m in ms], 0))
                + 0.2 * np.mean([T[m]['GC shot'] for m in ms], 0))
    return norm01(np.mean([T[m]['LD frame'] * u[m] for m in ms], 0)) + 0.2 * np.mean([T[m]['LD shot'] for m in ms], 0)


def scores(name, T, cv, ct):
    U = {'visual': np.asarray(cv['unq'], np.float64)}
    if ct is not None:
        U['text'] = np.asarray(ct['unq'], np.float64)
    subsets = SUBSETS if name != 'videoxum' else [('visual',)]
    out = {f'{f} [V]': family(T, U, f, ('visual',), False) for f in FAMS}
    out.update({f'{f} [{short(s)}] x UNQ': family(T, U, f, s, True) for f in FAMS for s in subsets})
    c = {k: np.nan_to_num(np.asarray(x, np.float64)) for k, x in cv.items()}
    out['ref: CTVSUM trained, visual'] = c['laln'] * c['lunif'] * c['unq']
    hv = c['laln_raw'] * c['lunif_raw'] * c['unq']
    out['ref: hybrid visual (raw LD x raw GC x UNQ)'] = hv
    if ct is not None:
        t = {k: np.nan_to_num(np.asarray(x, np.float64)) for k, x in ct.items()}
        out['ref: hybrid + text (0.7 / 0.3)'] = 0.7 * norm01(hv) + 0.3 * norm01(t['laln'] * t['lunif'] * t['unq'])
    return out


def task(args):
    """args: (name, {video: [(cv, ct), ...] one entry per held-out model}) -> {video: {row: mean tau}}."""
    name, items = args
    files = {m: h5py.File(p, 'r') for m, p in STREAMS[name].items()}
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
        T = {}
        for m, f in files.items():
            if h not in f:
                continue
            x = f[h]['features'][...].astype(np.float64)
            if 'mask' in f[h]:
                mk = f[h]['mask'][...].astype(bool)
                if mk.sum() < 5:
                    continue
                x[~mk] = x[mk].mean(0)
            T[m] = modality_terms(x, shot)
        per = {}
        for cv, ct in insts:
            for lb, s in scores(name, T, cv, ct).items():
                per.setdefault(lb, []).append(tau(v, norm01(s)))
        out[k] = {lb: float(np.nanmean(x)) if np.isfinite(x).any() else np.nan for lb, x in per.items()}
    return out


def load_items(name):
    cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
    fv = VIS_FEAT[name]
    ft = FEATS[name][1][0] if name in FEATS else None
    items = {}
    for (feat, seed, s), d in cache.items():
        if feat != fv:
            continue
        dt = cache.get((ft, seed, s)) if ft else None
        for k, cv in d.items():
            items.setdefault(k, []).append((cv, dt[k] if dt is not None else None))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    rng = np.random.RandomState(0)
    for name in args.names:
        opts, refs = rows_of(name)
        path = f'text_exp_logs/calibrate_unq_{name}.pkl'
        if os.path.exists(path):
            res = pickle.load(open(path, 'rb'))
        else:
            items = load_items(name)
            keys = sorted(items)
            nch = args.workers * 4
            chunks = [(name, {k: items[k] for k in keys[i::nch]}) for i in range(nch)]
            res = {}
            with Pool(args.workers) as pool:
                for o in pool.map(task, chunks):
                    res.update(o)
            pickle.dump(res, open(path, 'wb'))
        rows = opts + refs
        X = np.array([[res[k][r] for r in rows] for k in sorted(res)])
        X = X[~np.isnan(X).any(1)]
        n, mean = len(X), X.mean(0)
        R = {r: X[:, i] for i, r in enumerate(rows)}
        print(f'\n== {name}: {n} distinct held-out videos; mean tau (per video = mean over the models that held it out)')
        no, nu = 'typicality [V]', 'typicality [V] x UNQ'
        for i in np.argsort(-mean):
            r = rows[i]
            extra = ''
            if r == nu or r == 'rarity [V] x UNQ':
                base = r.replace(' x UNQ', '')
                extra = f'   vs {base}: {R[r].mean() - R[base].mean():+.4f} (p {wilcoxon(R[r] - R[base]).pvalue:.3g})'
            print(f'   {r:46s} {mean[i]:+.4f}{extra}')
        best_opt = max(range(len(opts)), key=lambda i: mean[i])
        strategies = {
            'family only, visual, no UNQ (old router)': [opts.index(f'{f} [V]') for f in FAMS],
            'family only, visual x UNQ (new router)': [opts.index(f'{f} [V] x UNQ') for f in FAMS],
            'family x UNQ on/off, visual (4)': [opts.index(o) for o in (f'{f} [V]' for f in FAMS)]
                                               + [opts.index(f'{f} [V] x UNQ') for f in FAMS],
        }
        if name != 'videoxum':
            strategies['family + modalities x UNQ (14)'] = [i for i, o in enumerate(opts) if o.endswith('x UNQ')]
        print(f'   calibration: mean tau on the held-out videos (share of draws picking the best option '
              f'{opts[best_opt]})')
        for sname, ids in strategies.items():
            cells = []
            for k in KS:
                if k >= n - 2:
                    continue
                got, hit = [], []
                for _ in range(2000):
                    idx = rng.permutation(n)
                    c = ids[int(np.argmax(X[idx[:k]][:, ids].mean(0)))]
                    got.append(X[idx[k:], c].mean())
                    hit.append(c == best_opt)
                cells.append(f'k={k}: {np.mean(got):.4f} ({np.mean(hit):.0%})')
            print(f'   {sname:44s} ' + ' | '.join(cells), flush=True)
        print(f'   best option on all videos (oracle): {opts[best_opt]} {mean[best_opt]:.4f}')
        ref = 'ref: CTVSUM trained, visual'
        new = max((f'{f} [V] x UNQ' for f in FAMS), key=lambda r: R[r].mean())
        print(f'   {new} vs {ref}: {R[new].mean() - R[ref].mean():+.4f} '
              f'(better on {np.mean(R[new] > R[ref]):.2f}, p {wilcoxon(R[new] - R[ref]).pvalue:.3g})', flush=True)


if __name__ == '__main__':
    main()
