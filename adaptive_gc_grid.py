"""Full grid of CTVSUM term recipes (untrained / trained LD and GC, soft flip, UNQ, text terms), honest selection and
per-video significance. Cached models of adaptive_gc_exp.py (5 seeds), no training here.

Visual recipe   LD {raw, trained} x GC {none, raw, raw-soft, trained, trained-soft} x UNQ {no, yes}       (20)
Text recipe     none, or LD {raw, trained} x GC {none, raw, trained} x UNQ {no, yes}                      (13)
raw = CTVSUM's untrained L*_align / L*_uniform on the pretrained features; trained = the refined model; UNQ only
exists trained; soft = soft spike flip of gc (visual wvar_cv, config thresh / temp). Fused score:
0.7 * norm01(visual) + 0.3 * norm01(text) (the weight fixed in the earlier experiments). 260 recipes per dataset.
Selection (labels are only used to choose among recipes, CTVSUM itself stays unsupervised):
  descriptive  best recipes by mean test tau (chosen on test: optimistic, for orientation only)
  nested       for split s, the recipe with the best mean tau on held-out videos (test videos of the other splits not
               in split s, scored by models that did not train on them), reported on split s
  universal    one recipe for every dataset, chosen on the other two datasets (mean tau relative to trained CTVSUM),
               reported on the held-out dataset (leave one dataset out)
Significance: per-video tau (mean over seeds and the splits a video is tested in), two-sided Wilcoxon signed-rank test
against trained CTVSUM (visual), trained CTVSUM + text (full) and untrained LD alone, for the pre-specified hybrid, nested and universal.

Usage: python adaptive_gc_grid.py [--names tvsum summe mosu] [--seeds 0 1 2 3 4] [--workers 5]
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

FEATS = {'tvsum': (('google_pool5', 1024), ('cap-mpnet-qwen', 768)),
         'summe': (('google_pool5', 1024), ('cap-mpnet-qwen', 768)),
         'mosu': (('clip', 768), ('roberta', 768))}
V_GRID = list(itertools.product(['raw', 'trained'], ['none', 'raw', 'raw-soft', 'trained', 'trained-soft'], [0, 1]))
T_GRID = [None] + list(itertools.product(['raw', 'trained'], ['none', 'raw', 'trained'], [0, 1]))
RECIPES = [(v, t) for v in V_GRID for t in T_GRID]
W_FUSE = 0.7
CTVSUM = (('trained', 'trained', 1), None)
CTVSUM_TEXT = (('trained', 'trained', 1), ('trained', 'trained', 1))
HYBRID = (('raw', 'raw', 1), ('trained', 'trained', 1))               # pre-specified hybrid + text
RAW_LD = (('raw', 'none', 0), None)                                   # CTVSUM's untrained L*_align alone (paper)
G = {}


def label(rc):
    (ld, gc, unq), t = rc
    vis = f'{ld} LD' + ('' if gc == 'none' else f' * {gc} GC') + (' * UNQ' if unq else '')
    if t is None:
        return vis
    tld, tgc, tunq = t
    return vis + ' | text ' + f'{tld} LD' + ('' if tgc == 'none' else f' * {tgc} GC') + (' * UNQ' if tunq else '')


def n_(c, k):
    return np.nan_to_num(np.asarray(c[k], dtype=np.float64))


def norm01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def terms(c, ld, gc, unq, w):
    s = n_(c, 'laln_raw' if ld == 'raw' else 'laln')
    if gc != 'none':
        g = n_(c, 'lunif_raw' if gc.startswith('raw') else 'lunif')
        s = s * ((w * g + (1 - w) * (1 - g)) if gc.endswith('soft') else g)
    return s * n_(c, 'unq') if unq else s


def init(name):
    G['name'] = name
    G['cache'] = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))


def task(args):
    """all recipes on the test videos of one (seed, split) -> {video: array (recipes, 3)}."""
    seed, s, w_soft = args
    from adaptive_gc_exp import make_cfg
    from adaptive_gc_mosu_exp import evaluate
    from datasets import DPLDatasetRand
    from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
    name = G['name']
    (fv, dv), (ft, dt) = FEATS[name]
    cv, ct = G['cache'][(fv, seed, s)], G['cache'][(ft, seed, s)]
    out = {}
    if name == 'mosu':
        f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
        splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
        items = [('/' + k, f[k]) for k in splits[s]['test_keys']]
        ev_one = evaluate
    else:
        cfg = make_cfg(name, s, fv, 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()
        items = [(v.name, v) for v in DPLDatasetRand(cfg.data, 'test').test_data]

        def ev_one(v, score):
            ev.evaluate_scores(v, torch.tensor(score))
            return ev.fms[-1], ev.tau_list[-1], ev.r_list[-1]
    for k, v in items:
        w = w_soft[k]
        vis = {vr: norm01(terms(cv[k], *vr, w)) for vr in V_GRID}
        txt = {tr: norm01(terms(ct[k], *tr, 1.0)) for tr in T_GRID if tr is not None}
        res = []
        for vr, tr in RECIPES:
            score = vis[vr] if tr is None else W_FUSE * vis[vr] + (1 - W_FUSE) * txt[tr]
            res.append(ev_one(v, score))
        out[k] = np.array(res, dtype=np.float64)
    return seed, s, out


def per_video(entries, choose):
    """entries: {(seed, split): {video: array}}; choose(seed, split) -> recipe index; -> {video: (F1, tau)} averaged."""
    acc = {}
    for (seed, s), vids in entries.items():
        i = choose(seed, s)
        for k, arr in vids.items():
            acc.setdefault(k, []).append(arr[i, :2])
    return {k: np.nanmean(v, axis=0) for k, v in acc.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    from adaptive_gc_exp import make_cfg
    from lit_models.lit_aln_uni_adaptive import gc_weight
    from video_stats import video_stats

    data, summary = {}, {}
    for name in args.names:
        path = f'text_exp_logs/adaptive_gc_grid_{name}.pkl'
        if os.path.exists(path):
            data[name] = pickle.load(open(path, 'rb'))
        else:
            (fv, dv), _ = FEATS[name]
            f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
            gc_cfg = dict(make_cfg(name, 0, fv, 'soft', d_inp=dv).adaptive_gc)
            w_soft = {'/' + k: gc_weight(video_stats(f[k]['features'][...]), gc_cfg) for k in f}
            with Pool(args.workers, initializer=init, initargs=(name,)) as pool:
                res = pool.map(task, [(sd, s, w_soft) for sd in args.seeds for s in range(5)])
            data[name] = {(sd, s): out for sd, s, out in res}
            pickle.dump(data[name], open(path, 'wb'))
        print(f'{name}: {len(RECIPES)} recipes evaluated', flush=True)

    idx = {rc: i for i, rc in enumerate(RECIPES)}
    for name in args.names:
        entries = data[name]
        splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
        seeds = sorted({sd for sd, _ in entries})
        mean_tau = np.nanmean([arr[:, 1] for vids in entries.values() for arr in vids.values()], axis=0)
        summary[name] = mean_tau

        def seed_stats(choose):
            per_seed = [np.nanmean([vids[k][choose(sd, s), :2] for (sd, s), vids in entries.items() if sd == seed
                                    for k in vids], axis=0) for seed in seeds]
            return np.mean(per_seed, axis=0), np.std(per_seed, axis=0)

        print(f'\n== {name}: seeds {seeds}; mean tau over seeds x splits x test videos')
        print('-- descriptive top 10 (chosen on test, optimistic)')
        for i in np.argsort(-mean_tau)[:10]:
            (m, sd) = seed_stats(lambda a, b, i=i: i)
            print(f'   tau {m[1]:.4f} ± {sd[1]:.4f}  F1 {m[0]:.2%}   {label(RECIPES[i])}')

        def nested_choice(seed, s):
            test = set(splits[s]['test_keys'])
            val = []
            for j in range(5):
                if j != s:
                    for k in splits[j]['test_keys']:
                        if k not in test:
                            val.append(entries[(seed, j)]['/' + k][:, 1])
            return int(np.nanargmax(np.nanmean(val, axis=0)))
        picks = {(sd, s): nested_choice(sd, s) for sd, s in entries}
        rows = {'untrained LD alone (paper L*)': lambda a, b: idx[RAW_LD],
                'trained CTVSUM (visual)': lambda a, b: idx[CTVSUM],
                'trained CTVSUM + text': lambda a, b: idx[CTVSUM_TEXT],
                'hybrid + text (pre-specified)': lambda a, b: idx[HYBRID],
                'nested selection (honest)': lambda a, b: picks[(a, b)]}
        print('-- references and honest selection')
        for lb, ch in rows.items():
            m, sd = seed_stats(ch)
            print(f'   {lb:32s} tau {m[1]:.4f} ± {sd[1]:.4f}  F1 {m[0]:.2%}')
        common = np.unique([picks[k] for k in picks], return_counts=True)
        print('   nested picks: ' + '; '.join(f'{c}x {label(RECIPES[i])}' for i, c in
                                             sorted(zip(*common), key=lambda x: -x[1])[:4]))

        base = per_video(entries, lambda a, b: idx[CTVSUM])
        base_t = per_video(entries, lambda a, b: idx[CTVSUM_TEXT])
        base_r = per_video(entries, lambda a, b: idx[RAW_LD])
        print('-- per-video Wilcoxon (two-sided), tau averaged over seeds and splits per video')
        for lb, ch in list(rows.items())[3:]:
            pv = per_video(entries, ch)
            for ref_lb, ref in [('CTVSUM', base), ('CTVSUM + text', base_t), ('untrained LD', base_r)]:
                ks = sorted(set(pv) & set(ref))
                d = np.array([pv[k][1] - ref[k][1] for k in ks])
                d = d[~np.isnan(d)]
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                print(f'   {lb:32s} vs {ref_lb:14s} n={len(d):4d}  mean dtau {d.mean():+.4f}  better on '
                      f'{np.mean(d > 0):.2f}  p {p:.3g}')
        G[name] = entries

    if len(args.names) == 3:
        print('\n== universal recipe: chosen on the other two datasets (mean tau / trained CTVSUM tau), tested on '
              'the held-out one')
        rel = {n: summary[n] / summary[n][idx[CTVSUM]] for n in args.names}
        for held in args.names:
            others = [n for n in args.names if n != held]
            i = int(np.nanargmax(np.mean([rel[n] for n in others], axis=0)))
            entries = G[held]
            pv, base = per_video(entries, lambda a, b: i), per_video(entries, lambda a, b: idx[CTVSUM])
            ks = sorted(set(pv) & set(base))
            d = np.array([pv[k][1] - base[k][1] for k in ks])
            d = d[~np.isnan(d)]
            print(f'   {held:6s} tau {summary[held][i]:.4f} (trained CTVSUM {summary[held][idx[CTVSUM]]:.4f}, '
                  f'Wilcoxon p {wilcoxon(d).pvalue:.3g})   recipe: {label(RECIPES[i])}')
        i = int(np.nanargmax(np.mean([rel[n] for n in args.names], axis=0)))
        print(f'   best on all three (descriptive): {label(RECIPES[i])} -> ' +
              ', '.join(f'{n} {summary[n][i]:.4f}' for n in args.names))


if __name__ == '__main__':
    main()
