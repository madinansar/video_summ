"""The 5-seed recipe grid (adaptive_gc_grid.py) extended with an audio term; honest selection and significance.

Recipe = visual x text x audio. Visual / text as in adaptive_gc_grid.py (260 combinations); audio, untrained
(CTVSUM's L*_align / L*_uniform on the audio features, see adaptive_gc_audio_fusion.py): none, LD, GC, LD * GC.
Audio weight fixed at 0.2:  no text  0.8 V + 0.2 A        with text  0.6 V + 0.2 T + 0.2 A
(without audio: V, or 0.7 V + 0.3 T as before; videos without audio fall back to the recipe without audio).
1040 recipes per dataset; the 260 without audio are read from the existing grid cache, the 780 with audio are
evaluated here and cached in text_exp_logs/adaptive_gc_grid_audio_{name}.pkl.
Outputs per dataset: descriptive top 10; references; nested selection over all 1040 recipes and over the 260 without
audio (same procedure, so their difference is what audio adds); per-video Wilcoxon; with all three datasets the
universal recipe (leave one dataset out).

Usage: PYTHONPATH=. python experiments/adaptive_gc_grid_audio.py [--names tvsum summe mosu] [--seeds 0 1 2 3 4] [--workers 5]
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

from adaptive_gc_grid import (CTVSUM, CTVSUM_TEXT, FEATS, HYBRID, RAW_LD, RECIPES, T_GRID, V_GRID, label, norm01,
                              per_video, terms)

A_GRID = [None, 'LD', 'GC', 'LD*GC']
ALL = [(v, t, a) for a in A_GRID for (v, t) in RECIPES]          # first 260 = the old grid, same order
G = {}


def alabel(rc):
    v, t, a = rc
    return label((v, t)) + ('' if a is None else f' | audio {a}')


def init(name, aud):
    G['name'], G['aud'] = name, aud
    G['cache'] = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))


def task(args):
    seed, s = args
    from adaptive_gc_exp import make_cfg
    from adaptive_gc_mosu_exp import evaluate
    from datasets import DPLDatasetRand
    from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
    name, aud = G['name'], G['aud']
    (fv, _), (ft, _) = FEATS[name]
    cv, ct = G['cache'][(fv, seed, s)], G['cache'][(ft, seed, s)]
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
    out = {}
    for k, v in items:
        w = W_SOFT[name][k]
        vis = {vr: norm01(terms(cv[k], *vr, w)) for vr in V_GRID}
        txt = {tr: norm01(terms(ct[k], *tr, 1.0)) for tr in T_GRID if tr is not None}
        a = aud[k]
        res = []
        for an in A_GRID[1:]:
            A = None if a is None else norm01(a[an])
            for vr, tr in RECIPES:
                if A is None:
                    score = vis[vr] if tr is None else 0.7 * vis[vr] + 0.3 * txt[tr]
                elif tr is None:
                    score = 0.8 * vis[vr] + 0.2 * A
                else:
                    score = 0.6 * vis[vr] + 0.2 * txt[tr] + 0.2 * A
                res.append(ev_one(v, score))
        out[k] = np.array(res, dtype=np.float64)
    return seed, s, out


W_SOFT = {}


def soft_weights(name):
    from adaptive_gc_exp import make_cfg
    from lit_models.lit_aln_uni_adaptive import gc_weight
    from video_stats import video_stats
    (fv, dv), _ = FEATS[name]
    f = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
    gc_cfg = dict(make_cfg(name, 0, fv, 'soft', d_inp=dv).adaptive_gc)
    return {'/' + k: gc_weight(video_stats(f[k]['features'][...]), gc_cfg) for k in f}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    from adaptive_gc_audio_fusion import audio_terms

    data, summary = {}, {}
    for name in args.names:
        W_SOFT[name] = soft_weights(name)
        old = pickle.load(open(f'text_exp_logs/adaptive_gc_grid_{name}.pkl', 'rb'))
        path = f'text_exp_logs/adaptive_gc_grid_audio_{name}.pkl'
        if os.path.exists(path):
            new = pickle.load(open(path, 'rb'))
        else:
            aud = audio_terms(name)
            with Pool(args.workers, initializer=init_all, initargs=(name, aud, W_SOFT[name])) as pool:
                res = pool.map(task, [(sd, s) for sd in args.seeds for s in range(5)])
            new = {(sd, s): out for sd, s, out in res}
            pickle.dump(new, open(path, 'wb'))
        data[name] = {key: {k: np.concatenate([old[key][k], new[key][k]]) for k in new[key]} for key in new}
        print(f'{name}: {len(ALL)} recipes', flush=True)

    idx = {rc: i for i, rc in enumerate(ALL)}
    ref = {'untrained LD alone (paper L*)': (*RAW_LD, None), 'trained CTVSUM (visual)': (*CTVSUM, None),
           'trained CTVSUM + text': (*CTVSUM_TEXT, None), 'hybrid + text': (*HYBRID, None),
           'hybrid + text + audio GC (MoSu post hoc)': (*HYBRID, 'GC')}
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

        def nested(seed, s, n_rec):
            test = set(splits[s]['test_keys'])
            val = [entries[(seed, j)]['/' + k][:n_rec, 1] for j in range(5) if j != s
                   for k in splits[j]['test_keys'] if k not in test]
            return int(np.nanargmax(np.nanmean(val, axis=0)))
        pick_a = {(sd, s): nested(sd, s, len(ALL)) for sd, s in entries}
        pick_0 = {(sd, s): nested(sd, s, len(RECIPES)) for sd, s in entries}

        print(f'\n== {name}: seeds {seeds}; mean tau over seeds x splits x test videos')
        print('-- descriptive top 10 (chosen on test, optimistic)')
        for i in np.argsort(-mean_tau)[:10]:
            m, sd = seed_stats(lambda a, b, i=i: i)
            print(f'   tau {m[1]:.4f} ± {sd[1]:.4f}  F1 {m[0]:.2%}   {alabel(ALL[i])}')
        rows = {lb: (lambda a, b, i=idx[rc]: i) for lb, rc in ref.items()}
        rows['nested, no audio (260)'] = lambda a, b: pick_0[(a, b)]
        rows['nested, with audio (1040)'] = lambda a, b: pick_a[(a, b)]
        print('-- references and honest selection')
        for lb, ch in rows.items():
            m, sd = seed_stats(ch)
            print(f'   {lb:42s} tau {m[1]:.4f} ± {sd[1]:.4f}  F1 {m[0]:.2%}')
        common = np.unique([pick_a[k] for k in pick_a], return_counts=True)
        print('   nested (with audio) picks: ' + '; '.join(
            f'{c}x {alabel(ALL[i])}' for i, c in sorted(zip(*common), key=lambda x: -x[1])[:4]))
        print('   audio term in the nested picks: ' + ', '.join(
            f'{a}: {sum(ALL[pick_a[k]][2] == a for k in pick_a)}' for a in A_GRID))
        print('-- per-video Wilcoxon (two-sided), tau averaged over seeds and splits per video')
        pv = {lb: per_video(entries, ch) for lb, ch in rows.items()}
        for lb, rlb in [('nested, with audio (1040)', 'nested, no audio (260)'),
                        ('nested, with audio (1040)', 'trained CTVSUM (visual)'),
                        ('nested, with audio (1040)', 'trained CTVSUM + text'),
                        ('nested, with audio (1040)', 'untrained LD alone (paper L*)'),
                        ('hybrid + text + audio GC (MoSu post hoc)', 'hybrid + text')]:
            ks = sorted(set(pv[lb]) & set(pv[rlb]))
            d = np.array([pv[lb][k][1] - pv[rlb][k][1] for k in ks])
            d = d[~np.isnan(d)]
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            print(f'   {lb:40s} vs {rlb:30s} n={len(d):4d}  dtau {d.mean():+.4f}  better on {np.mean(d > 0):.2f}  '
                  f'p {p:.3g}', flush=True)
        G[name] = entries

    if len(args.names) == 3:
        print('\n== universal recipe: chosen on the other two datasets (tau relative to trained CTVSUM), '
              'tested on the held-out one')
        rel = {n: summary[n] / summary[n][idx[(*CTVSUM, None)]] for n in args.names}
        for held in args.names:
            i = int(np.nanargmax(np.mean([rel[n] for n in args.names if n != held], axis=0)))
            pv_, base = per_video(G[held], lambda a, b: i), per_video(G[held], lambda a, b: idx[(*CTVSUM, None)])
            ks = sorted(set(pv_) & set(base))
            d = np.array([pv_[k][1] - base[k][1] for k in ks])
            d = d[~np.isnan(d)]
            print(f'   {held:6s} tau {summary[held][i]:.4f} (trained CTVSUM {summary[held][idx[(*CTVSUM, None)]]:.4f}, '
                  f'p {wilcoxon(d).pvalue:.3g})   recipe: {alabel(ALL[i])}')
        i = int(np.nanargmax(np.mean([rel[n] for n in args.names], axis=0)))
        print(f'   best on all three (descriptive): {alabel(ALL[i])} -> ' +
              ', '.join(f'{n} {summary[n][i]:.4f}' for n in args.names))


def init_all(name, aud, w_soft):
    init(name, aud)
    W_SOFT[name] = w_soft


if __name__ == '__main__':
    main()
