"""Rows read from the 5-seed grid caches (adaptive_gc_grid_{name}.pkl + adaptive_gc_grid_audio_{name}.pkl), which store
(F1, tau, rho) per recipe, video and (seed, split) model. Nested selection reproduced exactly as in
adaptive_gc_grid_audio.py. Aggregation as the grid scripts: per seed the mean over all test entries, mean ± std over
seeds (equal split sizes -> same as mean of split means). No mAP: these caches do not store scores.
Audio weights (as in the grid): visual + audio 0.8 / 0.2; visual + text + audio 0.6 / 0.2 / 0.2.
"""
import json
import pickle

import numpy as np

from adaptive_gc_grid import CTVSUM, CTVSUM_TEXT, HYBRID, RAW_LD, RECIPES

A_GRID = [None, 'LD', 'GC', 'LD*GC']
ALL = [(v, t, a) for a in A_GRID for (v, t) in RECIPES]
IDX = {rc: i for i, rc in enumerate(ALL)}


def grid_rows(name):
    old = pickle.load(open(f'text_exp_logs/adaptive_gc_grid_{name}.pkl', 'rb'))
    new = pickle.load(open(f'text_exp_logs/adaptive_gc_grid_audio_{name}.pkl', 'rb'))
    E = {key: {k: np.concatenate([old[key][k], new[key][k]]) for k in new[key]} for key in new}
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    seeds = sorted({sd for sd, _ in E})

    def nested(seed, s, n_rec):
        test = set(splits[s]['test_keys'])
        val = [E[(seed, j)]['/' + k][:n_rec, 1] for j in range(5) if j != s
               for k in splits[j]['test_keys'] if k not in test]
        return int(np.nanargmax(np.nanmean(val, axis=0)))
    p0 = {(sd, s): nested(sd, s, len(RECIPES)) for sd, s in E}
    pa = {(sd, s): nested(sd, s, len(ALL)) for sd, s in E}

    def stats(choose):
        per_seed = np.array([np.nanmean([vids[k][choose(sd, s)] for (sd, s), vids in E.items() if sd == seed
                                         for k in vids], axis=0) for seed in seeds])
        pv = {}
        for (sd, s), vids in E.items():
            for k, arr in vids.items():
                pv.setdefault(k, []).append(arr[choose(sd, s)])
        return per_seed.mean(0), per_seed.std(0), {k: np.nanmean(v, 0) for k, v in pv.items()}

    fixed = lambda rc: (lambda a, b, i=IDX[rc]: i)
    rows = {
        'grid: nested selection, no audio (260 recipes)': ('positive', lambda a, b: p0[(a, b)]),
        'grid: nested selection, with audio (1040 recipes)': ('positive', lambda a, b: pa[(a, b)]),
        'grid: trained CTVSUM + audio LD': ('positive' if name == 'summe' else 'negative', fixed((*CTVSUM, 'LD'))),
        'grid: trained CTVSUM + audio GC': ('positive' if name == 'mosu' else 'negative', fixed((*CTVSUM, 'GC'))),
        'grid: hybrid + text + audio LD': ('positive' if name == 'summe' else 'negative', fixed((*HYBRID, 'LD'))),
        'grid: hybrid + text + audio GC': ('positive' if name == 'mosu' else 'negative', fixed((*HYBRID, 'GC'))),
        'grid: untrained LD + audio LD*GC': ('positive' if name == 'summe' else 'negative', fixed((*RAW_LD, 'LD*GC'))),
        'grid check: trained CTVSUM (visual)': ('check', fixed((*CTVSUM, None))),
        'grid check: hybrid + text': ('check', fixed((*HYBRID, None))),
    }
    out = {}
    for lb, (grp, ch) in rows.items():
        m, sd, pv = stats(ch)
        out[lb] = {'group': grp, 'mean': m, 'std': sd, 'pv': pv}
    return out


if __name__ == '__main__':
    for name in ('tvsum', 'summe', 'mosu'):
        print(f'\n== {name}')
        for lb, r in grid_rows(name).items():
            m, sd = r['mean'], r['std']
            print(f'   {lb:52s} F1 {m[0]:.2%}  tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f}')
