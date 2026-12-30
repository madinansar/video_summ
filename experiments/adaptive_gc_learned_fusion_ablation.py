"""Where does the per-frame fusion gain (model B of adaptive_gc_learned_fusion.py) come from? Ablations, same protocol.

  B             as in adaptive_gc_learned_fusion.py (temporal conv, zero padding: frames near the ends are detectable)
  B replicate   the same, conv with replicate padding (no edge signal)
  B no conv     alpha from each frame's own tokens only (no temporal context)
  A context     static (no dynamic weights) linear model on the 17 terms + their local mean over 9 frames + the
                deviation from it (51 inputs): temporal context without adaptation
  position      linear on position only: t/T, (t/T)^2, (t/T)^3, exp(-t/10), exp(-(T-1-t)/10)
  A + position  the 17 terms + the 5 position features
  A             the static learned exponents (reference)
Cross-fitted, 5 seeds x 5 splits; mean tau and per-video Wilcoxon vs A.

Usage: PYTHONPATH=. python experiments/adaptive_gc_learned_fusion_ablation.py [--names mosu] [--seeds 0 1 2 3 4] [--workers 5]
"""
import argparse
import json
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wilcoxon

import adaptive_gc_learned_fusion as LF
from adaptive_gc_grid import FEATS, norm01


def box(X, k=9):
    pad = np.pad(X, ((k // 2, k // 2), (0, 0)), mode='edge')
    c = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), pad]), 0)
    return (c[k:] - c[:-k]) / k


def position(T):
    t = np.arange(T, dtype=np.float32)
    r = t / max(T - 1, 1)
    return np.stack([r, r ** 2, r ** 3, np.exp(-t / 10), np.exp(-(T - 1 - t) / 10)], 1).astype(np.float32)


class Linear(nn.Module):
    def __init__(self, n, key):
        super().__init__()
        self.lin, self.key = nn.Linear(n, 1), key

    def forward(self, **inp):
        return self.lin(inp[self.key]).squeeze(-1)


class FrameFusionVar(LF.FrameFusion):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == 'replicate':
            self.conv = nn.Conv1d(16, 16, 9, padding=4, padding_mode='replicate')

    def forward(self, X, **_):
        s = torch.cat([self.score[m](X[:, sl]) for m, sl in enumerate(self.SL)], 1)
        tok = torch.stack([self.tok[m](X[:, sl]) + self.emb[m] for m, sl in enumerate(self.SL)], 0)
        if self.mode != 'noconv':
            tok = tok + self.conv(self.drop(tok).transpose(1, 2)).transpose(1, 2)
        att = (self.q(tok.mean(0)).unsqueeze(1) * self.k(tok.transpose(0, 1))).sum(-1) / 4.0
        return (att.softmax(-1) * s).sum(1)


def extend(v):
    X = v['inp']['X'].numpy()
    loc = box(X)
    v['inp']['Xc'] = torch.tensor(np.hstack([X, loc, X - loc]).astype(np.float32))
    P = position(len(X))
    v['inp']['P'] = torch.tensor(P)
    v['inp']['XP'] = torch.tensor(np.hstack([X, P]))
    return v


def task(args):
    seed, s = args
    torch.set_num_threads(1)
    from adaptive_gc_exp import make_cfg
    from adaptive_gc_mosu_exp import evaluate
    from datasets import DPLDatasetRand
    from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
    G = LF.G
    name, aud, cache, splits = G['name'], G['aud'], G['cache'], G['splits']
    (fv, _), (ft, _) = FEATS[name]
    hf = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
    gts = lambda k: hf[k[1:]]['gtscore'][...]
    test_keys = {'/' + k for k in splits[s]['test_keys']}
    pool = [extend(LF.item(name, k, cache[(fv, seed, j)][k], cache[(ft, seed, j)][k], aud[k], gts(k)))
            for j in range(5) if j != s for k in cache[(fv, seed, j)] if k not in test_keys]
    rng = np.random.default_rng(seed * 10 + s)
    vids = sorted({v['k'] for v in pool})
    val_keys = set(rng.choice(vids, max(2, int(0.15 * len(vids))), replace=False))
    train = [v for v in pool if v['k'] not in val_keys]
    val = [v for v in pool if v['k'] in val_keys]
    models = {'A': LF.fit(LF.StaticFusion(), train, val, 60, 2e-2, seed),
              'B': LF.fit(LF.FrameFusion(), train, val, 60, 3e-3, seed),
              'B replicate': LF.fit(FrameFusionVar('replicate'), train, val, 60, 3e-3, seed),
              'B no conv': LF.fit(FrameFusionVar('noconv'), train, val, 60, 3e-3, seed),
              'A context': LF.fit(Linear(51, 'Xc'), train, val, 60, 1e-2, seed),
              'position': LF.fit(Linear(5, 'P'), train, val, 60, 1e-2, seed),
              'A + position': LF.fit(Linear(22, 'XP'), train, val, 60, 1e-2, seed)}
    cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
    if name == 'mosu':
        ev_one = lambda k, sc: evaluate(hf[k[1:]], sc)[1]
        keys = sorted(test_keys)
    else:
        cfg = make_cfg(name, s, fv, 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()
        vmap = {v.name: v for v in DPLDatasetRand(cfg.data, 'test').test_data}
        keys = sorted(vmap)

        def ev_one(k, sc):
            ev.evaluate_scores(vmap[k], torch.tensor(sc))
            return ev.tau_list[-1]
    out = {}
    with torch.no_grad():
        for k in keys:
            v = extend(LF.item(name, k, cv[k], ct[k], aud[k], gts(k)))
            out[k] = {lb: ev_one(k, norm01(m(**v['inp']).numpy().astype(np.float64))) for lb, m in models.items()}
    return seed, s, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    from adaptive_gc_audio_fusion import audio_terms
    for name in args.names:
        aud = audio_terms(name)
        with h5py.File(f'data/interim/eccv16_dataset_{name}_{FEATS[name][0][0]}.h5', 'r') as f:
            vstats = {'/' + k: LF.video_token_stats(name, '/' + k) for k in f}
        allv = np.stack(list(vstats.values()))
        mu, sd = allv.mean(0), allv.std(0) + 1e-6
        vstats = {k: np.nan_to_num((v - mu) / sd) for k, v in vstats.items()}
        with Pool(args.workers, initializer=LF.init, initargs=(name, aud, vstats)) as pool:
            res = pool.map(task, [(sd_, s) for sd_ in args.seeds for s in range(5)])
        per_seed, pv = {}, {}
        for sd_, s, out in res:
            for k, r in out.items():
                for lb, t in r.items():
                    per_seed.setdefault(lb, {}).setdefault(sd_, []).append(t)
                    pv.setdefault(lb, {}).setdefault(k, []).append(t)
        print(f'\n== {name}: ablations of the per-frame fusion; mean tau over seeds (± std); Wilcoxon vs A', flush=True)
        pvm = {lb: {k: np.nanmean(x) for k, x in d.items()} for lb, d in pv.items()}
        for lb in per_seed:
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            line = f'   {lb:14s} tau {np.mean(m):.4f} ± {np.std(m):.4f}'
            if lb != 'A':
                d = np.array([pvm[lb][k] - pvm['A'][k] for k in pvm[lb]])
                d = d[~np.isnan(d)]
                line += f'   d {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.2g}'
            print(line, flush=True)


if __name__ == '__main__':
    main()
