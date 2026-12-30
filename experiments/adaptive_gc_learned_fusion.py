"""Supervised fusion on top of the frozen, unsupervised CTVSUM terms: static vs per-frame vs per-video adaptation.

Only the fusion is learned (from gtscore); the visual / text / audio terms stay the cached unsupervised ones.
Per-frame terms, each in [0, 1], used as log(0.05 + x) so a linear layer learns exponents:
  visual  untrained LD, untrained GC, 1 - untrained GC, trained LD, trained GC, 1 - trained GC, UNQ
  text    the same 7 (trained text model)          audio  LD, GC, 1 - GC (untrained; missing audio -> 0.5)
Models
  A  static     score = sum_i w_i log term_i (17 weights per dataset: learned exponents)
  B  per frame  TripleSumm-style: per-modality score s_m = w_m . log terms_m; per-modality tokens (linear + modality
                embedding + a temporal conv shared by the streams, kernel 9); the mean token queries the 3 modality
                tokens -> alpha_t over {visual, text, audio}; score_t = sum_m alpha_t,m s_m,t
  C  per video  attention over K = 10 recipes (fixed score curves, list below): a video token from video statistics of
                the three feature streams queries recipe tokens (recipe embedding + summary of the recipe's curve on
                this video: std, top-15% contrast, mean correlation with the other recipes) -> beta over recipes;
                score = sum_k beta_k recipe_k
Cross-fitting (no CTVSUM retraining): for test split s the fusion is trained on the test videos of the other splits
that are not in split s (scored by CTVSUM models that never trained on them), 15% of them held out for early
stopping; evaluated on split s. Loss: pairwise logistic ranking loss on frames per video. 5 seeds x 5 splits.
References on the same test videos: fixed hybrid + text, and the nested selection of the audio grid
(adaptive_gc_grid_audio.py). Per-video Wilcoxon: A vs nested, B vs A, C vs A.

Usage: PYTHONPATH=. python experiments/adaptive_gc_learned_fusion.py [--names tvsum summe mosu] [--seeds 0 1 2 3 4] [--workers 5]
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

from adaptive_gc_grid import FEATS, HYBRID, n_, norm01, terms

EPS = 0.05
RECIPE_LIST = [  # (visual, text or None, audio or None)
    (('trained', 'trained', 1), None, None),          # CTVSUM
    (('raw', 'none', 0), None, None),                 # untrained LD
    (('raw', 'raw', 0), None, None),
    (('raw', 'trained', 1), None, None),
    (('raw', 'raw', 1), None, None),                  # hybrid visual
    (('trained', 'trained', 1), ('trained', 'trained', 1), None),
    (('raw', 'raw', 1), ('trained', 'trained', 1), None),   # hybrid + text
    (('raw', 'raw', 0), ('trained', 'trained', 0), None),
    (('raw', 'raw', 1), ('trained', 'trained', 1), 'GC'),
    (('raw', 'raw', 1), ('trained', 'trained', 1), 'LD*GC')]
AUDIO = {'tvsum': '../vidsum/data/features/tvsum/audio_pann.h5', 'summe': '../vidsum/data/features/summe/audio_pann.h5',
         'mosu': 'data/interim/eccv16_dataset_mosu_ast.h5'}
G = {}


# ---------------------------------------------------------------- data
def term_matrix(cv, ct, a):
    def mod(c):
        lr, gr, lt, gt, u = (n_(c, x) for x in ('laln_raw', 'lunif_raw', 'laln', 'lunif', 'unq'))
        return [lr, gr, 1 - gr, lt, gt, 1 - gt, u]
    T = len(n_(cv, 'laln'))
    au = [np.full(T, 0.5)] * 3 if a is None else [a['LD'], a['GC'], 1 - a['GC']]
    return np.nan_to_num(np.log(EPS + np.stack(mod(cv) + mod(ct) + au, 1))).astype(np.float32)  # (T, 17)


def recipe_curves(cv, ct, a):
    out = []
    for vr, tr, an in RECIPE_LIST:
        V = norm01(terms(cv, *vr, 1.0))
        if tr is None and an is None:
            s = V
        else:
            T = norm01(terms(ct, *tr, 1.0))
            s = 0.7 * V + 0.3 * T if (an is None or a is None) else 0.6 * V + 0.2 * T + 0.2 * norm01(a[an])
        out.append(norm01(s))
    return np.stack(out).astype(np.float32)                                            # (K, T)


def recipe_summary(R):
    q = np.quantile(R, 0.85, axis=1, keepdims=True)
    top = np.array([r[r >= qq].mean() - r[r < qq].mean() if (r < qq).any() else 0 for r, qq in zip(R, q[:, 0])])
    C = np.nan_to_num(np.corrcoef(R))
    return np.stack([R.std(1), top, (C.sum(1) - 1) / (len(R) - 1)], 1).astype(np.float32)   # (K, 3)


def video_token_stats(name, k):
    from video_stats import video_stats
    (fv, _), (ft, _) = FEATS[name]
    out = []
    for path in (f'data/interim/eccv16_dataset_{name}_{fv}.h5', f'data/interim/eccv16_dataset_{name}_{ft}.h5',
                 AUDIO[name]):
        with h5py.File(path, 'r') as f:
            x = f[k[1:]]['features'][...]
        st = video_stats(x)
        out += [st[s] for s in ('dist_mean', 'dist_var', 'dist_kurt', 'top10', 'wvar_cv')]
    return np.nan_to_num(np.array(out + [np.log(len(x))], dtype=np.float32))           # (16,)


# ---------------------------------------------------------------- models
class StaticFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(17))
        with torch.no_grad():                    # start at the hybrid + text (+ audio GC) exponents
            self.w[[0, 1, 6]] = 0.6
            self.w[[10, 11, 13]] = 0.2
            self.w[15] = 0.2

    def forward(self, X, **_):
        return X @ self.w


class FrameFusion(nn.Module):
    SL = [slice(0, 7), slice(7, 14), slice(14, 17)]

    def __init__(self, d=16):
        super().__init__()
        self.score = nn.ModuleList([nn.Linear(7, 1), nn.Linear(7, 1), nn.Linear(3, 1)])
        self.tok = nn.ModuleList([nn.Linear(7, d), nn.Linear(7, d), nn.Linear(3, d)])
        self.emb = nn.Parameter(torch.randn(3, d) * 0.1)
        self.conv = nn.Conv1d(d, d, 9, padding=4)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.drop = nn.Dropout(0.1)

    def forward(self, X, return_alpha=False, **_):
        s = torch.cat([self.score[m](X[:, sl]) for m, sl in enumerate(self.SL)], 1)              # (T, 3)
        tok = torch.stack([self.tok[m](X[:, sl]) + self.emb[m] for m, sl in enumerate(self.SL)], 0)  # (3, T, d)
        tok = tok + self.conv(self.drop(tok).transpose(1, 2)).transpose(1, 2)
        att = (self.q(tok.mean(0)).unsqueeze(1) * self.k(tok.transpose(0, 1))).sum(-1) / 4.0    # (T, 3)
        alpha = att.softmax(-1)
        out = (alpha * s).sum(1)
        return (out, alpha) if return_alpha else out


class VideoRecipeFusion(nn.Module):
    def __init__(self, K=len(RECIPE_LIST), d=16):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(16, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d))
        self.r = nn.Linear(3, d)
        self.emb = nn.Parameter(torch.randn(K, d) * 0.1)
        self.prior = nn.Parameter(torch.zeros(K))

    def forward(self, X, R=None, Rs=None, vt=None, return_beta=False, **_):
        q = self.v(vt)                                                   # (d,)
        k = self.r(Rs) + self.emb                                        # (K, d)
        beta = ((k @ q) / 4.0 + self.prior).softmax(0)
        out = beta @ R
        return (out, beta) if return_beta else out


def rank_loss(s, g, n_pairs=512):
    T = len(g)
    i, j = torch.randint(0, T, (n_pairs,)), torch.randint(0, T, (n_pairs,))
    d = g[i] - g[j]
    keep = d.abs() > 1e-3
    if keep.sum() == 0:
        return s.sum() * 0
    return nn.functional.softplus(-(s[i] - s[j])[keep] * d[keep].sign()).mean()


def fit(model, train, val, epochs, lr, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        for b in np.random.default_rng(seed + ep).permutation(len(train)):
            v = train[b]
            loss = rank_loss(model(**v['inp']), v['g'])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([rank_loss(model(**v['inp']), v['g'], 2048).item() for v in val])
        if best_state is None or vl < best - 1e-4:
            best, best_state, bad = vl, {k: x.clone() for k, x in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(best_state)
    return model.eval()


# ---------------------------------------------------------------- one (seed, split)
def init(name, aud, vstats):
    G.update(name=name, aud=aud, vstats=vstats,
             cache=pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb')),
             splits=json.load(open(f'data/interim/splits/{name}_splits.json')))


def item(name, k, cv, ct, a, gt):
    X = term_matrix(cv, ct, a)
    R = recipe_curves(cv, ct, a)
    inp = {'X': torch.tensor(X), 'R': torch.tensor(R), 'Rs': torch.tensor(recipe_summary(R)),
           'vt': torch.tensor(G['vstats'][k])}
    return {'k': k, 'inp': inp, 'g': torch.tensor(gt, dtype=torch.float32)}


def task(args):
    seed, s = args
    torch.set_num_threads(1)
    from adaptive_gc_exp import make_cfg
    from adaptive_gc_mosu_exp import evaluate
    from datasets import DPLDatasetRand
    from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
    name, aud, cache, splits = G['name'], G['aud'], G['cache'], G['splits']
    (fv, _), (ft, _) = FEATS[name]
    hf = h5py.File(f'data/interim/eccv16_dataset_{name}_{fv}.h5', 'r')
    gts = lambda k: hf[k[1:]]['gtscore'][...]
    test_keys = {'/' + k for k in splits[s]['test_keys']}
    pool = []
    for j in range(5):
        if j == s:
            continue
        cv, ct = cache[(fv, seed, j)], cache[(ft, seed, j)]
        for k in cv:
            if k not in test_keys:
                pool.append(item(name, k, cv[k], ct[k], aud[k], gts(k)))
    rng = np.random.default_rng(seed * 10 + s)
    vids = sorted({v['k'] for v in pool})
    val_keys = set(rng.choice(vids, max(2, int(0.15 * len(vids))), replace=False))
    train = [v for v in pool if v['k'] not in val_keys]
    val = [v for v in pool if v['k'] in val_keys]
    models = {'A static (learned exponents)': fit(StaticFusion(), train, val, 60, 2e-2, seed),
              'B per-frame modality attention': fit(FrameFusion(), train, val, 60, 3e-3, seed),
              'C per-video recipe attention': fit(VideoRecipeFusion(), train, val, 60, 3e-3, seed)}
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
    out, extras = {}, {'alpha': [], 'beta': [], 'w': models['A static (learned exponents)'].w.detach().numpy()}
    with torch.no_grad():
        for k in keys:
            v = item(name, k, cv[k], ct[k], aud[k], gts(k))
            res = {lb: ev_one(k, norm01(m(**v['inp']).numpy().astype(np.float64))) for lb, m in models.items()}
            hyb = 0.7 * norm01(terms(cv[k], *HYBRID[0], 1.0)) + 0.3 * norm01(terms(ct[k], *HYBRID[1], 1.0))
            res['fixed hybrid + text'] = ev_one(k, hyb)
            out[k] = res
            extras['alpha'].append(models['B per-frame modality attention'](**v['inp'], return_alpha=True)[1].mean(0).numpy())
            extras['beta'].append(models['C per-video recipe attention'](**v['inp'], return_beta=True)[1].numpy())
    return seed, s, out, extras


# ---------------------------------------------------------------- main
def nested_per_video(name):
    """per (seed, split, video) tau of the audio grid's nested selection (adaptive_gc_grid_audio.py)."""
    old = pickle.load(open(f'text_exp_logs/adaptive_gc_grid_{name}.pkl', 'rb'))
    new = pickle.load(open(f'text_exp_logs/adaptive_gc_grid_audio_{name}.pkl', 'rb'))
    ent = {key: {k: np.concatenate([old[key][k], new[key][k]]) for k in new[key]} for key in new}
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    out = {}
    for (sd, s), vids in ent.items():
        test = set(splits[s]['test_keys'])
        val = [ent[(sd, j)]['/' + k][:, 1] for j in range(5) if j != s for k in splits[j]['test_keys'] if k not in test]
        i = int(np.nanargmax(np.nanmean(val, axis=0)))
        for k, arr in vids.items():
            out[(sd, s, k)] = arr[i, 1]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    from adaptive_gc_audio_fusion import audio_terms
    names_term = ['vis LDr', 'vis GCr', 'vis 1-GCr', 'vis LDt', 'vis GCt', 'vis 1-GCt', 'vis UNQ',
                  'txt LDr', 'txt GCr', 'txt 1-GCr', 'txt LDt', 'txt GCt', 'txt 1-GCt', 'txt UNQ',
                  'aud LD', 'aud GC', 'aud 1-GC']
    for name in args.names:
        aud = audio_terms(name)
        with h5py.File(f'data/interim/eccv16_dataset_{name}_{FEATS[name][0][0]}.h5', 'r') as f:
            vstats = {'/' + k: video_token_stats(name, '/' + k) for k in f}
        allv = np.stack(list(vstats.values()))
        mu, sd = allv.mean(0), allv.std(0) + 1e-6
        vstats = {k: np.nan_to_num((v - mu) / sd) for k, v in vstats.items()}   # standardised (label-free)
        with Pool(args.workers, initializer=init, initargs=(name, aud, vstats)) as pool:
            res = pool.map(task, [(sd_, s) for sd_ in args.seeds for s in range(5)])
        pickle.dump(res, open(f'text_exp_logs/adaptive_gc_learned_fusion_{name}.pkl', 'wb'))
        nested = nested_per_video(name)
        rows = {}
        for sd_, s, out, _ in res:
            for k, r in out.items():
                r = dict(r, **{'nested selection (audio grid)': nested[(sd_, s, k)]})
                for lb, t in r.items():
                    rows.setdefault(lb, {}).setdefault(sd_, []).append(t)
                    rows.setdefault('__pv_' + lb, {}).setdefault(k, []).append(t)
        print(f'\n== {name}: supervised fusion on frozen unsupervised terms; mean tau over seeds (± std)', flush=True)
        labels = ['fixed hybrid + text', 'nested selection (audio grid)', 'A static (learned exponents)',
                  'B per-frame modality attention', 'C per-video recipe attention']
        for lb in labels:
            m = [np.nanmean(x) for x in rows[lb].values()]
            print(f'   {lb:34s} tau {np.mean(m):.4f} ± {np.std(m):.4f}')
        pv = {lb: {k: np.nanmean(x) for k, x in rows['__pv_' + lb].items()} for lb in labels}
        for a, b in [('A static (learned exponents)', 'nested selection (audio grid)'),
                     ('A static (learned exponents)', 'fixed hybrid + text'),
                     ('B per-frame modality attention', 'A static (learned exponents)'),
                     ('C per-video recipe attention', 'A static (learned exponents)')]:
            d = np.array([pv[a][k] - pv[b][k] for k in pv[a]])
            d = d[~np.isnan(d)]
            print(f'   {a:32s} vs {b:30s} n={len(d):4d} dtau {d.mean():+.4f} better on {np.mean(d > 0):.2f} '
                  f'p {wilcoxon(d).pvalue:.3g}')
        W = np.mean([e['w'] for *_, e in res], 0)
        print('   A learned exponents (mean over runs): ' + ', '.join(
            f'{n} {w:+.2f}' for n, w in sorted(zip(names_term, W), key=lambda x: -abs(x[1]))[:8]))
        al = np.mean([a for *_, e in res for a in e['alpha']], 0)
        print(f'   B mean per-frame weights visual/text/audio: {al[0]:.2f}/{al[1]:.2f}/{al[2]:.2f}')
        be = np.array([b for *_, e in res for b in e['beta']])
        print(f'   C mean recipe weights: ' + ', '.join(f'r{i} {x:.2f}' for i, x in enumerate(be.mean(0))) +
              f'; mean max weight per video {be.max(1).mean():.2f} (1/K = {1 / len(RECIPE_LIST):.2f})', flush=True)


if __name__ == '__main__':
    main()
