"""Indoor fall detection (UR Fall, 30 fall + 40 ADL sequences) with CTVSUM's unsupervised terms: does the spike rule
(reward frames far from the video average) find the fall?

Input (URFall_features_colab.ipynb): data/interim/eccv16_dataset_urfall_clip.h5 (CLIP image, 768-d) and, if present,
eccv16_dataset_urfall_clip-cap.h5 (CLIP text of Qwen captions). Per step `label`: -1 not lying, 0 falling, 1 lying.

Per-frame rules (each term scaled to [0, 1], smoothed like CTVSUM with a Gaussian of sigma 1):
  untrained   LD, GC (typicality, CTVSUM), 1 - GC (rarity = spike flip), LD * GC, LD * (1 - GC),
              adaptive soft (LD * gc_term with the wvar_cv weight of lit_aln_uni_adaptive.py)
  trained     CTVSUM (LD * GC * UNQ), spike CTVSUM (LD * (1 - GC) * UNQ), trained LD; unsupervised training on the
              other folds (5 folds stratified by fall/ADL, labels never used)
  text        the same on the caption features; late fusion 0.7 visual + 0.3 text
  baselines   motion (cosine distance to the previous step), position (t / T), random
Metrics on the 30 fall sequences: AUC of the score for 'falling' frames (label 0) and for 'fallen' frames (label >= 0),
and hit = the top-scored step lies in the falling span +- 0.5 s. Wilcoxon of AUC(falling) vs CTVSUM.
Video level (70 sequences, fall vs ADL): AUC of wvar_cv, max motion, max rarity.

Usage: PYTHONPATH=. python experiments/urfall_exp.py [--seeds 0 1 2] [--epochs 40]
"""
import argparse
import json
import os
import pickle

import h5py
import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata, wilcoxon

from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel, gc_term, gc_weight, GC_DEFAULTS
from video_stats import video_stats

DATA = 'data/interim'
FEATS = {'visual': 'clip', 'text': 'clip-cap'}
FPS = 15                                                   # STEP = 2 on ~30 fps Kinect video


def make_cfg(features, split, epochs):
    cfg = OmegaConf.load('configs/aln_uni_adaptive_config.yml')
    cfg.is_raw, cfg.use_unq, cfg.use_unif = False, True, True
    cfg.data.name, cfg.data.features, cfg.data.split = 'urfall', features, split
    cfg.data.paths.interim = DATA + '/'
    cfg.model.d_inp = 768
    cfg.hparams.batch_size = 16
    cfg.lightning.trainer.max_epochs = epochs
    return cfg


def make_splits(keys, path, k=5, seed=0):
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(k)]
    for grp in ([x for x in keys if x.startswith('fall')], [x for x in keys if x.startswith('adl')]):
        for i, x in enumerate(rng.permutation(grp)):
            folds[i % k].append(str(x))
    splits = [{'test_keys': folds[i], 'train_keys': [x for j in range(k) if j != i for x in folds[j]]}
              for i in range(k)]
    json.dump(splits, open(path, 'w'), indent=1)


def components(model, feats):
    return {n: np.asarray(v, dtype=np.float64) for n, v in model.score_components({'features': feats}).items()}


def train_terms(features, seeds, epochs):
    """(seed) -> video -> trained terms; cached in text_exp_logs/urfall_{features}.pkl."""
    path = f'text_exp_logs/urfall_{features}.pkl' if DATA == 'data/interim' else f'{DATA}/urfall_{features}.pkl'
    cache = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    for seed in seeds:
        if (seed, epochs) in cache:
            continue
        out = {}
        for split in range(5):
            cfg = make_cfg(features, split, epochs)
            pl.seed_everything(seed)
            model = AdaptiveGCLitModel(cfg, cfg.hparams)
            pl.Trainer(max_epochs=epochs, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                       enable_model_summary=False).fit(model)
            model.eval()
            for v in DPLDatasetRand(cfg.data, 'test').test_data:
                out[v.name.strip('/')] = components(model, v['features'][...])
        cache[(seed, epochs)] = out
        pickle.dump(cache, open(path, 'wb'))
        print(f'{features} seed {seed} trained', flush=True)
    return {s: cache[(s, epochs)] for s in seeds}


def roc_auc_score(y, x):
    """ROC AUC via the rank-sum (Mann-Whitney) formula, ties counted half."""
    y, r = np.asarray(y, bool), rankdata(x)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def n01(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def rules(raw, tr, feats, w):
    """Per-frame scores of one modality: raw / tr = untrained / trained terms of one video."""
    LD, GC = raw['laln_raw'], raw['lunif_raw']
    out = {'LD': LD, 'GC (typicality)': GC, '1-GC (rarity)': 1 - GC, 'LD*GC': LD * GC, 'LD*(1-GC)': LD * (1 - GC),
           'adaptive soft': LD * gc_term(GC, w)}
    if tr is not None:
        out.update({'CTVSUM': tr['laln'] * tr['lunif'] * tr['unq'], 'spike CTVSUM': tr['laln'] * (1 - tr['lunif']) * tr['unq'],
                    'trained LD': tr['laln']})
    x = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    out['motion'] = np.r_[0, 1 - (x[1:] * x[:-1]).sum(1)]
    return out


def main():
    global DATA
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--data', default=DATA, help='folder with the urfall h5 files (and splits/)')
    args = parser.parse_args()
    DATA = args.data.rstrip('/')

    mods = {m: f for m, f in FEATS.items() if os.path.exists(f'{DATA}/eccv16_dataset_urfall_{f}.h5')}
    assert 'visual' in mods, 'run URFall_features_colab.ipynb first'
    data = {}
    for m, f in mods.items():
        with h5py.File(f'{DATA}/eccv16_dataset_urfall_{f}.h5', 'r') as h:
            data[m] = {k: h[k]['features'][...] for k in h}
            if m == 'visual':
                label = {k: h[k]['label'][...] for k in h}
                is_fall = {k: int(h[k]['is_fall'][()]) for k in h}
    keys = sorted(label)
    os.makedirs(f'{DATA}/splits', exist_ok=True)
    if not os.path.exists(f'{DATA}/splits/urfall_splits.json'):
        make_splits(keys, f'{DATA}/splits/urfall_splits.json')
    falls = [k for k in keys if is_fall[k]]
    print(f'{len(keys)} sequences ({len(falls)} falls), modalities {list(mods)}, steps '
          f'{min(len(label[k]) for k in keys)}-{max(len(label[k]) for k in keys)}; '
          f'falling {np.mean([(label[k] == 0).mean() for k in falls]):.1%} of fall-sequence steps')

    untrained = AdaptiveGCLitModel(make_cfg('clip', 0, 1), make_cfg('clip', 0, 1).hparams).eval()
    gcfg = dict(GC_DEFAULTS)
    stats = {k: video_stats(data['visual'][k]) for k in keys}
    w = {k: gc_weight(stats[k], gcfg) for k in keys}
    raw = {m: {k: components(untrained, data[m][k]) for k in keys} for m in mods}
    trained = {m: train_terms(f, args.seeds, args.epochs) for m, f in mods.items()}

    # per seed, per fall video: AUC(falling), AUC(fallen), hit
    res = {}
    rng = np.random.RandomState(0)
    for s in args.seeds:
        for k in falls:
            sc = {}
            for m in mods:
                for r, x in rules(raw[m][k], trained[m][s][k], data[m][k], w[k]).items():
                    sc[r if m == 'visual' else f'text {r}'] = n01(x)
            if 'text' in mods:
                for r in ('CTVSUM', 'spike CTVSUM', '1-GC (rarity)', 'LD*(1-GC)'):
                    sc[f'late 0.7V+0.3T {r}'] = 0.7 * sc[r] + 0.3 * sc[f'text {r}']
            T = len(label[k])
            sc['position t/T'] = np.arange(T) / T
            sc['random'] = rng.rand(T)
            y0, y1 = label[k] == 0, label[k] >= 0
            span = np.flatnonzero(y0)
            for r, x in sc.items():
                x = gaussian_filter1d(x, 1)
                auc0 = roc_auc_score(y0, x) if 0 < y0.sum() < T else np.nan
                auc1 = roc_auc_score(y1, x) if 0 < y1.sum() < T else np.nan
                hit = float(len(span) > 0 and span.min() - FPS / 2 <= x.argmax() <= span.max() + FPS / 2)
                res.setdefault(r, {}).setdefault(s, []).append((auc0, auc1, hit))

    print(f'\n== per-frame fall localisation on {len(falls)} fall sequences, mean ± std over seeds {args.seeds}')
    print(f'{"rule":32s} {"AUC falling":>14s} {"AUC fallen":>14s} {"hit@1":>7s}   Wilcoxon AUC(falling) vs CTVSUM')
    ref = np.nanmean([np.array(res['CTVSUM'][s])[:, 0] for s in args.seeds], 0)
    for r in res:
        A = np.array([res[r][s] for s in args.seeds])                    # seeds x videos x 3
        m, sd = np.nanmean(A, 1).mean(0), np.nanmean(A, 1).std(0)
        per_vid = np.nanmean(A[:, :, 0], 0)
        p = '' if r == 'CTVSUM' else f'p {wilcoxon(per_vid, ref, nan_policy="omit").pvalue:.3f}'
        print(f'{r:32s} {m[0]:.3f} ± {sd[0]:.3f}  {m[1]:.3f} ± {sd[1]:.3f}  {m[2]:6.1%}   {p}')

    print('\n== video level: fall vs ADL (AUC over all sequences, higher score = fall)')
    y = np.array([is_fall[k] for k in keys])
    for nm, f in [('wvar_cv (spike stat)', lambda k: stats[k]['wvar_cv']),
                  ('dist_zmax', lambda k: stats[k]['dist_zmax']),
                  ('max motion', lambda k: rules(raw['visual'][k], None, data['visual'][k], 1)['motion'].max()),
                  ('max rarity z (1 - GC)', lambda k: (lambda r: (r.max() - r.mean()) / (r.std() + 1e-12))(1 - raw['visual'][k]['lunif_raw']))]:
        print(f'{nm:28s} AUC {roc_auc_score(y, [f(k) for k in keys]):.3f}')
    print(f'soft gc weight w (1 = typical, 0 = spike): falls {np.mean([w[k] for k in keys if is_fall[k]]):.2f}, '
          f'ADL {np.mean([w[k] for k in keys if not is_fall[k]]):.2f}')


if __name__ == '__main__':
    main()
