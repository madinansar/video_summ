"""Early (feature-level) fusion of visual, text and audio inside CTVSUM vs late (score-level) fusion.

Each variant trains CTVSUM (Canonical, 5 splits) on eccv16_dataset_{name}_vta.h5 (make_trimodal_h5.py) with the
modalities and fusion of lit_models/lit_aln_uni_multimodal.py:
  V, T, A                      one modality (per-modality projection, as in the fused models)
  VT-*, VTA-*                  early fusion: flat / concat / gate (dynamic per-frame weights) / xattn /
                               gmu (Gated Multimodal Unit, sigmoid) / gmu-sm (GMU with softmax over modalities)
  late VT, late VTA            score-level reference from the single models: 0.7 V + 0.3 T, 0.6 V + 0.2 T + 0.2 A
Score = CTVSUM's (trained LD * GC * UNQ), evaluated by LitModel.evaluate_scores (same smoothing, knapsack, F1, tau).
Per-video terms are cached in text_exp_logs/trimodal_{name}.pkl (key = (variant, seed)).
Wilcoxon on per-video tau (mean over seeds) vs V and vs late VTA.

Usage: PYTHONPATH=. python experiments/trimodal_fusion_exp.py [--names tvsum summe] [--seeds 0 1 2] [--variants ...] [--workers 6]
"""
import argparse
import os
import pickle
from multiprocessing import Pool

import numpy as np
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from scipy.stats import wilcoxon

from datasets import DPLDatasetRand
from lit_models.lit_aln_uni import LitModel
from lit_models.lit_aln_uni_multimodal import MultiModalLitModel

VARIANTS = {'V': ('v', 'concat'), 'T': ('t', 'concat'), 'A': ('a', 'concat'),
            'VT-flat': ('vt', 'flat'), 'VT-concat': ('vt', 'concat'), 'VT-gate': ('vt', 'gate'),
            'VT-xattn': ('vt', 'xattn'),
            'VTA-flat': ('vta', 'flat'), 'VTA-concat': ('vta', 'concat'), 'VTA-gate': ('vta', 'gate'),
            'VTA-xattn': ('vta', 'xattn'),
            'VT-gmu': ('vt', 'gmu'), 'VTA-gmu': ('vta', 'gmu'), 'VTA-gmu-sm': ('vta', 'gmu-sm')}
LATE = {'late VT': {'V': 0.7, 'T': 0.3}, 'late VTA': {'V': 0.6, 'T': 0.2, 'A': 0.2}}


def make_cfg(name, split, modalities, fusion):
    cfg = OmegaConf.load('configs/aln_uni_llmvs_config.yml')
    cfg.is_raw, cfg.use_unq, cfg.use_unif = False, True, True
    cfg.data.name, cfg.data.split, cfg.data.features = name, split, 'vta'
    cfg.model.d_inp = 3840
    cfg.model.modalities, cfg.model.fusion = modalities, fusion
    if name == 'summe':                                  # as in main_ablations.py
        cfg.hparams.batch_size = 8
    return cfg


def run_job(job):
    """Train one variant for one seed on all 5 splits; per test video: score terms."""
    name, variant, seed = job
    torch.set_num_threads(1)
    out = {}
    for split in range(5):
        cfg = make_cfg(name, split, *VARIANTS[variant])
        pl.seed_everything(seed, workers=False)
        model = MultiModalLitModel(cfg, cfg.hparams)
        pl.Trainer(max_epochs=cfg.lightning.trainer.max_epochs, logger=False, enable_checkpointing=False,
                   enable_progress_bar=False, enable_model_summary=False).fit(model)
        model.eval()
        for v in DPLDatasetRand(cfg.data, 'test').test_data:
            out[v.name] = model.score_components(v)
    print(f'{name} {variant} seed {seed} done', flush=True)
    return job, out


def norm01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def ctvsum(c):
    return c['laln'] * c['lunif'] * c['unq']


def evaluate(name, scores):
    """scores: video -> per-frame score (all 50/25 videos). Returns per-video arrays (F1, tau) in a fixed order."""
    f1, tau, keys = [], [], []
    for split in range(5):
        cfg = make_cfg(name, split, 'v', 'concat')
        ev = LitModel(cfg, cfg.hparams)
        ev.on_test_start()
        for v in DPLDatasetRand(cfg.data, 'test').test_data:
            ev.evaluate_scores(v, torch.tensor(scores[v.name]))
            keys.append(v.name)
        f1 += ev.fms
        tau += ev.tau_list
    return np.array(f1), np.array(tau), keys


def unique_idx(name):
    """Index of each video's first entry in the split-ordered test list: the 5 random splits' test sets overlap
    (TVSum 34 / SumMe 18 distinct videos), and a repeated video has the same cached score, so per-video tests must
    use each video once."""
    import json
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    keys = [k for s in splits for k in s['test_keys']]
    return np.sort(np.unique(keys, return_index=True)[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()

    for name in args.names:
        path = f'text_exp_logs/trimodal_{name}.pkl'
        cache = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
        todo = [(name, v, s) for v in args.variants for s in args.seeds if (v, s) not in cache]
        if todo:
            with Pool(min(args.workers, len(todo))) as pool:
                for (_, v, s), out in pool.imap_unordered(run_job, todo):
                    cache[(v, s)] = out
                    pickle.dump(cache, open(path, 'wb'))

        res = {}                                         # row -> seed -> (F1 per video, tau per video)
        for s in args.seeds:
            for v in args.variants:
                res.setdefault(v, {})[s] = evaluate(name, {k: ctvsum(c) for k, c in cache[(v, s)].items()})[:2]
            for lb, w in LATE.items():
                if all(m in args.variants for m in w):
                    vids = cache[('V', s)]
                    sc = {k: sum(wm * norm01(ctvsum(cache[(m, s)][k])) for m, wm in w.items()) for k in vids}
                    res.setdefault(lb, {})[s] = evaluate(name, sc)[:2]

        ui = unique_idx(name)
        print(f'\n== {name}: CTVSUM score, mean ± std over seeds {args.seeds} (per-video Wilcoxon on seed-mean tau, {len(ui)} distinct videos)')
        tau_v = lambda r: np.nanmean([res[r][s][1] for s in args.seeds], 0)[ui]   # nan: constant score (no audio)
        for r in res:
            F = np.array([res[r][s][0].mean() for s in args.seeds])
            Tm = np.array([np.nanmean(res[r][s][1]) for s in args.seeds])
            ps = []
            for ref in ('V', 'late VTA'):
                if ref in res and ref != r:
                    ps.append(f'vs {ref} p {wilcoxon(tau_v(r), tau_v(ref), nan_policy="omit").pvalue:.3f}')
            print(f'{r:12s} F1 {F.mean():.2%} ± {F.std():.2%}  tau {Tm.mean():.4f} ± {Tm.std():.4f}  ' + '  '.join(ps))

        for v in args.variants:                          # dynamic gate: mean weight per modality
            if VARIANTS[v][1] in ('gate', 'gmu', 'gmu-sm'):
                g = np.concatenate([c['gate'].astype(np.float32) for s in args.seeds for c in cache[(v, s)].values()])
                sd = np.concatenate([c['gate'].astype(np.float32).std(0, keepdims=True)
                                     for s in args.seeds for c in cache[(v, s)].values()])
                print(f'{v} gate mean ' + ' '.join(f'{m}={x:.3f}' for m, x in zip(VARIANTS[v][0].upper(), g.mean(0)))
                      + '  within-video std ' + ' '.join(f'{x:.3f}' for x in sd.mean(0)))


if __name__ == '__main__':
    main()
