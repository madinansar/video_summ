"""Score-level (late) fusion: train CTVSUM separately on visual and on caption features, then mix the per-frame scores.

For every seed and split: train a visual model (google_pool5) and a caption model (cap-mpnet), compute each model's
per-frame importance on the test videos, scale each to [0, 1] and mix:  score = w * visual + (1 - w) * caption.
The mixed scores go through CTVSUM's own evaluation (LitModel.evaluate_scores: same smoothing, knapsack, F1, tau, rho).
w = 1.0 / 0.0 are the two single models from this same run, as the reference for the fused rows.

Usage: PYTHONPATH=. python experiments/fuse_scores.py [--names tvsum summe] [--seeds 0 1 2] [--caption cap-mpnet-qwen] [--weights 0.6 0.7 0.8 0.9]
"""
import argparse
import os
import pickle

import numpy as np
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf

from datasets import DPLDatasetRand
from lit_models.lit_aln_uni import LitModel

WEIGHTS = [1.0, 0.0, 0.5, 0.7]          # weight of the visual model
FEATURES = {'visual': ('google_pool5', 1024), 'caption': ('cap-mpnet', 768)}


def make_cfg(name, split, features, d_inp):
    cfg = OmegaConf.load('configs/aln_uni_llmvs_config.yml')
    cfg.is_raw = False
    cfg.data.name, cfg.data.split, cfg.data.features = name, split, features
    cfg.model.d_inp = d_inp
    if name == 'summe':                  # as in main_ablations.py
        cfg.hparams.batch_size = 8
    return cfg


def train(cfg, seed):
    pl.seed_everything(seed)
    model = LitModel(cfg, cfg.hparams)
    trainer = pl.Trainer(max_epochs=cfg.lightning.trainer.max_epochs, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model)
    return model.eval()


@torch.no_grad()
def video_scores(model, cfg):
    return {v.name: model.compute_scores(v) for v in DPLDatasetRand(cfg.data, 'test').test_data}


def norm01(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def label(w):
    return {1.0: 'visual only', 0.0: 'caption only'}.get(w, f'fused {round(w * 100)}% visual')


def cached_scores(name, split, features, d_inp, seed):
    """Raw per-video scores of one trained model; cached in text_exp_logs/raw_scores_{name}.pkl (training is deterministic per seed)."""
    path = f'text_exp_logs/raw_scores_{name}.pkl'
    cache = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    key = (features, seed, split)
    if key not in cache:
        cfg = make_cfg(name, split, features, d_inp)
        cache[key] = {v: s.numpy() for v, s in video_scores(train(cfg, seed), cfg).items()}
        pickle.dump(cache, open(path, 'wb'))
    return {v: torch.tensor(s) for v, s in cache[key].items()}


def run_seed(name, seed):
    """Mean over the 5 splits of (F1, tau, rho) for every weight."""
    per_split = {w: [] for w in WEIGHTS}
    for split in range(5):
        scores = {key: cached_scores(name, split, features, d_inp, seed) for key, (features, d_inp) in FEATURES.items()}
        cfg = make_cfg(name, split, *FEATURES['visual'])
        evaluator, videos = LitModel(cfg, cfg.hparams), DPLDatasetRand(cfg.data, 'test').test_data
        for w in WEIGHTS:
            evaluator.on_test_start()                      # reset metric lists
            for v in videos:
                sv, sc = scores['visual'][v.name], scores['caption'][v.name]
                if w == 1.0:
                    s = sv                                  # exactly the single-model scores
                elif w == 0.0:
                    s = sc
                else:
                    s = torch.tensor(w * norm01(sv) + (1 - w) * norm01(sc))
                evaluator.evaluate_scores(v, s)
            per_split[w].append((np.mean(evaluator.fms), np.mean(evaluator.tau_list), np.mean(evaluator.r_list)))
        print(f'{name} seed {seed} split {split} done', flush=True)
    return {w: np.mean(per_split[w], axis=0) for w in WEIGHTS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--caption', default='cap-mpnet', help='caption feature variant, e.g. cap-mpnet-qwen')
    parser.add_argument('--weights', nargs='+', type=float, help='visual weights to fuse with, e.g. 0.6 0.7 0.8 0.9')
    args = parser.parse_args()
    if args.weights:
        WEIGHTS[:] = [1.0, 0.0] + [w for w in args.weights if w not in (0.0, 1.0)]
    FEATURES['caption'] = (args.caption, 768)
    print(f'caption features: {args.caption}')

    for name in args.names:
        results = {}                                       # seed -> weight -> (F1, tau, rho)
        for seed in args.seeds:
            results[seed] = run_seed(name, seed)
            print(f'\n-- {name} seed {seed} (mean over 5 splits)')
            for w in WEIGHTS:
                f1, tau, rho = results[seed][w]
                print(f'{label(w):20s} F1 {f1:.2%}  tau {tau:.4f}  rho {rho:.4f}', flush=True)

        print(f'\n== {name}: mean ± std over seeds {args.seeds}')
        for w in WEIGHTS:
            r = np.array([results[s][w] for s in args.seeds])
            m, sd = r.mean(0), r.std(0)
            print(f'{label(w):20s} F1 {m[0]:.2%} ± {sd[0]:.2%}  tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f} ± {sd[2]:.4f}')


if __name__ == '__main__':
    main()
