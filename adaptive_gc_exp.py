"""Video-type adaptive global consistency (lit_models/lit_aln_uni_adaptive.py) on TVSum / SumMe, visual features only.

Training is the original CTVSUM training, so one model per (seed, split) serves every mode: its score terms
(laln, lunif, uniqueness) on the test videos are cached in text_exp_logs/adaptive_gc_{name}.pkl and combined per mode:
  off    original CTVSUM (every video fluctuating)        spike  every video spike (ablation)
  hard   spike if stat > thresh                           soft   sigmoid mix around thresh
Same protocol as fuse_scores.py (seed per model, 5 splits, CTVSUM's own evaluation).
Note: --threshs sweeps the threshold on the test videos, so only the config threshold is a clean number.

Usage: python adaptive_gc_exp.py [--names tvsum summe] [--seeds 0 1 2] [--features google_pool5]
                                 [--modes off spike hard soft] [--threshs 0.5 0.6 0.7] [--betas 0 1 2 4]
"""
import argparse
import os
import pickle

import numpy as np
import pytorch_lightning as pl
from omegaconf import OmegaConf

from datasets import DPLDatasetRand
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel


def make_cfg(name, split, features, mode='hard', thresh=None, d_inp=1024, beta=None):
    cfg = OmegaConf.load('configs/aln_uni_adaptive_config.yml')
    cfg.data.name, cfg.data.split, cfg.data.features = name, split, features
    cfg.model.d_inp = d_inp
    cfg.adaptive_gc.mode = mode
    if thresh is not None:
        cfg.adaptive_gc.thresh = thresh
    if beta is not None:
        cfg.adaptive_gc.beta = beta
    if name == 'summe':                  # as in main_ablations.py
        cfg.hparams.batch_size = 8
    return cfg


def train(cfg, seed):
    pl.seed_everything(seed)
    model = AdaptiveGCLitModel(cfg, cfg.hparams)
    trainer = pl.Trainer(max_epochs=cfg.lightning.trainer.max_epochs, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model)
    return model.eval()


def cached_components(name, split, features, seed, d_inp=1024):
    path = f'text_exp_logs/adaptive_gc_{name}.pkl'
    cache = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    key = (features, seed, split)
    if key not in cache:
        cfg = make_cfg(name, split, features, d_inp=d_inp)
        model = train(cfg, seed)
        cache[key] = {v.name: model.score_components(v) for v in DPLDatasetRand(cfg.data, 'test').test_data}
        pickle.dump(cache, open(path, 'wb'))
    return cache[key]


def run_seed(name, seed, features, mode, thresh, beta=None):
    """Mean over the 5 splits of (F1, tau, rho), and the number of test videos treated as spike."""
    per_split, n_spike = [], 0
    for split in range(5):
        comps = cached_components(name, split, features, seed)
        cfg = make_cfg(name, split, features, mode, thresh, beta=beta)
        evaluator = AdaptiveGCLitModel(cfg, cfg.hparams)
        evaluator.on_test_start()
        for v in DPLDatasetRand(cfg.data, 'test').test_data:
            w = evaluator.gc_weight(evaluator.video_stats(v))
            n_spike += w < 0.5
            evaluator.evaluate_scores(v, evaluator.combine(comps[v.name], w))
        per_split.append((np.mean(evaluator.fms), np.mean(evaluator.tau_list), np.mean(evaluator.r_list)))
    return np.mean(per_split, axis=0), n_spike


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--features', default='google_pool5')
    parser.add_argument('--modes', nargs='+', default=['off', 'spike', 'hard', 'soft'])
    parser.add_argument('--threshs', nargs='+', type=float, default=[None], help='default: thresh from the config')
    parser.add_argument('--betas', nargs='+', type=float, default=[None], help='spike exponent; default: config beta')
    args = parser.parse_args()

    for name in args.names:
        print(f'\n== {name} ({args.features}): mean ± std over seeds {args.seeds}', flush=True)
        settings = [(mode, thresh, beta) for mode in args.modes
                    for thresh in (args.threshs if mode in ('hard', 'soft') else [None])
                    for beta in (args.betas if mode != 'off' else [None])]
        for mode, thresh, beta in settings:
            runs = [run_seed(name, s, args.features, mode, thresh, beta) for s in args.seeds]
            r = np.array([m for m, _ in runs])
            m, sd = r.mean(0), r.std(0)
            tag = mode + ('' if thresh is None else f'@{thresh}') + ('' if beta is None else f' b{beta:g}')
            print(f'{tag:14s} spike videos {runs[0][1]:3d}  F1 {m[0]:.2%} ± {sd[0]:.2%}  '
                  f'tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f} ± {sd[2]:.4f}', flush=True)


if __name__ == '__main__':
    main()
