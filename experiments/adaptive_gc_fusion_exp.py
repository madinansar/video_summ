"""Late (score-level) fusion of a visual and a caption CTVSUM model, both with video-type adaptive global consistency.

For every seed and split: a visual model (google_pool5) and a caption model are trained with the original CTVSUM
training (adaptive_gc_exp.cached_components, cached in text_exp_logs/adaptive_gc_{name}.pkl). On each test video:
  1. the video type weight w_gc comes from the visual feature statistics (video_stats.py, config stat / thresh / temp),
  2. each model's score is laln * gc * uniqueness with gc = (w_gc * lunif + (1 - w_gc) * (1 - lunif)) ** b,
     b = 1 + beta * (1 - w_gc) the spike-proportional exponent (beta = 0: plain adaptive gc)
     (--gc_on visual: the caption model keeps CTVSUM's gc = lunif),
  3. both scores are scaled to [0, 1] and mixed: score = w * visual + (1 - w) * caption, as in fuse_scores.py.
gc mode 'off' is plain CTVSUM, so its rows reproduce fuse_scores.py.

Usage: PYTHONPATH=. python experiments/adaptive_gc_fusion_exp.py [--names tvsum summe] [--seeds 0 1 2] [--captions cap-mpnet-qwen_short]
                                        [--modes off soft] [--weights 1.0 0.0 0.5 0.6 0.7] [--gc_on both]
                                        [--betas 0 1 2 4]
"""
import argparse

import numpy as np
import torch

from adaptive_gc_exp import cached_components, make_cfg
from datasets import DPLDatasetRand
from fuse_scores import norm01
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel

D_VIS, D_CAP = 1024, 768


def label(w):
    return {1.0: 'visual only', 0.0: 'caption only'}.get(w, f'fused {round(w * 100)}% visual')


def run_seed(name, seed, caption, mode, weights, gc_on, beta=None):
    """Mean over the 5 splits of (F1, tau, rho) for every fusion weight."""
    per_split = {w: [] for w in weights}
    for split in range(5):
        vis = cached_components(name, split, 'google_pool5', seed, D_VIS)
        cap = cached_components(name, split, caption, seed, D_CAP)
        cfg = make_cfg(name, split, 'google_pool5', mode, beta=beta)
        evaluator, videos = AdaptiveGCLitModel(cfg, cfg.hparams), DPLDatasetRand(cfg.data, 'test').test_data
        for w in weights:
            evaluator.on_test_start()                      # reset metric lists
            for v in videos:
                w_gc = evaluator.gc_weight(evaluator.video_stats(v))
                sv = evaluator.combine(vis[v.name], w_gc)
                sc = evaluator.combine(cap[v.name], w_gc if gc_on == 'both' else 1.0)
                if w == 1.0:
                    s = sv
                elif w == 0.0:
                    s = sc
                else:
                    s = torch.tensor(w * norm01(sv) + (1 - w) * norm01(sc))
                evaluator.evaluate_scores(v, s)
            per_split[w].append((np.mean(evaluator.fms), np.mean(evaluator.tau_list), np.mean(evaluator.r_list)))
    return {w: np.mean(per_split[w], axis=0) for w in weights}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--captions', nargs='+', default=['cap-mpnet-qwen_short'])
    parser.add_argument('--modes', nargs='+', default=['off', 'soft'], help='gc mode; thresh / temp from the config')
    parser.add_argument('--weights', nargs='+', type=float, default=[1.0, 0.0, 0.5, 0.6, 0.7], help='visual weight')
    parser.add_argument('--betas', nargs='+', type=float, default=[None], help='spike exponent; default: config beta')
    parser.add_argument('--gc_on', default='both', choices=['both', 'visual'], help='which model gets the adaptive gc')
    args = parser.parse_args()

    for name in args.names:
        for caption in args.captions:
            print(f'\n== {name} {caption} (gc on {args.gc_on}): mean ± std over seeds {args.seeds}', flush=True)
            runs = [(mode, beta) for mode in args.modes for beta in (args.betas if mode != 'off' else [None])]
            for mode, beta in runs:
                results = [run_seed(name, s, caption, mode, args.weights, args.gc_on, beta) for s in args.seeds]
                tag = mode + ('' if beta is None else f' b{beta:g}')
                for w in args.weights:
                    r = np.array([res[w] for res in results])
                    m, sd = r.mean(0), r.std(0)
                    print(f'{tag:9s} {label(w):18s} F1 {m[0]:.2%} ± {sd[0]:.2%}  tau {m[1]:.4f} ± {sd[1]:.4f}  '
                          f'rho {m[2]:.4f} ± {sd[2]:.4f}', flush=True)


if __name__ == '__main__':
    main()
