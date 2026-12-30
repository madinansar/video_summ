"""Per-video check of the adaptive global consistency: where do the gains over CTVSUM come from, and are they significant?

Uses the cached score terms of adaptive_gc_exp.py / adaptive_gc_fusion_exp.py (no training). For every test video,
F1 and tau of 'off' (CTVSUM) and 'soft' (config rule) are averaged over seeds and the splits the video is tested in;
then per dataset:
  - table of videos sorted by spike strength (1 - w) with dF1 / dtau = soft - off,
  - Wilcoxon signed-rank test of soft vs off over the videos (paired),
  - Spearman correlation of spike strength with dF1: if the spike idea is right, the gains sit on high-strength videos.

Usage: PYTHONPATH=. python experiments/adaptive_gc_analysis.py [--names tvsum summe] [--seeds 0 1 2] [--caption cap-mpnet-qwen] [--weight 0.7]
"""
import argparse
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

from adaptive_gc_exp import cached_components, make_cfg
from datasets import DPLDatasetRand
from fuse_scores import norm01
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel


def per_video(name, seeds, caption, weight):
    """video -> setting -> list of (F1, tau) over seeds and splits; video -> (wvar_cv, spike strength, title)."""
    res, info = defaultdict(lambda: defaultdict(list)), {}
    for seed in seeds:
        for split in range(5):
            vis = cached_components(name, split, 'google_pool5', seed, 1024)
            cap = cached_components(name, split, caption, seed, 768) if caption else None
            cfg = make_cfg(name, split, 'google_pool5', 'soft')
            ev = AdaptiveGCLitModel(cfg, cfg.hparams)
            for v in DPLDatasetRand(cfg.data, 'test').test_data:
                stats = ev.video_stats(v)
                w_soft = ev.gc_weight(stats)
                info[v.name] = (stats['wvar_cv'], 1 - w_soft, v['video_name'][()].decode() if 'video_name' in v else '')
                for mode, w in [('off', 1.0), ('soft', w_soft)]:
                    settings = {f'visual {mode}': ev.combine(vis[v.name], w)}
                    if cap is not None:
                        sv, sc = ev.combine(vis[v.name], w), ev.combine(cap[v.name], w)
                        settings[f'fused {mode}'] = torch.tensor(weight * norm01(sv) + (1 - weight) * norm01(sc))
                    for key, s in settings.items():
                        ev.on_test_start()
                        ev.evaluate_scores(v, s)
                        res[v.name][key].append((ev.fms[0], ev.tau_list[0]))
    return res, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--caption', default='cap-mpnet-qwen', help="'' for visual only")
    parser.add_argument('--weight', type=float, default=0.7, help='visual weight of the late fusion')
    args = parser.parse_args()

    for name in args.names:
        res, info = per_video(name, args.seeds, args.caption, args.weight)
        videos = sorted(res, key=lambda v: -info[v][1])
        prefixes = ['visual'] + (['fused'] if args.caption else [])
        mean = {v: {k: np.mean(x, axis=0) for k, x in res[v].items()} for v in videos}

        print(f'\n== {name}: per video, mean over seeds {args.seeds} and test appearances (d = soft - off)')
        print(f'{"video":10s} {"cv":>5s} {"spike":>6s} ' + ' '.join(f'{p + " dF1":>10s} {p + " dtau":>12s}' for p in prefixes))
        for v in videos:
            cv, strength, title = info[v]
            d = ' '.join(f'{100 * (mean[v][p + " soft"][0] - mean[v][p + " off"][0]):+10.2f} '
                         f'{mean[v][p + " soft"][1] - mean[v][p + " off"][1]:+12.4f}' for p in prefixes)
            print(f'{v.strip("/"):10s} {cv:5.2f} {strength:6.3f} {d}  {title}')

        strengths = np.array([info[v][1] for v in videos])
        for p in prefixes:
            for i, metric in enumerate(['F1', 'tau']):
                off = np.array([mean[v][p + ' off'][i] for v in videos])
                soft = np.array([mean[v][p + ' soft'][i] for v in videos])
                d = soft - off
                changed = np.abs(d) > 1e-9
                pw = wilcoxon(soft[changed], off[changed]).pvalue if changed.sum() > 0 else float('nan')
                rho, pr = spearmanr(strengths, d)
                print(f'{p:6s} {metric:3s}: mean d {d.mean():+.4f}, {np.sum(d > 0)} up / {np.sum(d < 0)} down / '
                      f'{np.sum(~changed)} same, Wilcoxon p = {pw:.3f};  Spearman(spike strength, d) = {rho:+.2f} (p = {pr:.3f})')


if __name__ == '__main__':
    main()
