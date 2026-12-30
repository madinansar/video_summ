"""Score-term ablation on MoSu with text (RoBERTa transcript) features, and the late fusion of visual and text.

A CTVSUM model is trained on the RoBERTa features (original losses, 5 splits, seeds; cached like the visual one) and
scored with the ablation rules of adaptive_gc_mosu_ablation.py. The spike flip always uses the visual wvar_cv (the
spike decision stays visual). Late fusion, per rule: score = w * norm01(visual) + (1 - w) * norm01(text), with
  plain         the same text weight 1 - w for every video
  speech-aware  text weight (1 - w) * speech share, speech share = share of steps that are not the 'no speech'
                placeholder vector (the most frequent text row of the dataset, 27% of steps): silent videos fall back
                to visual. Features only, no labels.
tau / rho are the metrics (F1 is at the random level on MoSu).

Usage: PYTHONPATH=. python experiments/adaptive_gc_mosu_text_exp.py [--seeds 0 1 2] [--weights 0.5 0.7]
"""
import argparse
from collections import Counter

import h5py
import numpy as np

from adaptive_gc_exp import cached_components, make_cfg
from adaptive_gc_mosu_exp import evaluate
from datasets import DPLDatasetRand
from fuse_scores import norm01
from lit_models.lit_aln_uni_adaptive import gc_term, gc_weight
from video_stats import video_stats


def speech_share():
    with h5py.File('data/interim/eccv16_dataset_mosu_roberta.h5', 'r') as f:
        feats = {'/' + k: f[k]['features'][...] for k in f}
    counts = Counter()
    for x in feats.values():
        counts.update({r.tobytes() for r in x})
    ph = np.frombuffer(counts.most_common(1)[0][0], dtype=np.float32)
    return {v: 1 - np.mean(np.all(x == ph, axis=1)) for v, x in feats.items()}


def make_rules(cv, thresh, gc_cfg):
    return {
        'ld*gc*unq': lambda c, v: c['laln'] * c['lunif'] * c['unq'],
        'ld*gc': lambda c, v: c['laln'] * c['lunif'],
        'ld*unq': lambda c, v: c['laln'] * c['unq'],
        'ld*gc±*unq': lambda c, v: c['laln'] * gc_term(c['lunif'], float(cv[v] <= thresh)) * c['unq'],
        'ld*gc~*unq': lambda c, v: c['laln'] * gc_term(c['lunif'], gc_weight({'wvar_cv': cv[v]}, gc_cfg)) * c['unq'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--weights', nargs='+', type=float, default=[0.5, 0.7])
    parser.add_argument('--thresh', type=float, default=0.8)
    args = parser.parse_args()

    gc_cfg = {**make_cfg('mosu', 0, 'clip', 'soft', d_inp=768).adaptive_gc, 'thresh': args.thresh}
    with h5py.File('data/interim/eccv16_dataset_mosu_clip.h5', 'r') as f:
        cv = {'/' + v: video_stats(f[v]['features'][...])['wvar_cv'] for v in f}
    speech = speech_share()
    rules = make_rules(cv, args.thresh, gc_cfg)
    kinds = ['visual', 'text'] + [f'{f} w={w:g}' for w in args.weights for f in ['plain', 'speech']]
    results = {(k, r): [] for k in kinds for r in rules}
    for seed in args.seeds:
        per_split = {key: [] for key in results}
        for split in range(5):
            vis = cached_components('mosu', split, 'clip', seed, 768)
            txt = cached_components('mosu', split, 'roberta', seed, 768)
            videos = DPLDatasetRand(make_cfg('mosu', split, 'clip', 'soft', d_inp=768).data, 'test').test_data
            for r, fn in rules.items():
                m = {k: [] for k in kinds}
                for v in videos:
                    sv, st = norm01(np.asarray(fn(vis[v.name], v.name))), norm01(np.asarray(fn(txt[v.name], v.name)))
                    m['visual'].append(evaluate(v, sv))
                    m['text'].append(evaluate(v, st))
                    for w in args.weights:
                        m[f'plain w={w:g}'].append(evaluate(v, w * sv + (1 - w) * st))
                        wt = (1 - w) * speech[v.name]
                        m[f'speech w={w:g}'].append(evaluate(v, (1 - wt) * sv + wt * st))
                for k in kinds:
                    per_split[(k, r)].append(np.nanmean(m[k], axis=0))
        for key in results:
            results[key].append(np.mean(per_split[key], axis=0))
        print(f'seed {seed} done', flush=True)

    print(f'\n== MoSu, mean ± std over seeds {args.seeds}; w = visual weight; speech share mean '
          f'{np.mean(list(speech.values())):.2f}')
    for k in kinds:
        print(f'-- {k}')
        for r in rules:
            m, sd = np.mean(results[(k, r)], axis=0), np.std(results[(k, r)], axis=0)
            print(f'   {r:11s} tau {m[1]:.4f} ± {sd[1]:.4f}  rho {m[2]:.4f} ± {sd[2]:.4f}  F1 {m[0]:.2%} ± {sd[0]:.2%}')


if __name__ == '__main__':
    main()
