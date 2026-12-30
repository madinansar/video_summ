"""Benchmark videos with captions and saliency computed earlier (Qwen2.5-VL-7B captions of every 15th frame, Qwen2.5-7B
saliency without titles), so the full pipeline runs offline. Only videos whose raw file is on disk."""
import json
import os
from functools import lru_cache

import h5py
import numpy as np

from app.extract_live import match
from app.features import ROOT

I = f'{ROOT}/data/interim'


@lru_cache(None)
def videos():
    out = {}
    for d in ('tvsum', 'summe'):
        info = json.load(open(f'{I}/saliency_inputs.json'))[d]
        m = match(d)
        for k in sorted(m, key=lambda k: int(k.split('_')[1])):
            out[f'{d}/{k}'] = {'path': m[k][0], 'title': info[k]['title'].replace('_', ' ')}
    return out


def language(vid, seconds, duration):
    """captions (one per given time) and a function step times -> raw 1-10 saliency of the benchmark shot there."""
    d, k = vid.split('/')
    caps = json.load(open(f'{I}/captions/{d}_captions_qwen.json'))[k]
    sal = json.load(open(f'{I}/saliency/{d}_llm_saliency_notitle.json'))[k]
    with h5py.File(f'{I}/eccv16_dataset_{d}_google_pool5.h5', 'r') as f:
        picks, ends, n = f[k]['picks'][...], f[k]['change_points'][:, 1], int(f[k]['n_frames'][()])
    frame = lambda t: np.clip(np.asarray(t) / duration * n, 0, n - 1)
    near = np.abs(picks[None] - frame(seconds)[:, None]).argmin(1)
    score = dict(zip(sal['shot_ids'], [np.nan if s is None else float(s) for s in sal['scores']]))

    def saliency(t):
        shot = np.minimum(np.searchsorted(ends, frame(t)), len(ends) - 1)
        return np.array([score.get(int(s), np.nan) for s in shot])
    return [caps[i] for i in near], saliency


def human(vid, t, duration):
    """ground truth at the times t: the benchmark's gtscore (mean over its viewers), scaled to [0, 1] -> score, viewers"""
    d, k = vid.split('/')
    with h5py.File(f'{I}/eccv16_dataset_{d}_google_pool5.h5', 'r') as f:
        g = f[k]
        s = np.interp(np.asarray(t) / duration, g['picks'][...] / g['n_frames'][()], g['gtscore'][...])
        viewers = len(g['user_scores' if d == 'tvsum' else 'user_summary'])
    return (s - s.min()) / (np.ptp(s) + 1e-12), viewers


def metrics(vid, t, duration, scores, n_random=20):
    """{name: [F1, tau, rho]} from the thesis evaluator (benchmark shots, 15%, every viewer), for scores given at the
    times t; 'random' = mean over random scores."""
    from ctvsum_supervised import evaluate
    d, k = vid.split('/')
    rng = np.random.default_rng(0)
    with h5py.File(f'{I}/eccv16_dataset_{d}_google_pool5.h5', 'r') as f:
        g = {x: f[k][x][...] for x in f[k] if x != 'video_name'}
    at = g['picks'] / g['n_frames'][()] * duration
    ev = lambda s: [float(v) for v in evaluate(d, g, s)[:3]]
    out = {m: ev(np.interp(at, t, s)) for m, s in scores.items()}
    out['random'] = np.mean([ev(rng.random(len(at))) for _ in range(n_random)], 0).tolist()
    return out
