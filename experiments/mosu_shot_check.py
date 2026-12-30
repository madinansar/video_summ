"""Out-of-sample test of the TVSum finding of shot_level_followup.py on MoSu (no training).

TVSum finding: base + 0.2 * text shot GC (typicality of a shot's text among the video's shots, each shot counted
once) raised tau 0.159 -> 0.171, replicated over three text encoders. MoSu has a different text stream (RoBERTa
embeddings of speech transcripts, 27% of steps are one 'no speech' placeholder vector) and 670 distinct test videos.

Pre-specified confirmatory test: base + 0.2 text shot GC (exactly as on TVSum: shot mean over all steps), base =
hybrid + text fixed 0.7 V + 0.3 T (visual CLIP: untrained LD x untrained GC x trained UNQ; text: trained LD x GC x UNQ).
Also:
  speech-only text shot GC   shot means over the speech steps only; shots without speech get the video's median shot
                             GC (neutral), so typicality cannot come from silence
  controls                   shot speech share (fraction of speech steps in the shot), short shots (1 - length),
                             pooled frame score (base averaged within the shot = smoothing only)
  exploratory                visual shot LD (K = 2), visual shot GC
  alone                      the shot terms and controls without the base
Evaluation as adaptive_gc_mosu_exp.evaluate (tau against gtscore); cached 5-seed CTVSUM terms; per-video Wilcoxon on
distinct videos (each video's tau averaged over seeds and over the overlapping splits) vs the base.

Usage: PYTHONPATH=. python experiments/mosu_shot_check.py [--seeds 0 1 2 3 4]
"""
import argparse
import json
import pickle
from collections import Counter

import h5py
import numpy as np
from scipy.stats import wilcoxon

from adaptive_gc_grid import FEATS, HYBRID, norm01, terms
from adaptive_gc_mosu_exp import evaluate
from shot_level_check import shot_terms, unit

W = 0.2


def speech_mask(text):
    """'/video' -> boolean per step: not the 'no speech' placeholder (the most frequent text row of the dataset)."""
    counts = Counter()
    for x in text.values():
        counts.update({r.tobytes() for r in x})
    ph = np.frombuffer(counts.most_common(1)[0][0], dtype=np.float32)
    return {k: ~np.all(x == ph, axis=1) for k, x in text.items()}


def speech_shot_gc(text, shot, speech):
    """Text shot GC from the speech steps only; shots without speech -> median of the speech shots (neutral)."""
    ids, inv = np.unique(shot, return_inverse=True)
    x = unit(text)
    has = np.array([speech[inv == i].any() for i in range(len(ids))])
    if has.sum() < 2:
        return np.full(len(shot), 0.5)
    S = unit(np.stack([x[(inv == i) & speech].mean(0) for i in np.flatnonzero(has)]))
    gc = np.log(np.exp(-2 * (2 - 2 * (S @ S.T))).mean(1))
    full = np.full(len(ids), np.median(gc))
    full[has] = gc
    return norm01(full)[inv]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    (fv, _), (ft, _) = FEATS['mosu']
    hv = h5py.File(f'data/interim/eccv16_dataset_mosu_{fv}.h5', 'r')
    with h5py.File(f'data/interim/eccv16_dataset_mosu_{ft}.h5', 'r') as h:
        text = {'/' + k: h[k]['features'][...] for k in h}
    speech = speech_mask(text)
    splits = json.load(open('data/interim/splits/mosu_splits.json'))
    keys = sorted({k for s in splits for k in s['test_keys']})

    pre = {}
    for k in keys:
        kk = '/' + k
        shot = np.searchsorted(hv[k]['change_points'][:, 1], hv[k]['picks'][...])
        _, inv = np.unique(shot, return_inverse=True)
        sp = speech[kk].astype(float)
        pre[kk] = {'shot': shot, 'inv': inv, 'vis': shot_terms(hv[k]['features'][...], shot, ks=(2,)),
                   'txt': shot_terms(text[kk], shot, ks=(2,)),
                   'txt_speech_gc': speech_shot_gc(text[kk], shot, speech[kk]),
                   'speech_share': (np.bincount(inv, weights=sp) / np.bincount(inv))[inv], 'speech': sp}
    n_shots = [len(np.unique(p['shot'])) for p in pre.values()]
    print(f'MoSu: {len(keys)} distinct test videos, shots per video {min(n_shots)}-{max(n_shots)} '
          f'(median {int(np.median(n_shots))}), speech on {np.mean([p["speech"].mean() for p in pre.values()]):.0%} of steps',
          flush=True)

    cache = pickle.load(open('text_exp_logs/adaptive_gc_mosu.pkl', 'rb'))
    per_video = {}
    per_seed = {}
    for seed in args.seeds:
        for s in range(5):
            cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
            for k in splits[s]['test_keys']:
                kk, v, p = '/' + k, hv[k], pre['/' + k]
                fixed = 0.7 * norm01(terms(cv[kk], *HYBRID[0], 1.0)) + 0.3 * norm01(terms(ct[kk], *HYBRID[1], 1.0))
                inv = p['inv']
                pooled = norm01(np.bincount(inv, weights=fixed)[inv] / np.bincount(inv)[inv])
                short = 1 - p['vis']['length']
                rows = {
                    'base  | hybrid + text': fixed,
                    'base  | + 0.2 text shot GC (PRE-SPECIFIED)': fixed + W * p['txt']['GC'],
                    'base  | + 0.2 text shot GC, speech steps only': fixed + W * p['txt_speech_gc'],
                    'base  | + 0.2 shot speech share (control)': fixed + W * p['speech_share'],
                    'base  | + 0.2 short shots (control)': fixed + W * short,
                    'base  | + 0.2 pooled frame score (control)': fixed + W * pooled,
                    'base  | + 0.2 visual shot LD (exploratory)': fixed + W * p['vis']['LD k2'],
                    'base  | + 0.2 visual shot GC (exploratory)': fixed + W * p['vis']['GC'],
                    'alone | text shot GC': p['txt']['GC'],
                    'alone | text shot GC, speech steps only': p['txt_speech_gc'],
                    'alone | shot speech share': p['speech_share'],
                    'alone | step speech presence': p['speech'],
                    'alone | short shots': short,
                    'alone | visual shot LD': p['vis']['LD k2'],
                    'alone | visual shot GC': p['vis']['GC'],
                }
                for lb, score in rows.items():
                    tau = evaluate(v, norm01(score))[1]
                    per_video.setdefault(lb, {}).setdefault(kk, []).append(tau)
                    per_seed.setdefault(lb, {}).setdefault(seed, []).append(tau)
        print(f'seed {seed} done', flush=True)

    ref = 'base  | hybrid + text'
    ks = sorted(per_video[ref])
    print(f'\n== MoSu: mean tau over seeds {args.seeds}; Wilcoxon vs base on {len(ks)} distinct videos')
    for lb in per_seed:
        m = [np.nanmean(x) for x in per_seed[lb].values()]
        d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in ks])
        d = d[~np.isnan(d)]
        test = '' if lb == ref else f'   dtau {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.3g}'
        print(f'   {lb:46s} tau {np.mean(m):+.4f}{test}', flush=True)


if __name__ == '__main__':
    main()
