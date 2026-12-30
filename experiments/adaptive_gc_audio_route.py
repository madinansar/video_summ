"""Can audio statistics tell, per video, when to reward rare (audio LD) instead of typical (audio GC) sound? MoSu.

On average audio GC helps and audio LD hurts on MoSu, but videos with one loud event (a spike in the sound track) might
be the exception. Per test video (tau averaged over 5 seeds x the splits it is tested in):
  label   hybrid + text + 0.2 audio LD  beats  hybrid + text + 0.2 audio GC
  stats   video_stats.py on the AST audio features (wvar_cv = share of the variance in one window, dist_kurt /
          dist_zmax / top10 = heavy-tailed distance to the average sound), log length
A. AUC of each statistic for the label, permutation p for the best of them (multiple comparisons), and a
   leave-one-video-out logistic router on all statistics (uses labels: an upper estimate).
B. Unsupervised soft switch fixed beforehand: s = percentile rank of the audio statistic over the dataset's videos,
   audio term = s * LD + (1 - s) * GC (spikier sound -> more weight on rare sound), for wvar_cv and dist_kurt;
   compared with always-GC by per-video Wilcoxon.

Usage: PYTHONPATH=. python experiments/adaptive_gc_audio_route.py [--seeds 0 1 2 3 4]
"""
import argparse
import json
import pickle

import h5py
import numpy as np
from scipy.stats import rankdata, wilcoxon

from adaptive_gc_audio_fusion import audio_terms
from adaptive_gc_grid import FEATS, HYBRID, norm01, terms
from adaptive_gc_mosu_exp import evaluate
from adaptive_gc_route_auc import auc, logistic
from video_stats import video_stats

STATS = ['wvar_cv', 'dist_kurt', 'dist_zmax', 'top10', 'dist_var']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    (fv, _), (ft, _) = FEATS['mosu']
    aud = audio_terms('mosu')
    fa = h5py.File('data/interim/eccv16_dataset_mosu_ast.h5', 'r')
    keys = ['/' + k for k in fa]
    st = {k: video_stats(fa[k[1:]]['features'][...]) for k in keys}
    X_all = {k: [st[k][s] for s in STATS] + [np.log(len(aud[k]['LD']))] for k in keys}
    pct = {s: dict(zip(keys, rankdata([st[k][s] for k in keys]) / len(keys))) for s in ('wvar_cv', 'dist_kurt')}

    cache = pickle.load(open('text_exp_logs/adaptive_gc_mosu.pkl', 'rb'))
    splits = json.load(open('data/interim/splits/mosu_splits.json'))
    hf = h5py.File(f'data/interim/eccv16_dataset_mosu_{fv}.h5', 'r')
    vals = {}
    for seed in args.seeds:
        for s in range(5):
            cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
            for k in ['/' + x for x in splits[s]['test_keys']]:
                base = 0.6 * norm01(terms(cv[k], *HYBRID[0], 1.0)) + 0.2 * norm01(terms(ct[k], *HYBRID[1], 1.0))
                a = aud[k]
                cand = {'audio GC': a['GC'], 'audio LD': a['LD']}
                for sn in pct:
                    w = pct[sn][k]
                    cand[f'switch by {sn}'] = w * norm01(a['LD']) + (1 - w) * norm01(a['GC'])
                for lb, at in cand.items():
                    vals.setdefault(lb, {}).setdefault(k, []).append(evaluate(hf[k[1:]], base + 0.2 * norm01(at))[1])
        print(f'seed {seed} done', flush=True)
    tested = sorted(vals['audio GC'])
    tau = {lb: np.array([np.nanmean(vals[lb][k]) for k in tested]) for lb in vals}
    y = (tau['audio LD'] > tau['audio GC']).astype(int)
    X = np.nan_to_num(np.array([X_all[k] for k in tested]))
    names = STATS + ['log length']
    print(f'\n== MoSu, {len(tested)} test videos: audio LD beats audio GC on {y.mean():.2f} of them '
          f'(tau GC {tau["audio GC"].mean():.4f}, LD {tau["audio LD"].mean():.4f}, '
          f'oracle {np.maximum(tau["audio GC"], tau["audio LD"]).mean():.4f})')
    a_ = np.array([auc(X[:, j], y) for j in range(X.shape[1])])
    strength = np.maximum(a_, 1 - a_)
    rng = np.random.default_rng(0)
    null = [max(max(auc(X[:, j], yp), 1 - auc(X[:, j], yp)) for j in range(X.shape[1]))
            for yp in (rng.permutation(y) for _ in range(1000))]
    for j in np.argsort(-strength):
        print(f'   audio {names[j]:12s} AUC {strength[j]:.3f} ({"high" if a_[j] > 0.5 else "low"} -> LD wins)')
    print(f'   best of {len(names)}: permutation p {np.mean(np.array(null) >= strength.max()):.3f}')
    pred = np.array([logistic(np.delete(X, i, 0), np.delete(y, i))(X[i:i + 1])[0] for i in range(len(y))])
    routed = np.where(pred == 1, tau['audio LD'], tau['audio GC'])
    d = routed - tau['audio GC']
    print(f'   LOO logistic router (supervised upper estimate): accuracy {np.mean(pred == y):.2f} '
          f'(majority {max(y.mean(), 1 - y.mean()):.2f}); tau {routed.mean():.4f} vs always GC '
          f'{tau["audio GC"].mean():.4f}, p {wilcoxon(d).pvalue if np.any(d) else 1.0:.2g}')
    print('-- unsupervised soft switch (fixed beforehand) vs always audio GC, per-video Wilcoxon')
    for lb in [x for x in tau if x.startswith('switch')]:
        d = tau[lb] - tau['audio GC']
        print(f'   {lb:22s} tau {tau[lb].mean():.4f}   d {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, '
              f'p {wilcoxon(d).pvalue:.2g}')


if __name__ == '__main__':
    main()
