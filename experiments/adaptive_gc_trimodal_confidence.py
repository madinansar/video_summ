"""Agreement / confidence-weighted fusion of visual, text and audio scores (unsupervised, no training). SumMe, MoSu.

Per dataset the three component scores are those of its nested pick in the audio grid (adaptive_gc_grid_audio.py):
  SumMe  visual raw LD * trained-soft GC   text trained LD * raw GC       audio LD * GC
  MoSu   visual raw LD * raw GC            text trained LD * trained GC   audio GC
Each norm01. Fusions (weights / rules fixed beforehand), compared with the fixed 0.6 / 0.2 / 0.2:
  equal               1/3 each
  consensus           per video, w_m = max(0, mean Spearman of m with the other two) + 0.05, normalised
  confidence          per video, w_m = mean of the top 15% of m minus the mean of the rest (peaked = confident)
  prior x confidence  0.6 / 0.2 / 0.2 times confidence, normalised
  frame agreement     mean_m s_m - 0.5 * std_m s_m (frames where the modalities disagree are penalised)
  rank product        geometric mean of the per-modality percentile ranks
Mean tau over 5 seeds (± std) and per-video Wilcoxon vs the fixed fusion; also the per-video weights on average.

Usage: PYTHONPATH=. python experiments/adaptive_gc_trimodal_confidence.py [--names summe mosu] [--seeds 0 1 2 3 4]
"""
import argparse
import json
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr, wilcoxon

from adaptive_gc_audio_fusion import audio_terms
from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import FEATS, norm01, terms
from adaptive_gc_grid_audio import soft_weights
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel

RECIPE = {'summe': (('raw', 'trained-soft', 0), ('trained', 'raw', 0), 'LD*GC'),
          'mosu': (('raw', 'raw', 0), ('trained', 'trained', 0), 'GC')}
PRIOR = np.array([0.6, 0.2, 0.2])


def contrast(s):
    q = np.quantile(s, 0.85)
    return max(s[s >= q].mean() - s[s < q].mean(), 1e-6) if (s < q).any() else 1e-6


def fusions(S):
    """S: (3, T) component scores in [0, 1] -> {name: fused score}, {name: weights}."""
    out, ws = {}, {}
    out['fixed 0.6/0.2/0.2'] = PRIOR @ S
    out['equal 1/3'] = S.mean(0)
    rho = np.nan_to_num(np.array([[spearmanr(S[i], S[j])[0] if i != j else 0 for j in range(3)] for i in range(3)]))
    w = np.maximum(0, rho.sum(1) / 2) + 0.05
    ws['consensus'] = w / w.sum()
    w = np.array([contrast(s) for s in S])
    ws['confidence'] = w / w.sum()
    w = PRIOR * ws['confidence']
    ws['prior x confidence'] = w / w.sum()
    for n, w in ws.items():
        out[n] = w @ S
    out['frame agreement'] = S.mean(0) - 0.5 * S.std(0)
    P = np.array([rankdata(s) / len(s) for s in S])
    out['rank product'] = np.exp(np.log(P).mean(0))
    return out, ws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['summe', 'mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    for name in args.names:
        (fv, _), (ft, _) = FEATS[name]
        vr, tr, an = RECIPE[name]
        aud, w_soft = audio_terms(name), soft_weights(name)
        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        per_seed, per_video, wsum = {}, {}, {}
        for seed in args.seeds:
            for s in range(5):
                cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
                if name == 'mosu':
                    from adaptive_gc_mosu_exp import evaluate
                    hf = h5py.File(f'data/interim/eccv16_dataset_mosu_{fv}.h5', 'r')
                    keys = ['/' + k for k in json.load(open('data/interim/splits/mosu_splits.json'))[s]['test_keys']]
                    ev_one = lambda k, sc: evaluate(hf[k[1:]], sc)[1]
                else:
                    from datasets import DPLDatasetRand
                    cfg = make_cfg(name, s, fv, 'soft')
                    ev = AdaptiveGCLitModel(cfg, cfg.hparams)
                    ev.on_test_start()
                    vids = {v.name: v for v in DPLDatasetRand(cfg.data, 'test').test_data}
                    keys = list(vids)

                    def ev_one(k, sc):
                        ev.evaluate_scores(vids[k], torch.tensor(sc))
                        return ev.tau_list[-1]
                for k in keys:
                    V = norm01(terms(cv[k], *vr, w_soft[k]))
                    T = norm01(terms(ct[k], *tr, 1.0))
                    if aud[k] is None:                         # no audio track: visual + text only
                        cand = {lb: 0.75 * V + 0.25 * T for lb in fusions(np.stack([V, T, T]))[0]}
                    else:
                        cand, ws = fusions(np.stack([V, T, norm01(aud[k][an])]))
                        for n, w in ws.items():
                            wsum.setdefault(n, []).append(w)
                    for lb, sc in cand.items():
                        t = ev_one(k, sc)
                        per_seed.setdefault(lb, {}).setdefault(seed, []).append(t)
                        per_video.setdefault(lb, {}).setdefault(k, []).append(t)
            print(f'{name} seed {seed} done', flush=True)
        print(f'\n== {name}: tri-modal fusion of the nested-pick components; mean tau over seeds (± std); '
              f'per-video Wilcoxon vs fixed')
        ref = 'fixed 0.6/0.2/0.2'
        for lb in per_seed:
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            line = f'   {lb:22s} tau {np.mean(m):.4f} ± {np.std(m):.4f}'
            if lb != ref:
                d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[ref][k]) for k in per_video[lb]])
                d = d[~np.isnan(d)]
                line += f'   d {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue:.2g} (n {len(d)})'
                if lb in wsum:
                    line += '   mean weights v/t/a ' + '/'.join(f'{x:.2f}' for x in np.mean(wsum[lb], 0))
            print(line, flush=True)


if __name__ == '__main__':
    main()
