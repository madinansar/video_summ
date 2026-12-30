"""Aggregate results_table_{name}.pkl -> one row per recipe with all metrics (standard protocol + distinct-video tau).

Standard: mean over test videos of a split -> mean over splits -> mean ± std over seeds.
Distinct: per video mean over every model that held it out -> mean over distinct videos.
Wilcoxon (distinct videos, per-video tau) vs trained CTVSUM visual.
"""
import pickle

import numpy as np
from scipy.stats import wilcoxon

METRICS = ('F1', 'tau', 'rho', 'mAP@5', 'shot AP')
REF = 'CTVSUM visual (trained, paper)'


def aggregate(name):
    D = pickle.load(open(f'text_exp_logs/results_table_{name}.pkl', 'rb'))
    rows = list(next(iter(next(iter(D.values())).values())))
    seeds = sorted({sd for sd, _ in D})
    out = {}
    per_video = {}
    for lb in rows:
        per_seed = []
        for sd in seeds:
            split_means = [np.nanmean([D[(sd, s)][k][lb][1:] for k in D[(sd, s)]], axis=0)
                           for (a, s) in D if a == sd]
            per_seed.append(np.mean(split_means, axis=0))
        per_seed = np.array(per_seed)
        pv = {}
        for (sd, s), vids in D.items():
            for k, r in vids.items():
                pv.setdefault(k, []).append(r[lb][1:])
        pv = {k: np.nanmean(v, axis=0) for k, v in pv.items()}
        per_video[lb] = pv
        out[lb] = {'group': next(iter(next(iter(D.values())).values()))[lb][0],
                   'mean': per_seed.mean(0), 'std': per_seed.std(0),
                   'distinct': np.nanmean(np.array(list(pv.values())), axis=0), 'n_distinct': len(pv)}
    ks = sorted(per_video[REF])
    ref = np.array([per_video[REF][k][1] for k in ks])
    for lb in rows:
        x = np.array([per_video[lb][k][1] for k in ks])
        d = x - ref
        ok = np.isfinite(d)
        out[lb]['p_vs_ctvsum'] = wilcoxon(d[ok]).pvalue if lb != REF and np.any(d[ok] != 0) else np.nan
        out[lb]['better_vs_ctvsum'] = np.mean(d[ok] > 0) if lb != REF else np.nan
    return out, seeds


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:]:
        out, seeds = aggregate(name)
        print(f'\n== {name} (seeds {seeds})')
        for lb, r in out.items():
            m = r['mean']
            print(f'   {lb:62s} F1 {m[0]:6.2%} tau {m[1]:.4f}±{r["std"][1]:.4f} rho {m[2]:.4f} mAP5 {m[3]:.3f} '
                  f'shotAP {m[4]:.3f} | distinct tau {r["distinct"][1]:.4f} F1 {r["distinct"][0]:.2%} '
                  f'p {r["p_vs_ctvsum"]:.2g}')
