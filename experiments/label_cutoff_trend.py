"""Paired test of the cut-off trend: does typicality minus rarity shrink on the SAME videos when fewer frames count as
important? Cut-offs loose -> strict. TVSum: grade >= 2,3,4,5 per annotator (54/28/12/4% of frames). SumMe, MoSu, VideoXum:
top 50/30/15/5% of the video's mean label curve (ties not split, so shares can be smaller). MoSu / VideoXum: the same 600
random videos as label_cutoff_other.py. Main statistic: (typ-rar at loosest) - (typ-rar at strictest), Wilcoxon.
Usage: PYTHONPATH=. python experiments/label_cutoff_trend.py tvsum|summe|mosu|videoxum"""
import sys, h5py, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon, rankdata
from few_shot_calibration import DATA, recipes
from label_format_check import rank_tau
name = sys.argv[1]; R = []; SH = []
with h5py.File(DATA[name]) as f:
    ks = sorted(f); ks = ks if len(ks) <= 50 else np.random.default_rng(0).permutation(ks)[:600]
    for k in ks:
        v = f[k]; r = recipes(v); X = np.stack([gaussian_filter1d(r[n] + .05, 1) for n in ('typicality', 'rarity')]); T = X.shape[1]
        if name == 'tvsum': U = [(v['user_scores'][...] > c / 5 - .1).astype(float) for c in (2, 3, 4, 5)]
        else:
            g = rankdata(v['gtscore'][...].astype(float)[:T]); U = [(g > np.quantile(g, 1 - q)).astype(float)[None] for q in (.5, .3, .15, .05)]
        t = [rank_tau(X, u) if ((u.sum(1) > 0) & (u.sum(1) < T)).any() else [np.nan] * 2 for u in U]
        R.append(t); SH.append([u.mean() for u in U])
R = np.array(R, float); ok = np.isfinite(R).all((1, 2)); D = R[..., 0] - R[..., 1]
for i in range(4):
    o = np.isfinite(D[:, i]); d = D[o, i]
    print(f'{name:9s} cut {i+1} share {np.mean(SH, 0)[i]:.2f} n {o.sum():3d} typ {R[o,i,0].mean():.3f} rar {R[o,i,1].mean():.3f} diff {d.mean():+.3f} p {wilcoxon(d).pvalue:.2g}')
s = D[ok, 0] - D[ok, 3]; print(f'{name:9s} TREND loosest - strictest {s.mean():+.3f}, shifts to rarity on {np.mean(s > 0):.2f} of {ok.sum()} videos, p {wilcoxon(s).pvalue:.2g}')
