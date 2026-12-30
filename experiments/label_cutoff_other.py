"""Exploratory: does the preferred family move from typicality to rarity with a stricter cut-off on MoSu / VideoXum too?
MoSu: one graded curve per video; label = top q share of frames. VideoXum: 10 binary annotators; label = the share of
annotators who kept a frame, cut at top q, and the benchmark's own binary labels. 600 random videos each (seed 0).
Same untrained visual families as few_shot_calibration.py. Usage: PYTHONPATH=. python experiments/label_cutoff_other.py mosu|videoxum"""
import sys, h5py, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon, kendalltau, rankdata
from few_shot_calibration import DATA, recipes
from label_format_check import rank_tau
name = sys.argv[1]; rows = {}
with h5py.File(DATA[name]) as f:
    ks = sorted(f); v = f[ks[0]]; print(name, len(ks), {k: v[k].shape for k in v}, flush=True)
    share = []; sh_tau = []
    for k in np.random.default_rng(0).permutation(ks)[:600]:
        v = f[k]
        try: r = recipes(v)
        except Exception as e: print('skip', k, repr(e)[:80]); continue
        X = np.stack([gaussian_filter1d(r[n] + .05, 1) for n in ('typicality', 'rarity')]); T = X.shape[1]
        g = v['gtscore'][...].astype(float)[:T]
        if len(g) != T or g.std() == 0: continue
        T_ = {'graded (gtscore)': [kendalltau(g, x)[0] for x in X]}
        for q in (.5, .3, .15, .05):
            rk = rankdata(g); u = (rk > np.quantile(rk, 1 - q)).astype(float)
            if 0 < u.sum() < T: T_[f'top {q:.0%}'] = rank_tau(X, u[None]); share.append((q, u.mean()))
        if 'user_summary' in v:
            us = v['user_summary'][...]; us = us if us.shape[1] == T else us[:, v['picks'][...]] if us.shape[1] > v['picks'][-1] else None
            if us is not None: T_['annotators 0/1'] = rank_tau(X, us.astype(float)); share.append(('ann', us.mean()))
        for a, t in T_.items(): rows.setdefault(a, []).append(t)
for a, t in rows.items():
    t = np.array(t); t = t[np.isfinite(t).all(1)]; d = t[:, 0] - t[:, 1]
    print(f'{name:9s} {a:18s} n {len(t):3d} typicality {t[:,0].mean():+.3f} rarity {t[:,1].mean():+.3f} typ-rar {d.mean():+.3f} better {np.mean(d>0):.2f} p {wilcoxon(d).pvalue:.2g}')
print({str(q): round(float(np.mean([s for p, s in share if p == q])), 3) for q in dict.fromkeys(p for p, _ in share)})
