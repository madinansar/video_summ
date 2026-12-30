"""Exploratory follow-up of label_format_check.py (decided after seeing the flip): why does binarized TVSum prefer rarity?
1 cut-off: label = score >= c for c = 2..5 (c = 2 separates the worst frames, c = 5 the best), no shots involved
2 shot length: does 'shorter shot = higher score' (no content) explain tau on the 15% knapsack summaries?
3 the 15% summary without the length effect: per shot, tau-like comparison at equal length is approximated by partial
  correlation of score and label given log shot length (Spearman), averaged over annotators
Usage: PYTHONPATH=. python experiments/label_threshold_check.py"""
import h5py, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata, wilcoxon
from few_shot_calibration import recipes, untrained_ld_gc
from label_format_check import rank_tau
from adaptive_gc_grid import norm01
z = lambda a: (rankdata(a) - rankdata(a).mean()) / (rankdata(a).std() + 1e-12)
def partial(x, y, c):
    x, y, c = z(x), z(y), z(c); a, b, g = (x*y).mean(), (x*c).mean(), (y*c).mean()
    return (a - b*g) / np.sqrt(max((1-b*b)*(1-g*g), 1e-9))
def load(name):
    out = []
    with h5py.File(f'data/interim/eccv16_dataset_{name}_google_pool5.h5') as f:
        for k in f:
            v = f[k]; cps = v['change_points'][...]; T = len(v['picks'])
            sh = np.searchsorted(cps[:, 1], v['picks'][...]); L = (cps[:, 1] - cps[:, 0] + 1)[sh].astype(float)
            ld, gc = untrained_ld_gc(v['features'][...]); r = recipes(v)
            out.append(dict(S={'typicality': r['typicality'], 'rarity': r['rarity'], 'frame LD': ld, 'frame LDxGC': norm01(ld*gc), 'frame GC': gc, 'short shot': norm01(-L)}, L=L,
                            us=v['user_summary'][...][:, ::15][:, :T], sc=v['user_scores'][...] if name == 'tvsum' else None))
    return out
def row(D, lab, name):
    names = list(D[0]['S']); X = np.array([[rank_tau(gaussian_filter1d(d['S'][n] + .05, 1)[None], lab(d))[0] for n in names] for d in D])
    ok = np.isfinite(X).all(1); X = X[ok]; dlt = X[:, 0] - X[:, 1]
    print(f'{name:28s} n {ok.sum():2d} share {np.mean([lab(d).mean() for d in D]):.2f}  ' + '  '.join(f'{n} {m:+.3f}' for n, m in zip(names, X.mean(0))) + f'  | typ-rar {dlt.mean():+.3f} better {np.mean(dlt>0):.2f} p {wilcoxon(dlt).pvalue:.2g}', flush=True)
TV, SM = load('tvsum'), load('summe')
for c in (2, 3, 4, 5): row(TV, lambda d: (d['sc'] > c/5 - .1).astype(float), f'TVSum score >= {c}')
row(TV, lambda d: d['us'], 'TVSum 15% knapsack'); row(SM, lambda d: d['us'], 'SumMe annotator selections')
for nm, D in (('TVSum 15% knapsack', TV), ('SumMe', SM)):
    P = np.array([[np.mean([partial(d['S'][n], u, d['L']) for u in d['us'] if 0 < u.sum() < len(u)]) for n in ('typicality', 'rarity')] for d in D])
    e = P[:, 0] - P[:, 1]; print(f'partial Spearman given shot length, {nm}: typicality {P[:,0].mean():+.3f} rarity {P[:,1].mean():+.3f} p {wilcoxon(e).pvalue:.2g}')
