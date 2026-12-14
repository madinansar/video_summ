"""Nested selection (same rule as nested_tvsum.py) with the LLM-saliency add-on excluded, from the cached per-video
tau / rho of every candidate (text_exp_logs/nested_{name}_taus.pkl). tau/rho only (F1 needs the full evaluator)."""
import json, os, pickle, sys
import numpy as np
from scipy.stats import wilcoxon
sys.argv = sys.argv[:1]
import nested_tvsum as N

for name in ['tvsum', 'summe']:
    os.environ['NESTED_NAME'] = name
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    E = pickle.load(open(f'text_exp_logs/nested_{name}_taus.pkl', 'rb'))
    S = N.ADDONS.index('saliency')
    every = list(range(len(N.CANDS)))
    no_sal = [i for i, (f, a) in enumerate(N.CANDS) if a[S] == 0]
    sal_only = [i for i, (f, a) in enumerate(N.CANDS) if a[S] == 1]

    def pick(seed, s, allowed):
        test = set(splits[s]['test_keys'])
        val = [E[(seed, j)]['/' + k][:, 0] for j in range(5) if j != s for k in splits[j]['test_keys'] if k not in test]
        m = np.nanmean(val, axis=0)
        return allowed[int(np.nanargmax(m[allowed]))]

    seeds = sorted({sd for sd, _ in E})
    out, pervid, picks = {}, {}, {}
    for lb, allowed in [('full grid (main, with saliency)', every), ('full grid WITHOUT saliency', no_sal)]:
        per_seed = []
        for sd in seeds:
            sp = []
            for s in range(5):
                i = pick(sd, s, allowed)
                picks.setdefault(lb, []).append(i)
                tr = np.array([E[(sd, s)]['/' + k][i] for k in splits[s]['test_keys']])
                sp.append(tr.mean(0))
                for k, x in zip(splits[s]['test_keys'], tr):
                    pervid.setdefault(lb, {}).setdefault(k, []).append(x[0])
            per_seed.append(np.mean(sp, 0))
        per_seed = np.array(per_seed)
        out[lb] = per_seed
        print(f'{name:6s} {lb:34s} tau {per_seed[:,0].mean():.4f} ± {per_seed[:,0].std():.4f}  rho {per_seed[:,1].mean():.4f}')
    ks = sorted(pervid['full grid WITHOUT saliency'])
    a = np.array([np.mean(pervid['full grid WITHOUT saliency'][k]) for k in ks])
    b = np.array([np.mean(pervid['full grid (main, with saliency)'][k]) for k in ks])
    d = a - b
    print(f'{name:6s} without - with saliency: dtau {d.mean():+.4f}, better on {np.mean(d>0):.2f}, worse on {np.mean(d<0):.2f}, '
          f'Wilcoxon p {wilcoxon(d).pvalue if np.any(d) else float("nan"):.3g} ({len(ks)} distinct videos)')
    u, c = np.unique(picks['full grid WITHOUT saliency'], return_counts=True)
    for i, n in sorted(zip(u, c), key=lambda x: -x[1])[:4]:
        print(f'        {n:2d}x  {N.label(N.CANDS[i])}')
    del sys.modules['nested_tvsum']; import importlib; N = importlib.import_module('nested_tvsum')
