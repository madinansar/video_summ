"""Leave-one-component-out nested selection (report Section 'Component ablation').

For each component fixed by the method design (not by the picks), drop every candidate of the 14,208-recipe grid of
nested_tvsum.py that uses it, rerun nested selection on the rest (same protocol: pick on the other splits' test videos
not in split s's test set), and compare with the full grid. Uses the cached exact tau / rho of every candidate
(text_exp_logs/nested_{name}_taus.pkl, |diff| 3e-8 vs the evaluator), so nothing is retrained and no F1 is computed.

tau / rho = mean over seeds of the mean over the 5 splits' test videos (as nested_tvsum.log).
p = two-sided Wilcoxon on distinct test videos (tau averaged over seeds and splits per video) vs the full grid.
'in picks' = how many of the 25 full-grid picks use the component.

Usage: .venv/bin/python component_ablation.py      (TVSum and SumMe; log text_exp_logs/component_ablation.log,
       LaTeX table ../../slides&reports/nested_figures/component_ablation.tex)
"""
import json
import os
import pickle

import numpy as np
from scipy.stats import wilcoxon

from nested_tvsum import CANDS


def has(r, i, val):
    return r is not None and r[i] == val


def unq(c):
    (v, t, _), _ = c
    return bool(v[2]) or bool(t and t[2])


def trained(c):                                       # any CTVSUM-trained frame term (UNQ only exists trained)
    (v, t, _), _ = c
    return any(has(r, 0, 'trained') or has(r, 1, 'trained') or bool(r and r[2]) for r in (v, t))


def raw(c):                                           # any untrained frame LD / GC
    (v, t, _), _ = c
    return any(has(r, 0, 'raw') or has(r, 1, 'raw') for r in (v, t))


def text(c):                                          # caption stream: frame text terms or text shot terms
    (_, t, _), a = c
    return t is not None or bool(a[2] or a[3])


def frame_gc(c):
    (v, t, _), _ = c
    return any(r is not None and r[1] != 'none' for r in (v, t))


COMPONENTS = [                                        # (label, predicate); first block = pre-specified in the report
    ('UNQ (visual and text)', unq),
    ('trained terms (no CTVSUM training)', trained),
    ('untrained frame LD / GC', raw),
    ('text modality (frame + shot)', text),
    ('all shot terms', lambda c: any(c[1][:4])),
    ('LLM saliency', lambda c: bool(c[1][4])),
    ('all language (text + saliency)', lambda c: text(c) or bool(c[1][4])),
    ('--', None),
    ('frame GC', frame_gc),
    ('all GC (frame + shot)', lambda c: frame_gc(c) or bool(c[1][0] or c[1][2])),
    ('shot GC (visual + text)', lambda c: bool(c[1][0] or c[1][2])),
    ('shot LD (visual + text)', lambda c: bool(c[1][1] or c[1][3])),
    ('visual shot terms', lambda c: bool(c[1][0] or c[1][1])),
    ('text shot terms', lambda c: bool(c[1][2] or c[1][3])),
    ('visual shot GC', lambda c: bool(c[1][0])),
    ('visual shot LD', lambda c: bool(c[1][1])),
    ('text shot GC', lambda c: bool(c[1][2])),
    ('text shot LD', lambda c: bool(c[1][3])),
]


def run(name, w):
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    E = pickle.load(open(f'text_exp_logs/nested_{name}_taus.pkl', 'rb'))
    seeds = sorted({sd for sd, _ in E})
    # validation tau of every candidate per (seed, split), computed once
    V = {}
    for (sd, s) in E:
        test = set(splits[s]['test_keys'])
        V[(sd, s)] = np.nanmean([E[(sd, j)]['/' + k][:, 0] for j in range(5) if j != s
                                 for k in splits[j]['test_keys'] if k not in test], axis=0)

    def evaluate(allowed):
        allowed = np.asarray(allowed)
        per_seed, per_vid, picks = {sd: [] for sd in seeds}, {}, []
        for (sd, s) in sorted(E):
            i = allowed[int(np.nanargmax(V[(sd, s)][allowed]))]
            picks.append(i)
            for k in splits[s]['test_keys']:
                tr = E[(sd, s)]['/' + k][i]
                per_seed[sd].append(tr)
                per_vid.setdefault(k, []).append(tr)
        r = np.array([np.mean(per_seed[sd], 0) for sd in seeds])            # (seeds, 2)
        return r, {k: np.mean(x, 0) for k, x in per_vid.items()}, picks

    every = list(range(len(CANDS)))
    full_r, full_v, full_picks = evaluate(every)
    ks = sorted(full_v)
    ft = np.array([full_v[k][0] for k in ks])
    w(f'\n== {name}: {len(CANDS)} candidates, {len(E)} (seed, split) models, {len(ks)} distinct test videos')
    w(f'   {"removed component":38s} {"left":>6s} {"tau":>16s} {"rho":>7s} {"dtau":>8s} {"better":>6s} '
      f'{"p":>8s} {"in picks":>8s}')
    w(f'   {"none (full grid)":38s} {len(every):6d} {full_r[:, 0].mean():.4f} ± {full_r[:, 0].std():.4f} '
      f'{full_r[:, 1].mean():.4f}')
    rows = [('none (full grid)', len(every), full_r, 0.0, np.nan, np.nan, np.nan)]
    for lb, f in COMPONENTS:
        if f is None:
            w('   ' + '-' * 100)
            continue
        allowed = [i for i, c in enumerate(CANDS) if not f(c)]
        r, pv, _ = evaluate(allowed)
        d = np.array([pv[k][0] for k in ks]) - ft
        p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
        n_in = sum(f(CANDS[i]) for i in full_picks)
        dt = r[:, 0].mean() - full_r[:, 0].mean()
        w(f'   {lb:38s} {len(allowed):6d} {r[:, 0].mean():.4f} ± {r[:, 0].std():.4f} {r[:, 1].mean():.4f} '
          f'{dt:+8.4f} {np.mean(d > 0):6.2f} {p:8.2g} {n_in:5d}/{len(full_picks)}')
        rows.append((lb, len(allowed), r, dt, np.mean(d > 0), p, n_in))
    # full metrics (F1 from the original evaluator) for the rows reported in the paper's labels table
    for lb, f in [('none (full grid)', None)] + [(lb, f) for lb, f in COMPONENTS if lb in FULL_METRICS]:
        allowed = every if f is None else [i for i, c in enumerate(CANDS) if not f(c)]
        m, check = full_metrics(name, splits, sorted(E), evaluate(allowed)[2], E)
        w(f'   full metrics, removed {lb}: F1 {m[0]:.2%} tau {m[1]:.4f} rho {m[2]:.4f} mAP@5 {m[3]:.3f} '
          f'shotAP {m[4]:.3f}  (|tau - cached| max {check:.1e})')
    return rows


FULL_METRICS = ['LLM saliency']


def full_metrics(name, splits, keys, picks, E):
    """mean over seeds of the mean over test videos of (F1, tau, rho, mAP@5, shot AP) for the given picks."""
    import h5py
    from adaptive_gc_grid import FEATS
    from ctvsum_supervised import evaluate as ev, full_recipe
    from nested_tvsum import ADDONS
    from supervised_weights import to_np
    (fv, _), (ft, _) = FEATS[name]
    cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
    addon = pickle.load(open(f'text_exp_logs/nested_{name}_addons.pkl', 'rb'))
    h5 = h5py.File(f'data/interim/eccv16_dataset_{name}_google_pool5.h5', 'r')
    per_seed, check = {}, 0.0
    for (sd, s), i in zip(keys, picks):
        (v, t, wf), a = CANDS[i]
        pk = {'visual': v, 'text': t, 'w': wf, 'addons': [n for n, on in zip(ADDONS, a) if on]}
        for k in splits[s]['test_keys']:
            m = ev(name, h5[k], full_recipe(pk, to_np(cache[(fv, sd, s)]['/' + k]),
                                            to_np(cache[(ft, sd, s)]['/' + k]), addon['/' + k]))
            check = max(check, abs(m[1] - E[(sd, s)]['/' + k][i][0]))
            per_seed.setdefault(sd, []).append(m)
    return np.mean([np.mean(x, 0) for x in per_seed.values()], 0), check


def latex(res):
    out = [r'\begin{table}[t]', r'\caption{Leave-one-component-out nested selection. $\Delta\tau$ against the full '
           r'grid; $p$: Wilcoxon on distinct test videos.}', r'\begin{center}\small', r'\begin{tabular}{lcccc}',
           r'\toprule', r' & \multicolumn{2}{c}{TVSum} & \multicolumn{2}{c}{SumMe} \\',
           r'Removed & $\tau$ & $\Delta\tau$ ($p$) & $\tau$ & $\Delta\tau$ ($p$) \\', r'\midrule']
    for (lb, _, r1, d1, _, p1, _), (_, _, r2, d2, _, p2, _) in zip(res['tvsum'], res['summe']):
        cell = lambda r, d, p: (f'{r[:, 0].mean():.3f}', '--' if np.isnan(p) else f'{d:+.3f} ({p:.2g})')
        a, b = cell(r1, d1, p1), cell(r2, d2, p2)
        out.append(f'{lb} & {a[0]} & {a[1]} & {b[0]} & {b[1]} \\\\')
    out += [r'\bottomrule', r'\end{tabular}', r'\label{tab:ablation}', r'\end{center}', r'\end{table}']
    return '\n'.join(out).replace('--) ', '-- ')


def main():
    res = {}
    with open('text_exp_logs/component_ablation.log', 'w') as log:
        w = lambda t: (print(t, flush=True), log.write(t + '\n'))
        for name in ('tvsum', 'summe'):
            res[name] = run(name, w)
    tex = '../../slides&reports/nested_figures/component_ablation.tex'
    if os.path.isdir(os.path.dirname(tex)):
        open(tex, 'w').write(latex(res) + '\n')
        print('wrote', tex)


if __name__ == '__main__':
    main()
