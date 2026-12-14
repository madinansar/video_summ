"""Paper figures and tables for the nested recipe selection (nested_tvsum.py caches, no re-evaluation).

  fig_nested_protocol   which videos choose and which grade, per outer split (TVSum)
  fig_nested_components share of the 25 nested picks (5 seeds x 5 splits) that contain each recipe component
  fig_nested_transfer   per fold: where the nested pick ranks among all candidates on the held-out test split
  nested_tables.md / .tex  main results and the most frequent picks
Output: ../../slides&reports/nested_figures/

Usage: .venv/bin/python nested_figures.py
"""
import json
import os
import re

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pickle
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from nested_tvsum import ADDONS, CANDS, label

OUT = '../../slides&reports/nested_figures'
NAMES = {'tvsum': 'TVSum', 'summe': 'SumMe'}
BLUE = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                            'ytick.color': MUTED, 'text.color': INK, 'savefig.dpi': 300, 'font.family': 'sans-serif'})


def load(name):
    E = pickle.load(open(f'text_exp_logs/nested_{name}_taus.pkl', 'rb'))
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    return E, splits


def pool(splits, s):
    test = set(splits[s]['test_keys'])
    return [(j, k) for j in range(5) if j != s for k in splits[j]['test_keys'] if k not in test]


def nested(E, splits):
    """per (seed, split): pick index, mean selection tau of every candidate, mean test (tau, rho) of every candidate."""
    out = {}
    for (sd, s) in sorted(E):
        sel = np.nanmean([E[(sd, j)]['/' + k][:, 0] for j, k in pool(splits, s)], axis=0)
        test = np.nanmean([E[(sd, s)]['/' + k] for k in splits[s]['test_keys']], axis=0)
        out[(sd, s)] = (int(np.nanargmax(sel)), sel, test)
    return out


def components(c):
    """recipe -> set of component names (rows of the heatmap)."""
    (v, t, w), a = c
    comp = {f'Visual LD: {"untrained" if v[0] == "raw" else "trained"}'}
    if v[1] != 'none':
        comp.add(f'Visual GC: {"untrained" if v[1] == "raw" else "trained"}')
    if v[2]:
        comp.add('Visual UNQ')
    if t is None:
        comp.add('No text frame term')
    else:
        comp.add(f'Text LD: {"untrained" if t[0] == "raw" else "trained"}')
        if t[1] != 'none':
            comp.add(f'Text GC: {"untrained" if t[1] == "raw" else "trained"}')
        if t[2]:
            comp.add('Text UNQ')
        comp.add(f'Visual weight {w:.1f}')
    for n, on in zip(ADDONS, a):
        if on:
            comp.add('+ LLM saliency' if n == 'saliency' else f'+ {n[0].upper() + n[1:]}')
    return comp


ROWS = [('Visual frame terms', ['Visual LD: untrained', 'Visual LD: trained', 'Visual GC: untrained',
                                'Visual GC: trained', 'Visual UNQ']),
        ('Text frame terms', ['No text frame term', 'Text LD: untrained', 'Text LD: trained', 'Text GC: untrained',
                              'Text GC: trained', 'Text UNQ']),
        ('Fusion', ['Visual weight 0.6', 'Visual weight 0.7', 'Visual weight 0.8']),
        ('Shot-level and LLM add-ons (+0.2 each)', ['+ Visual shot GC', '+ Visual shot LD', '+ Text shot GC',
                                                    '+ Text shot LD', '+ LLM saliency'])]


SEP = 0.4                                                     # 10 of 25 picks


def fig_protocol(splits, name):
    vids = sorted({k for x in splits for k in x['test_keys']}, key=lambda k: int(k.split('_')[1]))
    M = np.zeros((5, len(vids)))
    for s in range(5):
        sel = {k for _, k in pool(splits, s)}
        for i, k in enumerate(vids):
            M[s, i] = 2 if k in splits[s]['test_keys'] else (1 if k in sel else 0)
    fig, ax = plt.subplots(figsize=(7.0, 1.9))
    ax.imshow(M, cmap=ListedColormap(['#f2f2f2', BLUE[1], BLUE[5]]), aspect='auto', vmin=0, vmax=2)
    for x in np.arange(len(vids) + 1) - 0.5:
        ax.axvline(x, color='white', lw=1.2)
    for y in np.arange(6) - 0.5:
        ax.axhline(y, color='white', lw=2.5)
    ax.set_yticks(range(5), [f'outer split {s + 1}' for s in range(5)])
    ax.set_xticks(range(len(vids)), [k.split('_')[1] for k in vids], fontsize=6)
    ax.set_xlabel(f'{NAMES[name]} video id ({len(vids)} videos appear in some test split)')
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    lab = ['graded: test videos of this split (labels never used to choose)',
           'chooses: other splits\' test videos (recipe = best mean tau here)', 'not used for this split']
    keep = [i for i, v in enumerate((2, 1, 0)) if (M == v).any()]
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE[5], BLUE[1], '#f2f2f2')]
    ax.legend([h[i] for i in keep], [lab[i] for i in keep],
              loc='lower left', bbox_to_anchor=(0, 1.02), ncol=1, frameon=False, fontsize=7.5, handlelength=1.2)
    fig.tight_layout()
    return fig


def fig_components(res):
    labels = [r for _, rs in ROWS for r in rs]
    F = np.array([[np.mean([r in components(CANDS[p]) for p, _, _ in res[n].values()]) for n in NAMES]
                  for r in labels])
    fig, ax = plt.subplots(figsize=(4.4, 6.0))
    cmap = LinearSegmentedColormap.from_list('seq', ['#f7f9fc'] + BLUE)
    ax.imshow(F, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    n = len(next(iter(res.values())))
    for i in range(len(labels)):
        for j in range(len(NAMES)):
            k = int(round(F[i, j] * n))
            ax.text(j, i, f'{k}/{n}' if k else '·', ha='center', va='center', fontsize=8,
                    color='white' if F[i, j] > 0.55 else (INK if k else MUTED))
    ax.set_xticks(range(len(NAMES)), list(NAMES.values()), fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(len(NAMES) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='white', lw=2)
    ax.tick_params(which='minor', length=0)
    y = 0
    for g, rs in ROWS[:-1]:
        y += len(rs)
        ax.axhline(y - 0.5, color=MUTED, lw=1.2)
    # rows that separate the datasets (picks differ by >= SEP of the 25) get a bold label and a marker;
    # the rest (e.g. untrained visual LD, visual shot LD, saliency) are shared by both recipe families
    sep = np.abs(F[:, 0] - F[:, 1]) >= SEP
    for i, t in enumerate(ax.get_yticklabels()):
        if sep[i]:
            t.set_fontweight('bold')
            t.set_color(INK)
            ax.text(len(NAMES) - 0.42, i, '◆', ha='left', va='center', fontsize=7, color=INK)
    ax.set_title(f'Share of the {n} nested picks (5 seeds × 5 splits) containing each component\n'
                 f'◆ bold: differs between datasets by ≥ {round(SEP * n)}/{n} picks; others are shared',
                 fontsize=8, color=MUTED, pad=26)
    fig.tight_layout()
    return fig, labels, F


def fig_transfer(res):
    """per fold: percentile of the nested pick among all candidates, ranked by tau on that fold's held-out test split."""
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    rng = np.random.default_rng(0)
    for y, n in enumerate(NAMES):
        pct = np.array([100 * np.mean(t[:, 0] < t[p, 0]) for p, _, t in res[n].values()])
        ax.scatter(pct, y + rng.uniform(-0.18, 0.18, len(pct)), s=26, color=BLUE[4], edgecolor='white', lw=0.8,
                   zorder=3)
        med = np.median(pct)
        ax.plot([med, med], [y - 0.32, y + 0.32], color=INK, lw=2, zorder=4)
        ax.text(med, y + 0.36, f'median {med:.0f}th', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_yticks(range(len(NAMES)), list(NAMES.values()), fontsize=9)
    ax.set_ylim(-0.6, len(NAMES) - 0.2)
    ax.set_xlim(50, 100)
    ax.set_xlabel(f'Percentile of the nested pick among all {len(CANDS)} recipes,\n'
                  'ranked by tau on the held-out test split (one dot per seed × split)')
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def parse_log(name):
    rows = {}
    for line in open(f'text_exp_logs/nested_{name}.log'):
        m = re.match(r'\s+(.+?)\s+tau ([\d.]+) ± ([\d.]+)\s+rho ([\d.]+) ± ([\d.]+)\s+F1 ([\d.]+)%', line)
        if m:
            rows[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    return rows


def tables(res):
    names = {'trained CTVSUM (visual)': 'CTVSUM (trained, visual)',
             'hybrid + text (pre-specified)': 'Hybrid + text (fixed in advance)',
             'nested: frame grid, w 0.7': 'Nested: frame terms, w = 0.7',
             'nested: frame grid, w nested': 'Nested: frame terms + weight',
             'nested: full grid (main)': 'Nested: full grid (ours)'}
    logs = {n: parse_log(n) for n in NAMES}
    md = ['| Method | ' + ' | '.join(f'{NAMES[n]} tau | {NAMES[n]} rho | {NAMES[n]} F1' for n in NAMES) + ' |',
          '|---|' + '---|' * 3 * len(NAMES)]
    tex = [r'\begin{tabular}{l' + 'ccc' * len(NAMES) + '}', r'\toprule',
           ' & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{NAMES[n]}}}' for n in NAMES) + r' \\',
           'Method & ' + ' & '.join([r'$\tau$ & $\rho$ & F1'] * len(NAMES)) + r' \\', r'\midrule']
    # best value of every column (tau, rho, F1 per dataset) is bold, whichever row it is in
    best = {(n, m): max(round(logs[n][k][m], 3 if m < 4 else 1) for k in names) for n in NAMES for m in (0, 2, 4)}
    for k, lb in names.items():
        mdc, txc = [], []
        for n in NAMES:
            c = logs[n][k]
            for m, s in ((0, f'{c[0]:.3f}'), (2, f'{c[2]:.3f}'), (4, f'{c[4]:.1f}')):
                top = float(s) == best[(n, m)]
                sd = f'{c[1]:.3f}' if m == 0 else None
                mdc.append((f'**{s}**' if top else s) + (f' ± {sd}' if sd else ''))
                txc.append((rf'\textbf{{{s}}}' if top else s) + (rf'{{\scriptsize$\pm${sd}}}' if sd else ''))
        md.append(f'| {lb} | ' + ' | '.join(mdc) + ' |')
        tex.append(lb + ' & ' + ' & '.join(txc) + r' \\')
    tex += [r'\bottomrule', r'\end{tabular}',
            r'% bold = best in column. tau: mean over 5 seeds of the per-split mean, $\pm$ = sd over seeds.']
    md.append('')
    md.append('Recipes picked most often (25 picks = 5 seeds x 5 outer splits; tau = mean on the splits where picked)')
    md.append('')
    for n in NAMES:
        r = res[n]
        u, c = np.unique([p for p, _, _ in r.values()], return_counts=True)
        md += [f'**{NAMES[n]}**', '', '| picked | recipe | selection-pool tau | test tau when picked |', '|---|---|---|---|']
        for i, cnt in sorted(zip(u, c), key=lambda x: -x[1])[:5]:
            sel = np.mean([x[1][i] for x in r.values() if x[0] == i])
            tst = np.mean([x[2][i, 0] for x in r.values() if x[0] == i])
            md.append(f'| {cnt}/{len(r)} | {label(CANDS[i]).replace("raw ", "untrained ")} | {sel:.3f} | {tst:.3f} |')
        md.append('')
    return '\n'.join(md), '\n'.join(tex)


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for n in NAMES:
        E, splits = load(n)
        res[n] = nested(E, splits)
        if n == 'tvsum':
            f = fig_protocol(splits, n)
            for ext in ('pdf', 'png'):
                f.savefig(f'{OUT}/fig_nested_protocol.{ext}', bbox_inches='tight')
    f, labels, F = fig_components(res)
    for ext in ('pdf', 'png'):
        f.savefig(f'{OUT}/fig_nested_components.{ext}', bbox_inches='tight')
    f = fig_transfer(res)
    for ext in ('pdf', 'png'):
        f.savefig(f'{OUT}/fig_nested_transfer.{ext}', bbox_inches='tight')
    md, tex = tables(res)
    open(f'{OUT}/nested_tables.md', 'w').write(md)
    open(f'{OUT}/nested_results.tex', 'w').write(tex)
    print(md)
    for lb, row in zip(labels, F):
        print(f'{lb:28s} ' + ' '.join(f'{x:.2f}' for x in row))


if __name__ == '__main__':
    main()
