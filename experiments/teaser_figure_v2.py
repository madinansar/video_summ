"""Teaser with the 15% summary each rule selects (strips under the curves). Same scores and tau as teaser_figure.py.
Usage: PYTHONPATH=. .venv/bin/python experiments/teaser_figure_v2.py [tvsum_video] [summe_video]  -> nested_figures/fig_teaser_v2.pdf (+ .png)
Without arguments only the candidate table is printed."""
import sys

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

import teaser_figure as T
from teaser_figure import COL, DATA, GT_FILL, INK, INK2, plt, recipes, video_tau
from vsum_tools import generate_summary

OUT = '../../slides&reports/nested_figures/fig_teaser_v2'


def picked(v, s):
    """standard pipeline: mean score per KTS shot, knapsack, 15% of the frames -> 0/1 per original frame."""
    return generate_summary(np.asarray(s, float), v['change_points'][...], v['n_frames'][()],
                            v['n_frame_per_seg'][...].tolist(), v['picks'][...]).astype(bool)


def info(name, k):
    with h5py.File(DATA[name], 'r') as f:
        v = f[k]
        r = recipes(v)
        gt = v['gtscore'][...].astype(float)
        p = {fam: picked(v, s) for fam, s in r.items()}
        t = {fam: video_tau(v, s, name) for fam, s in r.items()}
    gt = (gt - gt.min()) / (gt.max() - gt.min() + 1e-12)
    return r, gt, p, t


def table():
    for name in ('tvsum', 'summe'):
        w = T.WANT[name]
        o = 'rarity' if w == 'typicality' else 'typicality'
        rows = []
        with h5py.File(DATA[name], 'r') as f:
            ks = list(f)
        for k in ks:
            r, gt, p, t = info(name, k)
            a, b = p[w], p[o]
            rows.append((t[w] - t[o], k, t[w], t[o], spearmanr(r[w], r[o])[0], (a & b).sum() / max(1, min(a.sum(), b.sum())),
                         a.mean(), b.mean()))
        print(f'{name}: median overlap of the two 15% summaries {np.median([x[5] for x in rows]):.2f}; '
              f'median share kept {np.median([x[6] for x in rows]):.2f} / {np.median([x[7] for x in rows]):.2f}')
        for x in sorted(rows, reverse=True)[:12]:
            print(f'  {x[1]:9s} margin {x[0]:+.3f}  tau {w} {x[2]:+.3f} {o} {x[3]:+.3f}  spearman {x[4]:+.2f}  overlap {x[5]:.2f}  kept {x[6]:.2f}/{x[7]:.2f}')


def main(ex):
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'axes.linewidth': 0.5,
                         'xtick.major.width': 0.5, 'ytick.major.width': 0.5})
    fig, axes = plt.subplots(4, 1, figsize=(3.5, 3.3), gridspec_kw=dict(height_ratios=[3, 1, 3, 1]))
    for i, (name, title) in enumerate((('tvsum', 'TVSum'), ('summe', 'SumMe'))):
        ax, st = axes[2 * i], axes[2 * i + 1]
        r, gt, p, t = info(name, ex[name])
        x = np.arange(len(gt)) / len(gt) * 100
        ax.fill_between(x, 0, gt, color=GT_FILL, lw=0, label='human scores')
        for j, fam in enumerate(('typicality', 'rarity')):
            ax.plot(x, gaussian_filter1d(r[fam], 1), color=COL[fam], lw=1.0, label=fam)
            m = np.r_[0, p[fam].astype(int), 0]
            n = len(p[fam])
            for a, b in zip(np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)):
                st.barh(1 - j, (b - a) / n * 100, left=a / n * 100, height=0.7, color=COL[fam], lw=0)
        ax.set_xlim(0, 100), ax.set_ylim(0, 1.02), ax.set_yticks([0, 1]), ax.set_xticks([])
        ax.set_ylabel('score', color=INK2)
        ax.set_title(f'{title}, {ex[name].replace("_", " ")}.  $\\tau$: typicality {t["typicality"]:.3f}, '
                     f'rarity {t["rarity"]:.3f}'.replace('-0.', '$-$0.'), fontsize=6.5, color=INK, loc='left', pad=3)
        st.set_xlim(0, 100), st.set_ylim(-0.5, 1.5), st.set_yticks([1, 0], ['typ.', 'rare'])
        st.set_xticks([0, 20, 40, 60, 80, 100] if i else [])
        for q in (ax, st):
            q.tick_params(colors=INK2, length=2)
            for sp in ('top', 'right') + (('bottom', 'left') if q is st else ()):
                q.spines[sp].set_visible(False)
        st.tick_params(axis='y', length=0)
    axes[-1].set_xlabel('position in video (%)', color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=6.5,
               handlelength=1.4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=0.3, rect=(0, 0, 1, 0.94))
    fig.savefig(OUT + '.pdf'), fig.savefig(OUT + '.png', dpi=250, facecolor='white')


if __name__ == '__main__':
    main(dict(tvsum=sys.argv[1], summe=sys.argv[2])) if len(sys.argv) > 2 else table()
