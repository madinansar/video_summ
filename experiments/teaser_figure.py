"""Teaser figure for the paper: the same two label-free scores on one TVSum and one SumMe video.

  typicality  untrained LD x GC + 0.2 shot GC   (few_shot_calibration.recipes)
  rarity      untrained LD      + 0.2 shot LD
Visual features only, no training, no labels. Ground truth = gtscore (TVSum: mean annotator importance; SumMe: share of
annotators who kept the frame). Per-video tau uses the CTVSUM evaluator form (exp(s - 1) on TVSum, s + 0.05 on SumMe,
Gaussian sigma 1, Kendall tau-b per annotator, mean over annotators).
Example videos are chosen for illustration (EXAMPLES): videos where the dataset's family is clearly ahead (tau margin
> 0.05, winner tau > 0.1) and the two curves differ most (lowest Spearman correlation; median is 0.46 TVSum, 0.33 SumMe,
because both families contain frame LD). Pure GC is not usable alone (TVSum tau -0.053), so the families are kept. The family wins on 30/50 TVSum and 18/25 SumMe videos; the caption must say the examples are illustrative.

Usage: PYTHONPATH=. .venv/bin/python experiments/teaser_figure.py   -> ../../slides&reports/nested_figures/fig_teaser.pdf (+ .png)
"""
import h5py
import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from few_shot_calibration import DATA, recipes  # noqa: E402

OUT = '../../slides&reports/nested_figures/fig_teaser'
WANT = {'tvsum': 'typicality', 'summe': 'rarity'}
EXAMPLES = {'tvsum': 'video_26', 'summe': 'video_15'}
COL = {'typicality': '#257de0', 'rarity': '#f47230'}         # categorical slots 1, 2 (validated defaults)
GT_FILL, INK, INK2 = '#d9d9d9', '#1f1f1f', '#6b6b6b'


def video_tau(v, s, name):
    x = gaussian_filter1d(np.exp(s - 1) if name == 'tvsum' else s + 0.05, 1)
    users = v['user_scores'][...] if name == 'tvsum' else v['user_summary'][...][:, ::15]
    return float(np.mean([kendalltau(u, x)[0] for u in users]))


def pick(name):
    rows = []
    with h5py.File(DATA[name], 'r') as f:
        for k in f:
            r = recipes(f[k])
            t = {fam: video_tau(f[k], s, name) for fam, s in r.items()}
            other = 'rarity' if WANT[name] == 'typicality' else 'typicality'
            rows.append((t[WANT[name]] - t[other], k, t))
    print(f'{name}: {WANT[name]} wins on {sum(r[0] > 0 for r in rows)}/{len(rows)} videos')
    return next(r for r in rows if r[1] == EXAMPLES[name])


def main():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'axes.linewidth': 0.5,
                         'xtick.major.width': 0.5, 'ytick.major.width': 0.5})
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.7), sharex=False)
    for ax, name, title in zip(axes, ['tvsum', 'summe'], ['TVSum', 'SumMe']):
        margin, k, t = pick(name)
        with h5py.File(DATA[name], 'r') as f:
            v = f[k]
            r = recipes(v)
            gt = v['gtscore'][...].astype(float)
            gt = (gt - gt.min()) / (gt.max() - gt.min() + 1e-12)
            n = len(gt)
        x = np.arange(n) / n * 100
        ax.fill_between(x, 0, gt, color=GT_FILL, lw=0, label='ground truth')
        for fam in ('typicality', 'rarity'):
            ax.plot(x, gaussian_filter1d(r[fam], 1), color=COL[fam], lw=1.0, label=fam)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 1])
        ax.set_title(f'{title}, {k.replace("_", " ")}.  $\\tau$ vs. labels: '
                     f'typicality {t["typicality"]:.3f}, rarity {t["rarity"]:.3f}', fontsize=6.5, color=INK,
                     loc='left', pad=3)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, length=2)
        ax.set_ylabel('score', color=INK2)
        print(f'{name} {k}: margin {margin:+.3f}, tau {t}')
    axes[-1].set_xlabel('position in video (%)', color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=6.5, handlelength=1.4,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.93))
    fig.savefig(OUT + '.pdf')
    fig.savefig(OUT + '.png', dpi=200)
    print('wrote', OUT + '.pdf')


if __name__ == '__main__':
    main()
