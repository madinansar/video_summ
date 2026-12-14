"""Per-video feature statistics, used to tell 'fluctuating' videos from 'one-spike' videos.

  fluctuating: many different things happen all along the video (most TVSum videos), so the variance is spread
               evenly over time -> CTVSUM's global consistency (reward frames close to the average) fits.
  spike:       a long, mostly static video with one event (CCTV + one car accident), so nearly all of the variance
               sits in one short stretch -> reward frames far from the average instead.

Statistics on L2-normalised frame features x_t (t = 1..L), mean feature m:
  dist_*   d_t = 1 - cos(x_t, m), distance of every frame to the video average: mean, variance, kurtosis, max z-score,
           top10 = share of the total distance held by the 10% farthest frames
  wvar_*   the video is cut into n_windows equal windows and v_w = total feature variance inside window w;
           wvar_mean / wvar_var = mean and variance of v_w ("mean and variance of the variance"),
           wvar_cv = std(v_w) / mean(v_w): ~0 when the variance is spread evenly, large when one window holds most of it
The default spike score is wvar_cv (scale free, so the same threshold works for TVSum and SumMe).

Usage: python video_stats.py [--names tvsum summe] [--features google_pool5] [--stat wvar_cv] [--thresh 0.8]
"""
import argparse

import h5py
import numpy as np
from scipy.stats import kurtosis

STATS = ['dist_mean', 'dist_var', 'dist_kurt', 'dist_zmax', 'top10', 'wvar_mean', 'wvar_var', 'wvar_cv']


def video_stats(feats, n_windows=20):
    """feats: (L, C) frame features -> dict of the statistics above."""
    x = np.asarray(feats, dtype=np.float64)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    m = x.mean(0)
    d = 1 - x @ m / (np.linalg.norm(m) + 1e-12)

    w = max(len(x) // n_windows, 2)
    wvar = np.array([x[i:i + w].var(0).sum() for i in range(0, len(x) - w + 1, w)])

    return {'dist_mean': d.mean(),
            'dist_var': d.var(),
            'dist_kurt': kurtosis(d),
            'dist_zmax': ((d - d.mean()) / (d.std() + 1e-12)).max(),
            'top10': np.sort(d)[::-1][:max(1, len(d) // 10)].sum() / (d.sum() + 1e-12),
            'wvar_mean': wvar.mean(),
            'wvar_var': wvar.var(),
            'wvar_cv': wvar.std() / (wvar.mean() + 1e-12)}


def video_type(stats, stat='wvar_cv', thresh=0.8):
    return 'spike' if stats[stat] > thresh else 'fluct'


def quantile_map(src, dst):
    """Monotone map from the scale of src values to the scale of dst values (quantile matching, no labels), e.g.
    caption wvar_cv -> visual wvar_cv over the same reference videos, so the visual threshold applies to captions."""
    src, dst = np.sort(src), np.sort(dst)
    q = np.linspace(0, 1, len(src))
    return lambda x: np.interp(np.interp(x, src, q), np.linspace(0, 1, len(dst)), dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--features', default='google_pool5')
    parser.add_argument('--d_vis', type=int, default=None, help='use only the first d_vis dims (visual part of [visual | caption])')
    parser.add_argument('--stat', default='wvar_cv', choices=STATS)
    parser.add_argument('--thresh', type=float, default=0.8)
    args = parser.parse_args()

    for name in args.names:
        f = h5py.File(f'data/interim/eccv16_dataset_{name}_{args.features}.h5', 'r')
        rows = []
        for key in f:
            s = video_stats(f[key]['features'][...][:, :args.d_vis])
            title = f[key]['video_name'][()].decode() if 'video_name' in f[key] else ''
            rows.append((key, len(f[key]['features']), s, title))
        rows.sort(key=lambda r: r[2][args.stat])

        print(f'\n== {name} ({args.features}), sorted by {args.stat}, spike if > {args.thresh}')
        print(f'{"video":9s} {"L":>5s} ' + ' '.join(f'{k:>9s}' for k in STATS) + '  type')
        for key, n, s, title in rows:
            print(f'{key:9s} {n:5d} ' + ' '.join(f'{s[k]:9.4f}' for k in STATS)
                  + f'  {video_type(s, args.stat, args.thresh)}  {title}')
        n_spike = sum(video_type(s, args.stat, args.thresh) == 'spike' for _, _, s, _ in rows)
        print(f'{n_spike}/{len(rows)} spike videos')


if __name__ == '__main__':
    main()
