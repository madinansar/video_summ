"""One generic recipe over modality x level x term instead of per-dataset picking (no training, no titles).

Per available modality m (visual; text; audio) of a dataset, untrained CTVSUM terms on the raw features, each in [0, 1]:
  frame LD_m, frame GC_m   (few_shot_calibration.untrained_ld_gc)      shot LD_m (K = 2), shot GC_m (shot_level_check)
Audio: masked (silent) steps get the video's mean audio feature; a video with < 5 audio steps drops the audio stream.
PRE-SPECIFIED generic families (equal weights, never tuned):
  typicality = norm01(mean_m frame LD_m) * mean over m and level in {frame, shot} of GC_m,level
  rarity     = mean over m and level in {frame, shot} of LD_m,level
Comparisons: frame-only and shot-only versions of both; the visual-only families of few_shot_calibration.py
(typicality = LD x GC + 0.2 shot GC, rarity = LD + 0.2 shot LD).
Streams: TVSum / SumMe visual GoogLeNet, text Qwen captions (MPNet), audio PANN; MoSu visual CLIP, text RoBERTa speech,
audio AST; VideoXum visual CLIP only.
Videos: all labelled videos (untrained: no splits needed): TVSum 50, SumMe 25, MoSu 670 / VideoXum 4000 distinct test.
Then few-shot calibration with the generic families (k labelled videos choose the family, scored on the rest).

Usage: PYTHONPATH=. python experiments/generic_family_check.py [--workers 5]
"""
import argparse
import json
from multiprocessing import Pool

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from adaptive_gc_grid import norm01
from few_shot_calibration import untrained_ld_gc
from shot_level_check import shot_terms

I = 'data/interim/eccv16_dataset_'
STREAMS = {
    'tvsum': {'visual': I + 'tvsum_google_pool5.h5', 'text': I + 'tvsum_cap-mpnet-qwen.h5',
              'audio': '../vidsum/data/features/tvsum/audio_pann.h5'},
    'summe': {'visual': I + 'summe_google_pool5.h5', 'text': I + 'summe_cap-mpnet-qwen.h5',
              'audio': '../vidsum/data/features/summe/audio_pann.h5'},
    'mosu': {'visual': I + 'mosu_clip.h5', 'text': I + 'mosu_roberta.h5', 'audio': I + 'mosu_ast.h5'},
    'videoxum': {'visual': I + 'videoxum_clip.h5'},
}
KS = [1, 2, 3, 5, 10, 20]


def modality_terms(x, shot):
    ld, gc = untrained_ld_gc(x)
    st = shot_terms(x, shot, ks=(2,))
    return {'LD frame': ld, 'GC frame': gc, 'LD shot': st['LD k2'], 'GC shot': st['GC']}


def families(T):
    """T: modality -> terms. Returns the scores of every row."""
    mods = list(T)
    ldf = norm01(np.mean([T[m]['LD frame'] for m in mods], 0))
    gc = lambda lv: np.mean([T[m][f'GC {l}'] for m in mods for l in lv], 0)
    ld = lambda lv: np.mean([T[m][f'LD {l}'] for m in mods for l in lv], 0)
    v = T['visual']
    return {'generic typicality': ldf * gc(('frame', 'shot')), 'generic rarity': ld(('frame', 'shot')),
            'generic typicality, frame only': ldf * gc(('frame',)), 'generic rarity, frame only': ld(('frame',)),
            'generic typicality, shot only': ldf * gc(('shot',)), 'generic rarity, shot only': ld(('shot',)),
            'visual-only typicality': v['LD frame'] * v['GC frame'] + 0.2 * v['GC shot'],
            'visual-only rarity': v['LD frame'] + 0.2 * v['LD shot']}


def task(args):
    name, keys = args
    files = {m: h5py.File(p, 'r') for m, p in STREAMS[name].items()}
    fv = files['visual']
    if name in ('tvsum', 'summe'):
        from adaptive_gc_exp import make_cfg
        from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
        cfg = make_cfg(name, 0, 'google_pool5', 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()

        def tau(v, s):
            ev.evaluate_scores(v, torch.tensor(s))
            return ev.tau_list[-1]
    else:
        from adaptive_gc_mosu_exp import evaluate

        def tau(v, s):
            return evaluate(v, s)[1]
    out = {}
    for k in keys:
        v = fv[k]
        shot = np.searchsorted(v['change_points'][:, 1], v['picks'][...])
        T = {}
        for m, f in files.items():
            if k not in f:
                continue
            x = f[k]['features'][...].astype(np.float64)
            if 'mask' in f[k]:
                mk = f[k]['mask'][...].astype(bool)
                if mk.sum() < 5:
                    continue
                x[~mk] = x[mk].mean(0)
            T[m] = modality_terms(x, shot)
        out[k] = {lb: tau(v, norm01(s)) for lb, s in families(T).items()}
        out[k]['n modalities'] = len(T)
    return out


def calibrate(A, B, rng, label):
    """A, B: per-video tau of the typicality / rarity family."""
    n, right = len(A), 0 if A.mean() >= B.mean() else 1
    T = np.stack([A, B], 1)
    lines = []
    for k in KS:
        if k >= n:
            continue
        hit, got, best = [], [], []
        for _ in range(2000):
            idx = rng.permutation(n)
            c = 0 if T[idx[:k], 0].mean() >= T[idx[:k], 1].mean() else 1
            hit.append(c == right)
            got.append(T[idx[k:], c].mean())
            best.append(T[idx[k:], right].mean())
        lines.append(f'k={k}: {np.mean(hit):.0%} right, tau {np.mean(got):.4f}')
    print(f'   calibration ({label}; right family = {["typicality", "rarity"][right]}, tau {T[:, right].mean():.4f}): '
          + ' | '.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    rng = np.random.RandomState(0)
    for name in STREAMS:
        if name in ('mosu', 'videoxum'):
            sp = json.load(open(f'data/interim/splits/{name}_splits.json'))
            keys = sorted({k for s in sp for k in s['test_keys']})
        else:
            with h5py.File(STREAMS[name]['visual'], 'r') as f:
                keys = sorted(f)
        chunks = [(name, keys[i::args.workers * 4]) for i in range(args.workers * 4)]
        res = {}
        with Pool(args.workers) as pool:
            for o in pool.map(task, chunks):
                res.update(o)
        rows = [r for r in next(iter(res.values())) if r != 'n modalities']
        R = {r: np.array([res[k][r] for k in keys]) for r in rows}
        ok = ~np.isnan(np.stack(list(R.values()))).any(0)
        R = {r: x[ok] for r, x in R.items()}
        nm = np.bincount([res[k]['n modalities'] for k in keys])
        print(f'\n== {name}: {ok.sum()} videos; modalities per video {dict(enumerate(nm))}; mean tau')
        for r, x in R.items():
            ref = 'visual-only ' + r.split()[-1] if r.startswith('generic') else None
            ref = 'visual-only typicality' if r.startswith('generic typicality') else ('visual-only rarity' if r.startswith('generic rarity') else None)
            t = f'   vs {ref}: {x.mean() - R[ref].mean():+.4f} (p {wilcoxon(x - R[ref]).pvalue:.3g})' if ref else ''
            print(f'   {r:32s} tau {x.mean():+.4f}{t}', flush=True)
        calibrate(R['generic typicality'], R['generic rarity'], rng, 'generic families')
        calibrate(R['visual-only typicality'], R['visual-only rarity'], rng, 'visual-only families')


if __name__ == '__main__':
    main()
