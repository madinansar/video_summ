"""Title / label relevance on MoSu (clip_titles_mosu.npz from MoSu_titles_colab.ipynb), no training.

MoSu frames are CLIP ViT-L/14 image embeddings (openai/clip-vit-large-patch14); titles (YouTube, via oEmbed) and
YouTube-8M label names ("a video about Car, Tire, ...") are embedded with the text tower of the same model.
  title relevance  rel_t = cos(frame_t, title); videos without a title fall back to the label text
  label relevance  cos(frame_t, label text)
Compatibility check first: rank of a video's own title / labels among all 1000 by mean-frame similarity.
Scores (cached 5-seed CTVSUM terms, adaptive_gc_exp.py; text = RoBERTa transcripts), every weight fixed beforehand:
  base  in {trained CTVSUM, hybrid + text (pre-specified), nested pick (trained LD * raw GC | text trained LD * GC)}
  base, base + 0.2 title, base + 0.2 labels; title alone, labels alone.
Mean tau over seeds (± std) and per-video Wilcoxon against the base; also on the videos that still have a YouTube title.

Usage: PYTHONPATH=. python experiments/adaptive_gc_mosu_title.py [--seeds 0 1 2 3 4] [--workers 5]
"""
import argparse
import json
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
from scipy.stats import wilcoxon

from adaptive_gc_grid import CTVSUM, HYBRID, norm01, terms

NESTED = (('trained', 'raw', 0), ('trained', 'trained', 0))
BASES = {'trained CTVSUM': CTVSUM, 'hybrid + text': HYBRID, 'nested pick': NESTED}
W = 0.2
H5 = 'data/interim/eccv16_dataset_mosu_clip.h5'


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def relevance():
    T = np.load('data/interim/clip_titles_mosu.npz')
    keys = list(T['keys'])
    te, le = unit(T['emb']), unit(T['label_emb'])
    rel, M = {}, []
    with h5py.File(H5, 'r') as f:
        for i, k in enumerate(keys):
            x = unit(f[k]['features'][...])
            rel['/' + k] = (x @ te[i], x @ le[i])
            M.append(x.mean(0))
    M = unit(np.array(M))
    has = T['has_title'].astype(bool)
    for nm, E, mask in [('titles', te, has), ('labels', le, np.ones(len(keys), bool))]:
        S = M @ E.T
        rank = np.array([(S[i] > S[i, i]).mean() for i in range(len(keys))])
        print(f'compatibility, {nm}: own-text rank {rank[mask].mean():.3f} (0.5 = chance), '
              f'top-1 {np.mean(S.argmax(1)[mask] == np.arange(len(keys))[mask]):.1%}', flush=True)
    print(f'{has.sum()} of {len(keys)} videos have a YouTube title', flush=True)
    return rel, {'/' + k for k, h in zip(keys, has) if h}


def task(args):
    from adaptive_gc_mosu_exp import evaluate
    seed, s, rel = args
    cache = pickle.load(open('text_exp_logs/adaptive_gc_mosu.pkl', 'rb'))
    cv, ct = cache[('clip', seed, s)], cache[('roberta', seed, s)]
    splits = json.load(open('data/interim/splits/mosu_splits.json'))
    out = {}
    with h5py.File(H5, 'r') as f:
        for k in splits[s]['test_keys']:
            kk = '/' + k
            R, L = norm01(rel[kk][0]), norm01(rel[kk][1])
            cand = {'title alone': R, 'labels alone': L}
            for bn, (vr, tr) in BASES.items():
                b = norm01(terms(cv[kk], *vr, 1.0))
                if tr is not None:
                    b = 0.7 * b + 0.3 * norm01(terms(ct[kk], *tr, 1.0))
                cand[f'{bn}'] = b
                cand[f'{bn} + {W:g} title'] = b + W * R
                cand[f'{bn} + {W:g} labels'] = b + W * L
            out[kk] = {lb: evaluate(f[k], sc)[1] for lb, sc in cand.items()}
    return seed, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    rel, titled = relevance()
    with Pool(args.workers) as pool:
        res = pool.map(task, [(sd, s, rel) for sd in args.seeds for s in range(5)])
    per_seed, per_video = {}, {}
    for seed, out in res:
        for k, d in out.items():
            for lb, t in d.items():
                per_seed.setdefault(lb, {}).setdefault(seed, []).append(t)
                per_video.setdefault(lb, {}).setdefault(k, []).append(t)
    print(f'\n== MoSu: mean tau over seeds {args.seeds} (± std); per-video Wilcoxon vs the base '
          f'(all tested videos | only videos with a YouTube title)')
    for lb in per_seed:
        m = [np.nanmean(x) for x in per_seed[lb].values()]
        base = lb.split(' + 0')[0] if ' + 0' in lb else ('trained CTVSUM' if 'alone' in lb else None)
        line = f'   {lb:34s} tau {np.mean(m):.4f} ± {np.std(m):.4f}'
        if base:
            for sub, keep in [('all', None), ('titled', titled)]:
                ks = [k for k in per_video[lb] if keep is None or k in keep]
                d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[base][k]) for k in ks])
                d = d[~np.isnan(d)]
                line += f' | {sub}: d {d.mean():+.4f} p {wilcoxon(d).pvalue:.2g} (n {len(d)})'
            line += f'  [vs {base}]'
        print(line, flush=True)


if __name__ == '__main__':
    main()
