"""MoSu audio (TripleSumm AST features) for the 1000 MoSu videos used here, read remotely without the 46 GB download.

Hugging Face serves byte ranges, so h5py reads only the needed datasets of
hminjeong/TripleSumm-MoSu/mosu_feat_audio_ast.h5 through fsspec. Writes
data/interim/eccv16_dataset_mosu_ast.h5: a copy of eccv16_dataset_mosu_clip.h5 (picks, gtscore, change_points, ...)
with `features` = the AST audio features (1 per second, aligned with the CLIP frames; lengths are checked).
Resumable: each video is cached as .npy in --cache first.

Usage: python -I make_mosu_audio_subset.py [--workers 8] [--cache <dir>]
"""
import argparse
import os
from multiprocessing import Pool

import h5py
import numpy as np

URL = 'https://huggingface.co/datasets/hminjeong/TripleSumm-MoSu/resolve/main/mosu_feat_audio_ast.h5'
SRC = 'data/interim/eccv16_dataset_mosu_clip.h5'
DST = 'data/interim/eccv16_dataset_mosu_ast.h5'


def fetch(args):
    keys, cache = args
    import fsspec
    f = fsspec.filesystem('http').open(URL, 'rb', block_size=1 << 16, cache_type='readahead')
    h = h5py.File(f, 'r')
    done = 0
    for k in keys:
        p = f'{cache}/{k}.npy'
        if os.path.exists(p):
            continue
        for attempt in range(3):
            try:
                np.save(p, h[k][...].astype(np.float32))
                break
            except Exception as e:                     # transient network error: reopen and retry
                print(f'{k}: retry {attempt + 1} ({e})', flush=True)
                f = fsspec.filesystem('http').open(URL, 'rb', block_size=1 << 16, cache_type='readahead')
                h = h5py.File(f, 'r')
        done += 1
        if done % 25 == 0:
            print(f'worker {os.getpid()}: {done}/{len(keys)}', flush=True)
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cache', default='data/interim/mosu_ast_cache')
    args = parser.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    with h5py.File(SRC, 'r') as f:
        keys = list(f)
    todo = [k for k in keys if not os.path.exists(f'{args.cache}/{k}.npy')]
    print(f'{len(keys)} videos, {len(todo)} to fetch', flush=True)
    if todo:
        with Pool(args.workers) as pool:
            pool.map(fetch, [(todo[i::args.workers], args.cache) for i in range(args.workers)])
    missing = [k for k in keys if not os.path.exists(f'{args.cache}/{k}.npy')]
    if missing:
        print(f'{len(missing)} still missing, re-run to resume: {missing[:5]}')
        return
    mism = 0
    with h5py.File(SRC, 'r') as fs, h5py.File(DST, 'w') as fd:
        for k in keys:
            a = np.load(f'{args.cache}/{k}.npy')
            n = fs[k]['features'].shape[0]
            if len(a) != n:                            # align to the CLIP frames: trim or repeat the last row
                mism += 1
                a = a[:n] if len(a) > n else np.concatenate([a, np.repeat(a[-1:], n - len(a), 0)])
            g = fd.create_group(k)
            for d in fs[k]:
                if d != 'features':
                    fs.copy(fs[k][d], g, name=d)
            g.create_dataset('features', data=a)
    print(f'wrote {DST}: {len(keys)} videos, dim {a.shape[1]}, {mism} length mismatches fixed')


if __name__ == '__main__':
    main()
