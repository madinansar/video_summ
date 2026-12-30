"""Build an official-split MoSu subset in TripleSumm's own file format (so TripleSumm's code AND mosu_official.py read
the same files). Run on Colab / a cloud machine: Hugging Face throttles per-video range reads (~6 s / video), so each
46 GB modality file is downloaded whole, the needed videos are copied out, and the big file is deleted.

Output  <out>/mosu/  mosu_split.json  (train_keys = N_TRAIN random official train videos, val_keys / test_keys = the
                                       official val / test sets, or N_VAL of val)
                     mosu_gt.h5       (official, copied whole)
                     mosu_feat_visual_clip.h5, mosu_feat_text_roberta.h5, mosu_feat_audio_ast.h5 (one dataset per video,
                                       as the originals; float16 by default, TripleSumm's loader casts to float32)
Disk peak ~ 46 GB (one original at a time) + the subset (default 5000 / 5263 / 5263 videos: ~20 GB in float16).

  python data_prep/fetch_mosu_official.py --out /content/mosu_official --n_train 5000
"""
import argparse
import json
import os
import random
import shutil

import h5py
import numpy as np
from huggingface_hub import hf_hub_download

REPO = 'hminjeong/TripleSumm-MoSu'
FILES = ['mosu_feat_visual_clip.h5', 'mosu_feat_text_roberta.h5', 'mosu_feat_audio_ast.h5']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default=None, help='download dir for the 46 GB originals (default <out>/_hf)')
    ap.add_argument('--n_train', type=int, default=5000, help='random official train videos (all = 42152)')
    ap.add_argument('--n_val', type=int, default=0, help='0 = the full official val set (5263)')
    ap.add_argument('--dtype', default='float16', choices=['float16', 'float32'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--keep', action='store_true', help='keep the 46 GB originals')
    a = ap.parse_args()
    dst = os.path.join(a.out, 'mosu')
    cache = a.cache or os.path.join(a.out, '_hf')
    os.makedirs(dst, exist_ok=True)

    split = json.load(open(hf_hub_download(REPO, 'mosu_split.json', repo_type='dataset', local_dir=cache)))
    rng = random.Random(a.seed)
    train = sorted(rng.sample(split['train_keys'], min(a.n_train, len(split['train_keys']))))
    val = split['val_keys'] if not a.n_val else sorted(rng.sample(split['val_keys'], a.n_val))
    sub = {'train_keys': train, 'val_keys': val, 'test_keys': split['test_keys']}   # test = the full official test set
    json.dump(sub, open(os.path.join(dst, 'mosu_split.json'), 'w'))
    keys = train + val + split['test_keys']
    print({k: len(v) for k, v in sub.items()}, flush=True)

    gt = hf_hub_download(REPO, 'mosu_gt.h5', repo_type='dataset', local_dir=cache)
    shutil.copy(gt, os.path.join(dst, 'mosu_gt.h5'))

    for fn in FILES:
        out = os.path.join(dst, fn)
        done = set(h5py.File(out, 'r').keys()) if os.path.exists(out) else set()
        if done >= set(keys):
            print(f'{fn}: complete', flush=True)
            continue
        free = shutil.disk_usage(a.out).free / 1e9
        print(f'{fn}: downloading 46 GB (free disk {free:.0f} GB)', flush=True)
        src = hf_hub_download(REPO, fn, repo_type='dataset', local_dir=cache)
        with h5py.File(src, 'r') as fi, h5py.File(out, 'a') as fo:
            for i, k in enumerate(keys):
                if k not in fo:
                    fo.create_dataset(k, data=fi[k][...].astype(a.dtype))
                if (i + 1) % 2000 == 0:
                    print(f'   {fn}: {i + 1}/{len(keys)}', flush=True)
        if not a.keep:
            os.remove(src)
        print(f'{fn}: {len(keys)} videos written', flush=True)
    print('done:', dst, flush=True)


if __name__ == '__main__':
    main()
