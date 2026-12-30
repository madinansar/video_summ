"""VideoXum (ActivityNet Captions videos, 10 annotators per video) -> CTVSUM h5 format, visual CLIP features only.

Input: data/videoxum/{train,test}_videoxum.json and vt_clipscore/*.npz (HF jylins/videoxum, vt_clip_feat.zip):
`vision` = CLIP image features (n, 512) at 1 fps (frame t = second t). The npz `text` vector and the json
`tsum` / `timestamps` are the target text summary and event annotations, so they are NOT used.
Per video: features (n, 512); picks = 0..n-1 (frame unit = 1 s, n_frames = n); gtscore = mean over the 10
annotators' 0/1 selections (vsum_onehot); user_summary = the 10 selections; change_points from KTS on the CLIP features
(vidsum's cpd_auto, linear kernel on L2-normalised features, ncp_max = n // 3, penalty 0.15 -> segments of ~4.4 s
  on average, like TVSum; chosen on the features only).
Splits (data/interim/splits/videoxum_splits.json): 5 splits, test = disjoint fifths of the 4000 official test videos,
train = 1000 random official-train videos per split (label-free CTVSUM training). Every test video is tested once.

Usage: python data_prep/make_videoxum_h5.py
"""
import importlib.util
import json
import os

import h5py
import numpy as np

SRC = 'data/videoxum'
DST = 'data/interim/eccv16_dataset_videoxum_clip.h5'
spec = importlib.util.spec_from_file_location('kts', '../vidsum/src/vidsum/eval/kts.py')
kts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kts)


def segments(x):
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    n = len(x)
    cps = np.sort(kts.cpd_auto(x @ x.T, max(1, n // 3), 0.15, lmin=2)) if n >= 6 else np.array([], int)
    bounds = [0] + [int(c) for c in cps if 0 < c < n] + [n]
    bounds = sorted(set(bounds))
    cp = np.array([[a, b - 1] for a, b in zip(bounds[:-1], bounds[1:])], dtype=np.int64)
    return cp, (cp[:, 1] - cp[:, 0] + 1).astype(np.int64)


def main():
    rng = np.random.default_rng(0)
    ann = {}
    for part in ('train', 'test'):
        for x in json.load(open(f'{SRC}/{part}_videoxum.json')):
            ann[x['video_id']] = (part, x)
    test = sorted(k for k, (p, _) in ann.items() if p == 'test' and os.path.exists(f'{SRC}/vt_clipscore/{k}.npz'))
    train = sorted(k for k, (p, _) in ann.items() if p == 'train' and os.path.exists(f'{SRC}/vt_clipscore/{k}.npz'))
    rng.shuffle(test)
    folds = [test[i::5] for i in range(5)]
    splits = [{'test_keys': folds[i], 'train_keys': sorted(rng.choice(train, 1000, replace=False).tolist())}
              for i in range(5)]
    keys = sorted(set(test) | {k for s in splits for k in s['train_keys']})
    json.dump(splits, open('data/interim/splits/videoxum_splits.json', 'w'))
    bad = 0
    with h5py.File(DST, 'w') as f:
        for i, k in enumerate(keys):
            x = np.load(f'{SRC}/vt_clipscore/{k}.npz')['vision'].astype(np.float32)
            oh = np.array(ann[k][1]['vsum_onehot'], dtype=np.int8)
            n = min(len(x), oh.shape[1])
            bad += len(x) != oh.shape[1]
            x, oh = x[:n], oh[:, :n]
            cp, nfps = segments(x)
            g = f.create_group(k)
            g['features'] = x
            g['gtscore'] = oh.mean(0).astype(np.float32)
            g['user_summary'] = oh
            g['gtsummary'] = (oh.mean(0) >= 0.5).astype(np.int8)
            g['change_points'] = cp
            g['n_frame_per_seg'] = nfps
            g['picks'] = np.arange(n, dtype=np.int64)
            g['n_frames'] = n
            g['n_steps'] = n
            g['video_name'] = k
            if i % 1000 == 0:
                print(f'{i}/{len(keys)}', flush=True)
    print(f'wrote {DST}: {len(keys)} videos ({len(test)} test, {len(keys) - len(test)} train), '
          f'{bad} feature/annotation length mismatches trimmed')


if __name__ == '__main__':
    main()
