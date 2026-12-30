"""Build eccv16_dataset_{name}_vta.h5: per frame [visual | text | audio], each block L2-normalised.

  visual  GoogLeNet pool5 1024-d        (eccv16_dataset_{name}_google_pool5.h5)
  text    Qwen captions, mpnet 768-d    (eccv16_dataset_{name}_cap-mpnet-qwen.h5)
  audio   PANNs Cnn14 2048-d            (../vidsum/data/features/{name}/audio_pann.h5, with mask 0 = no audio)
Masked audio frames get the mean of the video's audio frames; a video with < 5 audio frames gets a zero audio block
(cosine similarity 0 to everything, so it is neutral for neighbour ranking). `audio_mask` is stored per video.
Because every block has unit norm, cosine similarity on any subset of blocks = mean of the per-modality cosines.
All other datasets (change_points, user_summary, ...) are copied from the visual file.

Usage: python data_prep/make_trimodal_h5.py [--names tvsum summe]
"""
import argparse

import h5py
import numpy as np

DATA = 'data/interim'
DIMS = {'visual': 1024, 'text': 768, 'audio': 2048}


def l2n(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(n > 0, x / np.maximum(n, 1e-12), 0.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    args = parser.parse_args()
    for name in args.names:
        dst_path = f'{DATA}/eccv16_dataset_{name}_vta.h5'
        n_silent = 0
        with h5py.File(f'{DATA}/eccv16_dataset_{name}_google_pool5.h5', 'r') as fv, \
                h5py.File(f'{DATA}/eccv16_dataset_{name}_cap-mpnet-qwen.h5', 'r') as ft, \
                h5py.File(f'../vidsum/data/features/{name}/audio_pann.h5', 'r') as fa, \
                h5py.File(dst_path, 'w') as dst:
            for k in fv:
                g = dst.create_group(k)
                for d in fv[k]:
                    if d != 'features':
                        fv.copy(fv[k][d], g, d)
                v, t = fv[k]['features'][...], ft[k]['features'][...]
                a = fa[k]['features'][...].astype(np.float64)
                m = fa[k]['mask'][...].astype(bool)
                assert len(v) == len(t) == len(a), (name, k, len(v), len(t), len(a))
                if m.sum() < 5:
                    a, n_silent = np.zeros_like(a), n_silent + 1
                else:
                    a[~m] = a[m].mean(0)
                feats = np.concatenate([l2n(v), l2n(t), l2n(a)], 1).astype(np.float32)
                g.create_dataset('features', data=feats)
                g.create_dataset('audio_mask', data=m)
            print(f'wrote {dst_path}: {len(fv)} videos, {n_silent} without audio, d = {feats.shape[1]}')


if __name__ == '__main__':
    main()
