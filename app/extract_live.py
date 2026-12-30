"""GoogLeNet features of the benchmark videos through the demo's own extractor (app/features.py), at the benchmark's
picks. Raw videos matched to h5 keys by frame count. Writes app/weights/live/{name}_{key}.npy.
Usage: .venv/bin/python -m app.extract_live SHARD N_SHARDS"""
import glob
import json
import os
import re
import sys

import cv2
import h5py
import numpy as np

from app.features import ROOT, embed_frames, read_frames

OUT = f'{ROOT}/app/weights/live'


def match(name):
    """h5 key -> (raw path, picks). Candidates have the h5's frame count (+-2); SumMe must also have the video's name
    (two SumMe videos have nearly the same length), TVSum files are named by YouTube id and are unique by length."""
    n = {p: int(cv2.VideoCapture(p).get(cv2.CAP_PROP_FRAME_COUNT))
         for p in sorted(glob.glob(f'{ROOT}/../vidsum/data/raw/{name}/videos/*.mp4'))}
    norm = lambda t: re.sub(r'[^a-z0-9]', '', t.lower())
    info = json.load(open(f'{ROOT}/data/interim/saliency_inputs.json'))[name]
    out = {}
    with h5py.File(f'{ROOT}/data/interim/eccv16_dataset_{name}_google_pool5.h5', 'r') as f:
        for k in f:
            c = [p for p, x in n.items() if abs(x - int(f[k]['n_frames'][()])) <= 2
                 and (name == 'tvsum' or norm(os.path.basename(p)[:-4]) == norm(info[k]['title']))]
            if len(c) == 1:
                out[k] = (c[0], f[k]['picks'][...])
    paths = [p for p, _ in out.values()]
    assert len(paths) == len(set(paths)), 'one raw file matched to two videos'
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(d, k, *v) for d in ('tvsum', 'summe') for k, v in match(d).items()]
    if shard == 0:
        print({d: sum(j[0] == d for j in jobs) for d in ('tvsum', 'summe')}, flush=True)
    for d, k, p, picks in jobs[shard::n]:
        dst = f'{OUT}/{d}_{k}.npy'
        if os.path.exists(dst):
            continue
        fr, _, kept, _ = read_frames(p, picks=picks)
        x = embed_frames(fr)
        if len(x) < len(picks):                       # last picks past the decodable end
            x = np.concatenate([x, np.repeat(x[-1:], len(picks) - len(x), 0)])
        np.save(dst, x)
