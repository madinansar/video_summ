"""Pack the inputs of the LLM shot-saliency notebooks into one small JSON (upload it as a Kaggle dataset).

data/interim/saliency_inputs.json = {name: {video: {"shot_ids": [...], "texts": [...], "title": str}}}
  shots   KTS change_points; a step belongs to the first shot whose end frame >= its picked frame (the mapping
          text_saliency_fusion.py uses to spread the shot scores back over the steps)
  texts   the Qwen caption (captions/{name}_captions_{source}.json) of the middle step of each shot that has a step
  title   clip_titles_{name}.npz (TVSum: YouTube title; SumMe: file name)

Usage: python data_prep/make_saliency_inputs.py [--source qwen]
"""
import argparse
import json

import h5py
import numpy as np

DATA = 'data/interim'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='qwen')
    args = parser.parse_args()
    out = {}
    for name in ('tvsum', 'summe'):
        caps = json.load(open(f'{DATA}/captions/{name}_captions_{args.source}.json'))
        T = np.load(f'{DATA}/clip_titles_{name}.npz')
        titles = dict(zip(T['keys'], T['titles']))
        out[name] = {}
        with h5py.File(f'{DATA}/eccv16_dataset_{name}_google_pool5.h5', 'r') as f:
            for k in f:
                shot = np.searchsorted(f[k]['change_points'][:, 1], f[k]['picks'][...])
                assert len(caps[k]) == len(shot), (name, k)
                ids, texts = [], []
                for s in np.unique(shot):
                    steps = np.flatnonzero(shot == s)
                    ids.append(int(s))
                    texts.append(caps[k][steps[len(steps) // 2]])
                out[name][k] = {'shot_ids': ids, 'texts': texts, 'title': str(titles[k])}
        n = [len(v['shot_ids']) for v in out[name].values()]
        print(f'{name}: {len(n)} videos, {sum(n)} shots (per video {min(n)}-{max(n)})')
    path = f'{DATA}/saliency_inputs.json'
    json.dump(out, open(path, 'w'))
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
