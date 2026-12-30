"""Label-free CTVSUM training for the demo, on features of the demo's own extractor (app/extract_live.py).

  final   app/weights/{visual,text}.pt, trained on every available TVSum + SumMe video
  check   5-fold test of the whole live pipeline: models trained without the split's test videos, tau / rho / F1 from
          the original evaluator. Prints one line per (dataset, split); `report` averages them.
Usage: .venv/bin/python -m app.train_live final | check NAME SPLIT | report
"""
import glob
import json
import os
import pickle
import sys
import time

import h5py
import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from app.features import ROOT
from app.pipeline import build_model, combine, text_parts, visual_parts

W = f'{ROOT}/app/weights'


class Clips(Dataset):
    """random 200-step subsequences, as datasets.DPLDatasetRand (mode train)"""
    def __init__(self, feats, n=200):
        self.x, self.n = [torch.tensor(np.asarray(f), dtype=torch.float32) for f in feats], n

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i]
        if len(x) >= self.n:
            return x[torch.sort(torch.randperm(len(x))[:self.n])[0]]
        return x[(torch.arange(self.n) * len(x) / self.n).long()]


def train(feats, d_inp, seed=0):
    pl.seed_everything(seed)
    m = build_model(d_inp)
    m.train_dataloader = lambda: DataLoader(Clips(feats), batch_size=32, shuffle=True)   # as TVSum
    pl.Trainer(max_epochs=40, logger=False, enable_checkpointing=False, enable_progress_bar=False,
               enable_model_summary=False).fit(m)
    return m.eval()


def data():
    vis = {tuple(os.path.basename(p)[:-4].split('_', 1)): np.load(p) for p in glob.glob(f'{W}/live/*.npy')}
    txt = {}
    for d in ('tvsum', 'summe'):
        with h5py.File(f'{ROOT}/data/interim/eccv16_dataset_{d}_cap-mpnet-qwen.h5', 'r') as f:
            txt.update({(d, k): f[k]['features'][...] for k in f})
    return vis, txt


def check(name, split):
    from ctvsum_supervised import evaluate
    t0 = time.time()
    test = json.load(open(f'{ROOT}/data/interim/splits/{name}_splits.json'))[split]['test_keys']
    vis, txt = data()
    keep = lambda d: [v for (n, k), v in d.items() if not (n == name and k in test)]
    mv, mt = train(keep(vis), 1024), train(keep(txt), 768)
    addon = pickle.load(open(f'{ROOT}/text_exp_logs/nested_{name}_addons.pkl', 'rb'))
    mode = 'overview' if name == 'tvsum' else 'highlights'
    other = 'highlights' if name == 'tvsum' else 'overview'
    f = h5py.File(f'{ROOT}/data/interim/eccv16_dataset_{name}_google_pool5.h5', 'r')
    res = {}
    for k in test:
        if (name, k) not in vis:
            continue
        shot = np.searchsorted(f[k]['change_points'][:, 1], f[k]['picks'][...])
        ids, inv = np.unique(shot, return_inverse=True)
        t = txt[(name, k)]
        mid = np.array([np.flatnonzero(inv == i)[(inv == i).sum() // 2] for i in range(len(ids))])
        V = visual_parts(mv, vis[(name, k)], inv)
        sal = {'saliency': addon['/' + k]['saliency']}
        rows = {'caption per frame': combine({**V, **text_parts(mt, t, inv, False), **sal}, mode)[0],
                'caption per shot': combine({**V, **text_parts(mt, t[mid], inv, True), **sal}, mode)[0],
                'no VLM (visual only)': combine(V, mode)[0],
                'original CTVSUM': combine(V, 'ctvsum')[0],
                'caption per shot, other mode': combine({**V, **text_parts(mt, t[mid], inv, True), **sal}, other)[0]}
        for lb, s in rows.items():
            res.setdefault(lb, {})[k] = np.array(evaluate(name, f[k], s)[:3], dtype=float)      # F1, tau, rho
    pickle.dump(res, open(f'{W}/check_{name}_{split}.pkl', 'wb'))
    print(name, split, f'{time.time() - t0:.0f}s', {lb: round(float(np.mean([m[1] for m in d.values()])), 3)
                                                    for lb, d in res.items()}, flush=True)


def report():
    for name in ('tvsum', 'summe'):
        R = [pickle.load(open(p, 'rb')) for p in sorted(glob.glob(f'{W}/check_{name}_*.pkl'))]
        n = len({k for r in R for k in next(iter(r.values()), {})})
        print(f'{name}: {len(R)} splits, {n} distinct test videos, seed 0; mean over splits')
        for lb in ['caption per frame', 'caption per shot', 'no VLM (visual only)', 'original CTVSUM',
                   'caption per shot, other mode']:
            m = np.mean([np.mean(list(r[lb].values()), 0) for r in R if lb in r], 0)
            print(f'   {lb:30s} F1 {m[0]:.1%}  tau {m[1]:.3f}  rho {m[2]:.3f}')


if __name__ == '__main__':
    torch.set_num_threads(2)
    if sys.argv[1] == 'final':
        vis, txt = data()
        for tag, d, dim in (('visual', vis, 1024), ('text', txt, 768)):
            torch.save(train(list(d.values()), dim).model.state_dict(), f'{W}/{tag}.pt')
            print('wrote', tag, len(d), 'videos', flush=True)
    elif sys.argv[1] == 'check':
        check(sys.argv[2], int(sys.argv[3]))
    else:
        report()
