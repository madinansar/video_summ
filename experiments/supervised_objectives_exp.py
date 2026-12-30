"""Summarization as frame classification vs highlight detection as ranking: same model, same labels and splits,
three training objectives, all scored with both families of metrics.

Objectives (supervised, labels of the training split only)
  classify  BCE on gtsummary (binary: the step is in the reference summary or not)  -> summarization as classification
  regress   MSE on gtscore (mean annotator importance)                              -> the usual supervised summarizer
  rank      pairwise RankNet loss on gtscore pairs (gt_i > gt_j + 0.05)             -> highlight detection
Model: linear 1024 -> 256 + LayerNorm, 2-layer Transformer encoder (4 heads, no positional encoding, as CTVSUM),
linear -> 1 logit per step. Adam 1e-4, 40 epochs, one full video per step, no epoch selection.
Metrics
  summarization  knapsack 15% F1, Kendall tau, Spearman rho (LitModel.evaluate_scores, as for CTVSUM)
  highlight      shot-level (change_points): positives = top 20% shots by mean gtscore; mAP of the mean predicted
                 score per shot, HIT@1 = the top predicted shot is a positive
Per-video Wilcoxon between objectives on tau, F1 and AP (mean over seeds).

Usage: PYTHONPATH=. python experiments/supervised_objectives_exp.py [--names tvsum summe] [--seeds 0 1 2] [--workers 2]
"""
import argparse
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy.stats import rankdata, wilcoxon

from datasets import DPLDatasetRand
from lit_models.lit_aln_uni import LitModel

OBJECTIVES = ['classify', 'regress', 'rank']
EPOCHS, LR = 40, 1e-4


class Scorer(nn.Module):
    def __init__(self, d_inp, d=256, layers=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_inp, d), nn.LayerNorm(d), nn.Dropout(0.1))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 512, 0.1, batch_first=True), layers)
        self.out = nn.Linear(d, 1)

    def forward(self, x):                                  # (1, T, d_inp) -> (T,) logits
        return self.out(self.enc(self.inp(x)))[0, :, 0]


def loss_fn(obj, logit, gtsum, gtscore, rng):
    if obj == 'classify':
        return F.binary_cross_entropy_with_logits(logit, gtsum)
    if obj == 'regress':
        return F.mse_loss(torch.sigmoid(logit), gtscore)
    i, j = rng.randint(0, len(logit), (2, 4096))
    keep = (gtscore[i] - gtscore[j]).numpy() > 0.05
    i, j = i[keep], j[keep]
    if len(i) == 0:
        return logit.sum() * 0
    return F.softplus(-(logit[i] - logit[j])).mean()


def cfg_for(name, split):
    cfg = OmegaConf.load('configs/aln_uni_config.yml')
    cfg.data.name, cfg.data.split = name, split
    return cfg


def run_job(job):
    name, obj, seed = job
    torch.set_num_threads(2)
    out = {}
    for split in range(5):
        cfg = cfg_for(name, split)
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        train = [(torch.tensor(v['features'][...]).float()[None], torch.tensor(v['gtsummary'][...]).float(),
                  torch.tensor(v['gtscore'][...]).float()) for v in DPLDatasetRand(cfg.data, 'train').train_data]
        model = Scorer(train[0][0].shape[-1])
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        for _ in range(EPOCHS):
            model.train()
            for i in rng.permutation(len(train)):
                x, gs, gt = train[i]
                loss = loss_fn(obj, model(x), gs, gt, rng)
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            for v in DPLDatasetRand(cfg.data, 'test').test_data:
                out[v.name] = model(torch.tensor(v['features'][...]).float()[None]).numpy()
    print(f'{name} {obj} seed {seed} done', flush=True)
    return job, out


def n01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def average_precision(y, s):
    order = np.argsort(-s)
    y = np.asarray(y)[order]
    hits = np.cumsum(y)
    return (hits[y > 0] / (np.flatnonzero(y) + 1)).mean()


def highlight(v, s):
    """Shot-level AP and HIT@1; shots from change_points, steps mapped to shots by their picked frame."""
    cps, picks, gt = v['change_points'][...], v['picks'][...], v['gtscore'][...]
    shot = np.searchsorted(cps[:, 1], picks)               # first shot whose end >= frame
    ids = np.unique(shot)
    g = np.array([gt[shot == i].mean() for i in ids])
    p = np.array([s[shot == i].mean() for i in ids])
    k = max(1, int(np.ceil(0.2 * len(ids))))
    y = np.zeros(len(ids), int)
    y[np.argsort(-g, kind='stable')[:k]] = 1
    return average_precision(y, p), float(y[np.argmax(p)])


def evaluate(name, scores):
    """video -> raw logits; returns per-video arrays F1, tau, rho, AP, HIT@1."""
    rows = []
    for split in range(5):
        cfg = cfg_for(name, split)
        ev = LitModel(cfg, cfg.hparams)
        ev.on_test_start()
        for v in DPLDatasetRand(cfg.data, 'test').test_data:
            s = n01(scores[v.name])
            ev.evaluate_scores(v, torch.tensor(s))
            rows.append((ev.fms[-1], ev.tau_list[-1], ev.r_list[-1], *highlight(v, s)))
    return np.array(rows)


def unique_idx(name):
    """Index of each video's first entry in the split-ordered test list: the 5 random splits' test sets overlap
    (TVSum 34 / SumMe 18 distinct videos), and a repeated video has the same cached score, so per-video tests must
    use each video once."""
    import json
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    keys = [k for s in splits for k in s['test_keys']]
    return np.sort(np.unique(keys, return_index=True)[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()

    for name in args.names:
        path = f'text_exp_logs/supervised_objectives_{name}.pkl'
        cache = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
        todo = [(name, o, s) for o in OBJECTIVES for s in args.seeds if (o, s) not in cache]
        if todo:
            with Pool(min(args.workers, len(todo))) as pool:
                for (_, o, s), out in pool.imap_unordered(run_job, todo):
                    cache[(o, s)] = out
                    pickle.dump(cache, open(path, 'wb'))

        R = {o: np.stack([evaluate(name, cache[(o, s)]) for s in args.seeds]) for o in OBJECTIVES}  # seeds x vids x 5
        cols = ['F1', 'tau', 'rho', 'AP', 'HIT@1']
        print(f'\n== {name}: mean ± std over seeds {args.seeds} ({R["rank"].shape[1]} test videos)')
        print(f'{"objective":10s} ' + '  '.join(f'{c:>15s}' for c in cols))
        for o in OBJECTIVES:
            m, sd = R[o].mean(1).mean(0), R[o].mean(1).std(0)
            print(f'{o:10s} ' + '  '.join(f'{a:.4f} ± {b:.4f}' for a, b in zip(m, sd)))
        ui = unique_idx(name)
        print(f'per-video Wilcoxon p (seed means, {len(ui)} distinct videos):')
        for a, b in [('classify', 'rank'), ('regress', 'rank'), ('classify', 'regress')]:
            ps = [wilcoxon(R[a].mean(0)[ui, c], R[b].mean(0)[ui, c]).pvalue for c in (0, 1, 3)]
            print(f'  {a} vs {b}: F1 p {ps[0]:.3f}  tau p {ps[1]:.3f}  AP p {ps[2]:.3f}')


if __name__ == '__main__':
    main()
