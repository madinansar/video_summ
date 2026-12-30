"""Option 2 (our score as prior + supervised head) under TripleSumm's MoSu protocol, next to OUR unsupervised method.

Protocol = TripleSumm's code (github.com/smkim37/TripleSumm, read 2026-11-30):
  data     official mosu_split.json (train / val / test); test = the full official test set (5263 videos); train = a
           random N-video subset of the official train set (fetch_mosu_official.py); gt = official mosu_gt.h5 gt_score
           (identical to our MoSu gtscore); features CLIP visual, RoBERTa text, AST audio, 1 step per second
  metrics  utils/compute_metrics.py copied verbatim: Kendall τ and Spearman ρ of raw prediction vs gt_score per video
           (no smoothing), mAP50 / mAP15 on 5-s segments (top 50% / 15% by gt, sklearn AP, x100); aggregated as their
           Solver.evaluate: per batch of 64 videos (split order) the mean, then the mean over batches
  training AdamW lr 1e-4 wd 1e-5, CosineAnnealingLR(T_max 100), batch 64 (zero-padded + mask), MSE on gt_score over
           valid steps, max 100 epochs, early stopping on val τ + ρ (patience 10), best-val weights for test
Our method (no labels): CTVSUM trained without labels on the train videos; score = 0.7 n01(raw LD x raw GC x UNQ_v)
  + 0.3 n01(LD_t x GC_t x UNQ_t) (hybrid + text, pre-specified).
Head (option 2): per-frame tokens visual / text / audio / prior (our score, all LD / GC / UNQ terms, shot GC / LD),
  fusion token = mean, one cross-attention per frame, 2-layer temporal transformer, Linear-GELU-LN-Linear;
  ŝ = sigmoid(logit(our score) + Δ), Δ zero-initialised (untrained head = our method).
  'PE' rows add TripleSumm's sinusoidal temporal position encoding (as their model; lets the head use position,
  which alone predicts MoSu gt well); 'no PE' rows do not.
Rows (each over --seeds): ours; position baseline; ours + head (PE / no PE); head without prior (PE); label curve.
TripleSumm rows: parsed from logs of their own code run on the same files (see ctvsum_mosu_official_colab.ipynb), plus
the published numbers (paper Table 2, full 42k training set).

  PYTHONPATH=. python experiments/mosu_official.py --data /content/mosu_official --out /content/mosu_official_out --seeds 0 1 2
  PYTHONPATH=. python experiments/mosu_official.py ... --report
"""
import argparse
import copy
import glob
import json
import math
import os
import pickle
import re
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr, wilcoxon
from sklearn.metrics import average_precision_score

from ctvsum_supervised import W_FUSE, n01, shot_terms, train_ctvsum

FILES = {'V': 'mosu_feat_visual_clip.h5', 'T': 'mosu_feat_text_roberta.h5', 'A': 'mosu_feat_audio_ast.h5'}
PAPER = {'TripleSumm, paper (42k train videos, Table 2)': (0.351, 0.472, 74.72, 44.42)}
EPOCHS, PATIENCE, BATCH, LR, WD = 100, 10, 64, 1e-4, 1e-5
CURVE = [100, 1000]


# ------------------------------------------------------------------ TripleSumm metrics (verbatim logic)
def _ap(pred, gt, rho, shot_len=5):
    n = math.ceil(len(pred) / shot_len)
    pad = n * shot_len - len(pred)
    p = np.mean(np.pad(pred, (0, pad), 'constant').reshape(-1, shot_len), axis=1)
    g = np.mean(np.pad(gt, (0, pad), 'constant').reshape(-1, shot_len), axis=1)
    k = int(math.ceil(len(g) * rho))
    y = np.zeros(len(g))
    y[np.argsort(g)[-k:]] = 1
    return 0.0 if y.sum() == 0 else average_precision_score(y, p)


def video_metrics(pred, gt):
    pred, gt = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    return kendalltau(pred, gt)[0], spearmanr(pred, gt)[0], _ap(pred, gt, 0.5), _ap(pred, gt, 0.15)


def aggregate(per_video):
    """per_video: list in split order of (tau, rho, ap50, ap15) -> their batch-of-64 mean of means (mAP x 100)."""
    b = [np.array(per_video[i:i + BATCH]) for i in range(0, len(per_video), BATCH)]
    return (np.mean([x[:, 0].mean() for x in b]), np.mean([x[:, 1].mean() for x in b]),
            np.mean([x[:, 2].mean() * 100 for x in b]), np.mean([x[:, 3].mean() * 100 for x in b]))


# ------------------------------------------------------------------ data
class Data:
    def __init__(self, root):
        d = os.path.join(root, 'mosu')
        self.dir = d
        self.split = json.load(open(os.path.join(d, 'mosu_split.json')))
        self._h = None

    def __getstate__(self):                                   # workers reopen the files themselves
        return {**self.__dict__, '_h': None}

    def h(self):
        if self._h is None:                                   # opened lazily (DataLoader workers)
            self._h = {m: h5py.File(os.path.join(self.dir, f), 'r') for m, f in FILES.items()}
            self._h['gt'] = h5py.File(os.path.join(self.dir, 'mosu_gt.h5'), 'r')
        return self._h

    def feat(self, m, k):
        return self.h()[m][k][...]

    def gt(self, k):
        return self.h()['gt'][k]['gt_score'][...].astype(np.float32)

    def shot(self, k):
        cp = self.h()['gt'][k]['change_points'][...]          # [start, end) -> inclusive end, as our MoSu files
        return np.searchsorted(cp[:, 1] - 1, np.arange(len(self.gt(k))))


class VideoSet(torch.utils.data.Dataset):
    def __init__(self, data, keys, prior):
        self.data, self.keys, self.prior = data, keys, prior

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        x = [torch.tensor(self.data.feat(m, k), dtype=torch.float32) for m in 'VTA']
        p = self.prior[k]
        return k, x, torch.tensor(p, dtype=torch.float32), torch.tensor(self.data.gt(k))


def collate(batch):
    keys = [b[0] for b in batch]
    pad = lambda xs: nn.utils.rnn.pad_sequence(xs, batch_first=True)
    xs = [pad([b[1][m] for b in batch]) for m in range(3)]
    p = pad([b[2] for b in batch])
    g = pad([b[3] for b in batch])
    mask = pad([torch.ones(len(b[3]), dtype=torch.bool) for b in batch])
    return keys, xs, p, g, mask


# ------------------------------------------------------------------ our unsupervised score + prior terms
def build_prior(D, seed, device, out):
    path = f'{out}/prior_seed{seed}.pkl'
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    t0 = time.time()
    tr = D.split['train_keys']
    allk = tr + D.split['val_keys'] + D.split['test_keys']
    comps = {}
    for m in 'VT':
        X = [D.feat(m, k) for k in tr]                                      # float16 in RAM
        G = [D.gt(k) for k in tr]                                           # unused at λ = 0 (no labels)
        model = train_ctvsum(X, G, 0.0, seed, 32, device)
        del X
        comps[m] = {k: model.components(D.feat(m, k).astype(np.float32), device) for k in allk}
        print(f'   seed {seed}: CTVSUM {m} trained + scored ({time.time() - t0:.0f}s)', flush=True)
    prior = {}
    for k in allk:
        cv, ct, sh = comps['V'][k], comps['T'][k], D.shot(k)
        ours = n01(W_FUSE * n01(cv['laln_raw'] * cv['lunif_raw'] * cv['unq'])
                   + (1 - W_FUSE) * n01(ct['laln'] * ct['lunif'] * ct['unq']))
        sv, st = shot_terms(D.feat('V', k), sh), shot_terms(D.feat('T', k), sh)
        cols = [ours] + [cv[c] for c in sorted(cv)] + [sv['shot GC'], sv['shot LD']] + \
               [ct[c] for c in sorted(ct)] + [st['shot GC'], st['shot LD']]
        prior[k] = np.stack(cols, 1).astype(np.float32)
    pickle.dump(prior, open(path, 'wb'))
    print(f'   seed {seed}: prior for {len(prior)} videos ({time.time() - t0:.0f}s)', flush=True)
    return prior


# ------------------------------------------------------------------ head
def sinusoid(n, d):
    pos = torch.arange(n).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class Head(nn.Module):
    def __init__(self, dims, use_prior, use_pe, d=128, max_len=10000):
        super().__init__()
        self.use_prior, self.use_pe = use_prior, use_pe
        self.emb = nn.ModuleList([nn.Sequential(nn.Linear(di, d), nn.LayerNorm(d)) for di in dims])
        self.register_buffer('pe', sinusoid(max_len, d), persistent=False)
        self.fuse = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, activation='gelu', batch_first=True), 2)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, 1))
        if use_prior:
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

    def forward(self, xs, p, mask):
        toks = xs + ([p] if self.use_prior else [])
        E = torch.stack([e(x) for e, x in zip(self.emb, toks)], 2)          # (B, T, M, d)
        B, T, M, d = E.shape
        if self.use_pe:
            E = E + self.pe[:T][None, :, None, :]
        f = E.mean(2).reshape(B * T, 1, d)
        h = f + self.fuse(f, E.reshape(B * T, M, d), E.reshape(B * T, M, d), need_weights=False)[0]
        h = self.temporal(h.reshape(B, T, d), src_key_padding_mask=~mask)
        delta = self.out(h).squeeze(-1)
        if self.use_prior:
            q = p[..., 0].clamp(0.01, 0.99)
            return torch.sigmoid(torch.log(q / (1 - q)) + delta)
        return torch.sigmoid(delta)


def predict(model, loader, device):
    model.eval()
    out = {}
    with torch.no_grad():
        for keys, xs, p, g, mask in loader:
            y = model([x.to(device) for x in xs], p.to(device), mask.to(device)).cpu().numpy()
            for i, k in enumerate(keys):
                out[k] = y[i, :int(mask[i].sum())]
    return out


def evaluate(D, keys, scores):
    pv = [video_metrics(scores[k], D.gt(k)) for k in keys]
    return aggregate(pv), {k: v for k, v in zip(keys, pv)}


def train_head(D, prior, train_keys, use_prior, use_pe, seed, device, workers):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mk = lambda keys, shuffle: torch.utils.data.DataLoader(
        VideoSet(D, keys, prior), batch_size=BATCH, shuffle=shuffle, collate_fn=collate, num_workers=workers,
        generator=torch.Generator().manual_seed(seed), persistent_workers=workers > 0)
    tr, va = mk(train_keys, True), mk(D.split['val_keys'], False)
    k0 = train_keys[0]
    dims = [D.feat(m, k0).shape[1] for m in 'VTA'] + ([prior[k0].shape[1]] if use_prior else [])
    model = Head(dims, use_prior, use_pe).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=0)
    best, best_state, wait, ep = -np.inf, None, 0, 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        for _, xs, p, g, mask in tr:
            mask = mask.to(device)
            y = model([x.to(device) for x in xs], p.to(device), mask)
            loss = F.mse_loss(y[mask], g.to(device)[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
        (tau, rho, _, _), _ = evaluate(D, D.split['val_keys'], predict(model, va, device))
        if tau + rho > best:
            best, best_state, wait = tau + rho, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, ep, mk


def run_seed(D, seed, device, out, workers):
    path = f'{out}/results_seed{seed}.pkl'
    res = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    prior = build_prior(D, seed, device, out)
    test = D.split['test_keys']
    if 'ours (unsupervised)' not in res:
        res['ours (unsupervised)'] = evaluate(D, test, {k: prior[k][:, 0] for k in test})
        res['position: earlier is better'] = evaluate(D, test, {k: 1 - np.arange(len(prior[k])) / max(len(prior[k]) - 1, 1)
                                                               for k in test})
        pickle.dump(res, open(path, 'wb'))
    perm = list(np.random.RandomState(1000 + seed).permutation(D.split['train_keys']))
    n_all = len(perm)
    conds = [(f'ours + head, PE (N = {n_all})', True, True, n_all),
             (f'ours + head, no PE (N = {n_all})', True, False, n_all),
             (f'head without prior, PE (N = {n_all})', False, True, n_all)]
    conds += [(f'ours + head, PE (N = {n})', True, True, n) for n in CURVE if n < n_all]
    for lb, up, pe, n in conds:
        if lb in res:
            continue
        t0 = time.time()
        model, ep, mk = train_head(D, prior, perm[:n], up, pe, seed, device, workers)
        res[lb] = evaluate(D, test, predict(model, mk(test, False), device))
        res[lb + ' [epochs]'] = ep
        pickle.dump(res, open(path, 'wb'))
        a = res[lb][0]
        print(f'   seed {seed} {lb}: τ {a[0]:.3f} ρ {a[1]:.3f} mAP50 {a[2]:.2f} mAP15 {a[3]:.2f} '
              f'({ep} epochs, {time.time() - t0:.0f}s)', flush=True)


# ------------------------------------------------------------------ report
def report(D, out):
    R = {int(re.search(r'seed(\d+)', p).group(1)): pickle.load(open(p, 'rb'))
         for p in sorted(glob.glob(f'{out}/results_seed*.pkl'))}
    if not R:
        return
    lines = [f'== MoSu, TripleSumm protocol: test = official test set ({len(D.split["test_keys"])} videos); '
             f'train subset {len(D.split["train_keys"])} videos; seeds {sorted(R)}',
             f'   {"row":46s} {"kTau":>14s} {"sRho":>7s} {"mAP50":>7s} {"mAP15":>7s}  {"dτ vs ours":>10s} {"better":>6s} {"p":>8s}']
    test = D.split['test_keys']
    base = np.nanmean([[R[s]['ours (unsupervised)'][1][k][0] for k in test] for s in R], 0)
    bm = np.mean([R[s]['ours (unsupervised)'][0][0] for s in R])
    rows = [r for r in next(iter(R.values())) if not r.endswith('[epochs]')]
    summary = {}
    for lb in rows:
        seeds = [s for s in R if lb in R[s]]
        A = np.array([R[s][lb][0] for s in seeds])
        m, sd = A.mean(0), A.std(0)
        x = np.nanmean([[R[s][lb][1][k][0] for k in test] for s in seeds], 0)
        d = x - base
        ok = np.isfinite(d)
        p = wilcoxon(d[ok]).pvalue if lb != 'ours (unsupervised)' else np.nan
        bt = np.mean(d[ok] > 0) if lb != 'ours (unsupervised)' else np.nan
        ep = [R[s].get(lb + ' [epochs]') for s in seeds]
        summary[lb] = dict(mean=m, std=sd, dtau=m[0] - bm, p=p, better=bt, n_seeds=len(seeds))
        lines.append(f'   {lb:46s} {m[0]:.3f} ± {sd[0]:.3f} {m[1]:7.3f} {m[2]:7.2f} {m[3]:7.2f}  {m[0] - bm:+10.3f} '
                     f'{bt:6.2f} {p:8.2g}' + (f'  epochs {ep}' if ep[0] else ''))
    for lp in sorted(glob.glob(f'{out}/triplesumm_*.log')):
        hits = re.findall(r'TEST Results\] kTau: ([\d.-]+) sRho: ([\d.-]+) mAP50: ([\d.-]+) mAP15: ([\d.-]+)',
                          open(lp).read())
        if hits:
            v = tuple(map(float, hits[-1]))
            name = 'TripleSumm (their code) ' + os.path.basename(lp)[11:-4]
            summary[name] = dict(mean=np.array(v), dtau=v[0] - bm)
            lines.append(f'   {name:46s} {v[0]:.3f}         {v[1]:7.3f} {v[2]:7.2f} {v[3]:7.2f}  {v[0] - bm:+10.3f}')
    for name, v in PAPER.items():
        summary[name] = dict(mean=np.array(v), dtau=v[0] - bm)
        lines.append(f'   {name:46s} {v[0]:.3f}         {v[1]:7.3f} {v[2]:7.2f} {v[3]:7.2f}  {v[0] - bm:+10.3f}')
    txt = '\n'.join(lines)
    print(txt, flush=True)
    open(f'{out}/summary.log', 'w').write(txt + '\n')
    pickle.dump(summary, open(f'{out}/summary.pkl', 'wb'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='dir containing mosu/ (fetch_mosu_official.py)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = Data(a.data)
    print(f'device {a.device}; ' + ', '.join(f'{k} {len(v)}' for k, v in D.split.items()), flush=True)
    if not a.report:
        for s in a.seeds:
            run_seed(D, s, a.device, a.out, a.workers)
    report(D, a.out)


if __name__ == '__main__':
    main()
