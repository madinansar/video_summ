"""Supervised extensions of OUR unsupervised method (comparability only; the main method stays unsupervised).
Baseline in every comparison = our pre-specified method retrained by this script with λ = 0 (paired seeds / splits).

Option 3  Joint fine-tuning of CTVSUM:  L = L_CTVSUM + λ · MSE( n01(LD · GC · UNQ), n01(gtscore) )
          L_CTVSUM is CTVSUM's loss unchanged (align + 0.5 uniform + 0.1 frame-vs-segment + 0.1 UNQ BCE). The score that
          gets the MSE is CTVSUM's own per-frame score on the 200 sampled frames of each training video (gtscore
          sampled at the same frames). λ ∈ LAMBDAS; λ = 0 is plain CTVSUM. Each λ retrains the visual and the text
          model; our recipe is rebuilt from the λ-trained terms:
            TVSum / SumMe / MoSu  0.7 n01(raw LD · raw GC · UNQ_v) + 0.3 n01(LD_t · GC_t · UNQ_t)   (hybrid + text)
            VideoXum              n01(LD_v · raw GC_v) + 0.2 shot GC_v                             (nested pick + shot GC)
          'λ nested' picks λ per (seed, split) on validation videos only (other splits' test videos not in this split's
          test set, scored by models that held them out), as nested_picks in results_table.py.
Option 2  TripleSumm-style supervised head with our score as prior:
            tokens per frame: visual, text (if any), prior = [our score, all LD / GC / UNQ terms, shot GC / LD]
            fusion token = mean of the tokens, one cross-attention step per frame (query fusion token, keys tokens),
            2-layer temporal transformer (no positional encoding), head Linear-GELU-LN-Linear
            ŝ = sigmoid( logit(clip(our score)) + Δ ),  Δ's last layer zero-initialised -> before training ŝ = ours
            loss MSE( ŝ, n01(gtscore) ) as TripleSumm (Eq. 7). Prior = our λ = 0 score (CTVSUM never sees labels).
          TVSum / SumMe: the prior is OUR FULL METHOD, i.e. the main nested pick of that (seed, split)
            (text_exp_logs/nested_{name}_picks.json from make_nested_picks.py: frame recipe + 0.2 shot terms +
            0.2 no-title LLM saliency), rebuilt from this script's λ = 0 terms (the term cache only covers test
            videos, the head also needs the training videos). Its own score is the row 'ours: full method'.
            Extra row 'ours (hybrid + text) + supervised head': same head and tokens, starting from hybrid + text.
          Label curve: first k videos of the fixed permutation used in supervised_reference.py.
          Ablation 'head, no prior': same head on visual (+ text) tokens only, ŝ = sigmoid(Δ), normal init.
          Updates per head = clip(40 epochs · videos, 800, 10000), Adam 1e-4, one full video per update.
Option 3b (--joint bce, DR-DSN_sup style, Zhou et al. AAAI 2018 Eq. 14): the joint term is binary cross-entropy of
          the same CTVSUM score against the binary keyframe labels gtsummary (both classes; DR-DSN's log-likelihood of
          keyframes only would be degenerate for a min-max-normalised score). --no-heads skips option 2 (smoke tests).
Evaluation identical to the workbook (F1 knapsack 15%, τ, ρ, mAP@5, shot AP; TVSum / SumMe CTVSUM transform).

Runs anywhere; CUDA used when available. One result file per (dataset, seed, split) in --out, so an interrupted
Kaggle / Colab session resumes where it stopped.
  python ctvsum_supervised.py --data data/interim --out text_exp_logs/ctvsum_supervised --names tvsum summe
  python ctvsum_supervised.py ... --report        (summary only, from the result files)
"""
import argparse
import json
import os
import pickle
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, rankdata, spearmanr, wilcoxon

import vsum_tools
from attention import TransformerEncoder

VIS = {'tvsum': 'google_pool5', 'summe': 'google_pool5', 'mosu': 'clip', 'videoxum': 'clip'}
TXT = {'tvsum': 'cap-mpnet-qwen', 'summe': 'cap-mpnet-qwen', 'mosu': 'roberta'}
SEEDS = {'tvsum': [0, 1, 2, 3, 4], 'summe': [0, 1, 2, 3, 4], 'mosu': [0, 1, 2, 3, 4], 'videoxum': [0, 1, 2]}
CLIP_STEPS = {'tvsum': 4, 'summe': 4, 'mosu': 2, 'videoxum': 2}
KS = {'tvsum': [5, 10, 20], 'summe': [5, 10], 'mosu': [5, 10, 20, 50, 100, 200],
      'videoxum': [5, 10, 20, 50, 100, 200]}
LAMBDAS = [0.0, 1.0, 10.0, 100.0]
W_FUSE, W_SHOT = 0.7, 0.2
HP = dict(lr=1e-4, wd=1e-4, ratio_k1=0.1, alpha=0.5, num_frames=200, n_layer=4, n_head=1, epochs=40)
BATCH = {'summe': 8}                       # as make_cfg (main_ablations.py); others 32
EPOCHS_HEAD, LR_HEAD, MIN_UPD, MAX_UPD = 40, 1e-4, 800, 10000
OURS = 'ours (λ = 0, retrained here)'
JOINT = 'mse'                              # --joint: 'mse' (gtscore) or 'bce' (binary keyframes gtsummary)
JL = {'mse': 'joint MSE', 'bce': 'joint BCE keyframes', 'full': 'joint MSE on full recipe'}
NO_HEADS = False
FULL = 'ours: full method (nested pick, λ = 0, retrained here)'
ADDONS = ['visual shot GC', 'visual shot LD', 'text shot GC', 'text shot LD', 'saliency']


def n01(x):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def tn01(x):                                # torch, per row
    return (x - x.min(-1, keepdim=True)[0]) / (x.max(-1, keepdim=True)[0] - x.min(-1, keepdim=True)[0] + 1e-9)


# ------------------------------------------------------------------ CTVSUM (copy of LitModel, no Lightning)
class CTVSUM(nn.Module):
    def __init__(self, d_inp):
        super().__init__()
        self.model = TransformerEncoder(d_inp=d_inp, n_layers=HP['n_layer'], n_head=HP['n_head'],
                                        num_patches=HP['num_frames'])
        self.bce = nn.BCELoss()

    def values(self, feats, proj, scores, train):
        """LitModel.get_values with ratio_s = 0 (CTVSUM default)."""
        with torch.no_grad():
            nf = F.normalize(feats, p=2, dim=-1)
            sort_ids = torch.argsort(torch.einsum('bmc, bnc -> bmn', nf, nf), -1, descending=True)
        npj = F.normalize(proj, p=2, dim=-1)
        diff = 2 - 2 * torch.einsum('bmc, bnc -> bmn', npj, npj)
        K1 = int(feats.shape[1] * HP['ratio_k1'])
        laln = torch.gather(diff, -1, sort_ids[:, :, :K1]).mean(-1)
        lunif = diff.mul(-2).exp().mean(-1).log()
        if not train:
            return laln, lunif
        b, L, c = proj.shape
        seg = F.normalize(proj.reshape(b * 20, L // 20, c).mean(1), dim=1)   # rearrange 'b (s l) c -> (b s) l c'
        lunif_fv = torch.einsum('bmc, nc -> bmn', npj, seg).mul(4).exp().mean(-1).log()
        tgt = tn01(lunif_fv) * 0.5 + 0.25
        lunq = self.bce(scores, 1 - tgt.detach())
        return laln, lunif, lunif_fv, lunq

    @torch.no_grad()
    def components(self, x, device):
        f = torch.tensor(x, dtype=torch.float32, device=device)[None]
        proj, unq = self.model(f)
        lr, ur = self.values(f, f, unq, False)
        la, lu = self.values(f, proj, unq, False)
        c = {'laln_raw': lr, 'lunif_raw': ur, 'laln': la, 'lunif': lu, 'unq': unq}
        return {k: n01(v.flatten().cpu().numpy()) for k, v in c.items()}


def sample_ids(L, rng):
    n = HP['num_frames']
    if L >= n:
        return np.sort(rng.permutation(L)[:n])
    return np.floor(np.arange(n) * L / n).astype(int)            # F.interpolate(mode='nearest')


def train_ctvsum(X, G, lam, seed, batch, device):
    """X, G: lists of (L, d) features and (L,) gtscore of the training videos."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    m = CTVSUM(X[0].shape[1]).to(device)
    opt = torch.optim.Adam(m.model.parameters(), lr=HP['lr'], weight_decay=HP['wd'])
    m.train()
    for _ in range(HP['epochs']):
        order = rng.permutation(len(X))
        for i in range(0, len(order), batch):
            ids = [sample_ids(len(X[j]), rng) for j in order[i:i + batch]]
            xb = torch.tensor(np.stack([X[j][s] for j, s in zip(order[i:i + batch], ids)]), dtype=torch.float32,
                              device=device)
            out, sc = m.model(xb)
            laln, lunif, lfv, lunq = m.values(xb, out, sc, True)
            loss = laln.mean() + HP['alpha'] * lunif.mean() + 0.1 * lfv.mean() + 0.1 * lunq
            if lam > 0:
                gb = torch.tensor(np.stack([n01(G[j][s]) for j, s in zip(order[i:i + batch], ids)]),
                                  dtype=torch.float32, device=device)
                shat = tn01(tn01(laln) * tn01(lunif) * sc)
                if JOINT == 'bce':
                    loss = loss + lam * F.binary_cross_entropy(shat.clamp(1e-4, 1 - 1e-4), (gb > 0.5).float())
                else:
                    loss = loss + lam * F.mse_loss(shat, gb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


def terms_t(c, ld, gc, unq):
    """terms() in torch on per-row 0..1 components (differentiable through the trained ones)."""
    s = c['laln_raw' if ld == 'raw' else 'laln']
    if gc != 'none':
        s = s * c['lunif_raw' if gc.startswith('raw') else 'lunif']
    return s * c['unq'] if unq else s


def train_joint_full(XV, XT, G, AD, pk, lam, seed, batch, device):
    """Option 3c: visual + text CTVSUM trained TOGETHER; each keeps its own CTVSUM loss, plus
    lam * MSE(full_recipe(pick) on the sampled frames, gtscore). Raw terms, shot terms and saliency enter as
    constants (no weights), so the gradient teaches the trained terms what the untrained ones miss."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    use_t = pk['text'] is not None
    mv = CTVSUM(XV[0].shape[1]).to(device)
    mt = CTVSUM(XT[0].shape[1]).to(device) if use_t else None
    params = list(mv.model.parameters()) + (list(mt.model.parameters()) if use_t else [])
    opt = torch.optim.Adam(params, lr=HP['lr'], weight_decay=HP['wd'])
    mv.train()
    if use_t:
        mt.train()
    tt = lambda a: torch.tensor(np.stack(a), dtype=torch.float32, device=device)

    def comps(m, xb):
        out, sc = m.model(xb)
        laln, lunif, lfv, lunq = m.values(xb, out, sc, True)
        with torch.no_grad():
            lr_, ur_ = m.values(xb, xb, sc, False)
        c = {'laln': tn01(laln), 'lunif': tn01(lunif), 'laln_raw': tn01(lr_), 'lunif_raw': tn01(ur_), 'unq': tn01(sc)}
        return c, laln.mean() + HP['alpha'] * lunif.mean() + 0.1 * lfv.mean() + 0.1 * lunq

    for _ in range(HP['epochs']):
        order = rng.permutation(len(XV))
        for i in range(0, len(order), batch):
            js = order[i:i + batch]
            ids = [sample_ids(len(XV[j]), rng) for j in js]
            cv, loss = comps(mv, tt([XV[j][s] for j, s in zip(js, ids)]))
            sc = tn01(terms_t(cv, *pk['visual']))
            if use_t:
                ct, lt = comps(mt, tt([XT[j][s] for j, s in zip(js, ids)]))
                loss = loss + lt
                sc = pk['w'] * sc + (1 - pk['w']) * tn01(terms_t(ct, *pk['text']))
            if pk['addons']:
                sc = sc + W_SHOT * tt([sum(AD[j][n][s] for n in pk['addons']) for j, s in zip(js, ids)])
            gb = tt([n01(G[j][s]) for j, s in zip(js, ids)])
            loss = loss + lam * F.mse_loss(tn01(sc), gb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return mv.eval(), (mt.eval() if use_t else None)


# ------------------------------------------------------------------ option 2: residual head
class Head(nn.Module):
    def __init__(self, dims, prior, d=128):
        super().__init__()
        self.prior = prior
        self.emb = nn.ModuleList([nn.Sequential(nn.Linear(di, d), nn.LayerNorm(d)) for di in dims])
        self.fuse = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, activation='gelu', batch_first=True), 2)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, 1))
        if prior:
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

    def forward(self, xs, p=None):
        E = torch.stack([e(x) for e, x in zip(self.emb, xs)], 1)              # (T, M, d)
        f = E.mean(1, keepdim=True)
        h = f + self.fuse(f, E, E, need_weights=False)[0]                      # per-frame cross-modal fusion
        h = self.temporal(h.transpose(0, 1))[0]                                # (T, d)
        delta = self.out(h).squeeze(-1)
        if self.prior:
            q = p.clamp(0.01, 0.99)
            return torch.sigmoid(torch.log(q / (1 - q)) + delta)
        return torch.sigmoid(delta)


def train_head(tr, prior, seed, device):
    """tr: list of (tokens list (T, d_m) arrays, prior (T,), gt (T,))."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    tt = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    data = [([tt(x) for x in xs], tt(p), tt(n01(g))) for xs, p, g in tr]
    h = Head([x.shape[1] for x in data[0][0]], prior).to(device)
    opt = torch.optim.Adam(h.parameters(), lr=LR_HEAD, weight_decay=1e-5)
    n_upd, done = min(max(EPOCHS_HEAD * len(data), MIN_UPD), MAX_UPD), 0
    h.train()
    while done < n_upd:
        for i in rng.permutation(len(data)):
            xs, p, g = data[i]
            loss = F.mse_loss(h(xs, p), g)
            opt.zero_grad()
            loss.backward()
            opt.step()
            done += 1
            if done >= n_upd:
                break
    return h.eval()


# ------------------------------------------------------------------ terms, recipe, evaluation (as results_table)
def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def shot_terms(feats, shot):
    """shot_level_check.shot_terms (k = 2): shot GC and shot LD per step."""
    ids, inv = np.unique(shot, return_inverse=True)
    x = unit(feats)
    S = unit(np.stack([x[inv == i].mean(0) for i in range(len(ids))]))
    D = 2 - 2 * (S @ S.T)
    n = len(ids)
    if n > 1:
        ld = np.sort(D + np.diag(np.full(n, np.inf)), axis=1)[:, :min(2, n - 1)].mean(1)
        gc = np.log(np.exp(-2 * D).mean(1))
    else:
        ld = gc = np.zeros(1)
    return {'shot GC': n01(gc)[inv], 'shot LD': n01(ld)[inv]}


def recipe(name, cv, ct, st):
    if name == 'videoxum':
        return n01(n01(cv['laln'] * cv['lunif_raw']) + W_SHOT * st['shot GC'])
    v = n01(cv['laln_raw'] * cv['lunif_raw'] * cv['unq'])
    if ct is None:
        return v
    return n01(W_FUSE * v + (1 - W_FUSE) * n01(ct['laln'] * ct['lunif'] * ct['unq']))


def terms(c, ld, gc, unq):
    """adaptive_gc_grid.terms with w = 1 (no soft flip): LD [* GC] [* UNQ], raw or trained."""
    s = c['laln_raw' if ld == 'raw' else 'laln']
    if gc != 'none':
        s = s * c['lunif_raw' if gc.startswith('raw') else 'lunif']
    return s * c['unq'] if unq else s


def full_recipe(pk, cv, ct, addon):
    """OUR full method = nested_tvsum.py candidate pk on one video (same formula as its video_scores)."""
    sc = n01(terms(cv, *pk['visual']))
    if pk['text'] is not None:
        sc = pk['w'] * sc + (1 - pk['w']) * n01(terms(ct, *pk['text']))
    return n01(sc + sum((W_SHOT * addon[n] for n in pk['addons']), np.zeros_like(sc)))


def kendall(x, y):
    return kendalltau(rankdata(-x), rankdata(-y))[0]


def map_top5(gt, s, step):
    c = np.arange(len(gt)) // step
    g = np.array([gt[c == i].mean() for i in np.unique(c)])
    p = np.array([s[c == i].mean() for i in np.unique(c)])
    y = (g > np.median(g)).astype(int)[np.argsort(-p, kind='stable')][:5]
    return 0.0 if y.sum() == 0 else float((np.cumsum(y)[y > 0] / (np.flatnonzero(y) + 1)).mean())


def shot_ap(gt, s, shot):
    ids = np.unique(shot)
    g = np.array([gt[shot == i].mean() for i in ids])
    p = np.array([s[shot == i].mean() for i in ids])
    k = max(1, int(np.ceil(0.2 * len(ids))))
    y = np.zeros(len(ids), int)
    y[np.argsort(-g, kind='stable')[:k]] = 1
    y = y[np.argsort(-p, kind='stable')]
    return float((np.cumsum(y)[y > 0] / (np.flatnonzero(y) + 1)).mean())


def evaluate(name, g, s):
    """(F1, tau, rho, mAP@5, shot AP); F1 / tau / rho exactly as LitModel.evaluate_scores (TVSum / SumMe) and
    adaptive_gc_mosu_exp.evaluate (MoSu / VideoXum)."""
    s = n01(s)
    gt = g['gtscore'][...].astype(np.float64)
    shot = np.searchsorted(g['change_points'][:, 1], g['picks'][...])
    extra = (map_top5(gt, s, CLIP_STEPS[name]), shot_ap(gt, s, shot))
    cps, nfr, nfps, pos = g['change_points'][...], g['n_frames'][()], g['n_frame_per_seg'][...].tolist(), g['picks'][...]
    if name in ('tvsum', 'summe'):
        x = gaussian_filter1d(np.exp(s - 1) if name == 'tvsum' else s + 0.05, 1)
        us = g['user_scores'][...] if name == 'tvsum' else g['user_summary'][...][:, ::15]
        tau = np.mean([kendall(u, x) for u in us])
        rho = np.mean([spearmanr(u, x)[0] for u in us])
        machine = vsum_tools.generate_summary(x, cps, nfr, nfps, pos)
        fm = vsum_tools.evaluate_summary(machine, g['user_summary'][...], 'avg' if name == 'tvsum' else 'max')[0]
        return (fm, tau, rho, *extra)
    x = gaussian_filter1d(s, 1)
    machine = vsum_tools.generate_summary(x, cps, nfr, nfps, pos)
    fm = vsum_tools.evaluate_summary(machine, g['user_summary'][...], 'avg')[0]
    return (fm, kendalltau(gt, x)[0], spearmanr(gt, x)[0], *extra)


# ------------------------------------------------------------------ one (dataset, seed, split)
def run_job(name, seed, split, data, out, device):
    path = f'{out}/{name}_seed{seed}_split{split}.pkl'
    if os.path.exists(path):
        return
    t0 = time.time()
    hv = h5py.File(f'{data}/eccv16_dataset_{name}_{VIS[name]}.h5', 'r')
    ht = h5py.File(f'{data}/eccv16_dataset_{name}_{TXT[name]}.h5', 'r') if name in TXT else None
    sp = json.load(open(f'{data}/splits/{name}_splits.json'))[split]
    train, test = sp['train_keys'], sp['test_keys']
    allk = train + test
    XV = {q: hv[q]['features'][...].astype(np.float32) for q in allk}
    XT = {q: ht[q]['features'][...].astype(np.float32) for q in allk if q in ht} if ht is not None else {}
    GT = {q: hv[q]['gtscore'][...].astype(np.float64) for q in allk}
    LAB = {q: hv[q]['gtsummary'][...].astype(np.float64) for q in allk} if JOINT == 'bce' else GT
    ST = {q: shot_terms(XV[q], np.searchsorted(hv[q]['change_points'][:, 1], hv[q]['picks'][...])) for q in allk}
    STT = {q: shot_terms(XT[q], np.searchsorted(hv[q]['change_points'][:, 1], hv[q]['picks'][...])) for q in XT}
    pf = f'{os.path.dirname(os.path.abspath(__file__))}/text_exp_logs/nested_{name}'
    pick = json.load(open(pf + '_picks.json'))[f'{seed}_{split}'] if os.path.exists(pf + '_picks.json') else None
    addon = pickle.load(open(pf + '_addons.pkl', 'rb')) if pick else None
    batch = BATCH.get(name, 32)
    scores = {}                                                  # row -> {test key: score}
    comps0 = None
    for lam in LAMBDAS:
        keys = allk if lam == 0 else test
        if JOINT == 'full' and lam > 0:
            assert pick and all(q in XT for q in train), 'joint full needs the nested pick and text for all videos'
            mv, mt = train_joint_full([XV[q] for q in train], [XT[q] for q in train], [GT[q] for q in train],
                                      [addon['/' + q] for q in train], pick, lam, seed, batch, device)
            if mt is None:                                       # pick has no text: text terms unused, keep λ = 0
                mt = train_ctvsum([XT[q] for q in train], [GT[q] for q in train], 0, seed, batch, device)
        else:
            mv = train_ctvsum([XV[q] for q in train], [LAB[q] for q in train], lam, seed, batch, device)
            mt = None
        cv = {q: mv.components(XV[q], device) for q in keys}
        ct = {}
        if XT and mt is not None:
            ct = {q: mt.components(XT[q], device) for q in keys if q in XT}
        elif XT:
            tk = [q for q in train if q in XT]
            mt = train_ctvsum([XT[q] for q in tk], [LAB[q] for q in tk], lam, seed, batch, device)
            ct = {q: mt.components(XT[q], device) for q in keys if q in XT}
        tag = OURS if lam == 0 else f'ours + {JL[JOINT]}, λ = {lam:g}'
        scores[tag] = {q: recipe(name, cv[q], ct.get(q), ST[q]) for q in test}
        if pick:
            scores[FULL if lam == 0 else f'ours (full) + {JL[JOINT]}, λ = {lam:g}'] = {
                q: full_recipe(pick, cv[q], ct.get(q), addon['/' + q]) for q in test}
        scores[f'CTVSUM visual, λ = {lam:g}'] = {q: n01(cv[q]['laln'] * cv[q]['lunif'] * cv[q]['unq']) for q in test}
        if lam == 0:
            comps0 = (cv, ct)
        print(f'   {name} seed {seed} split {split}: λ {lam:g} done ({time.time() - t0:.0f}s)', flush=True)
    cv, ct = comps0
    hyb = {q: recipe(name, cv[q], ct.get(q), ST[q]) for q in allk}
    prior = {q: full_recipe(pick, cv[q], ct.get(q), addon['/' + q]) for q in allk} if pick else hyb

    def pvec(q):
        cols = [prior[q]] + [cv[q][k] for k in sorted(cv[q])] + [ST[q]['shot GC'], ST[q]['shot LD']]
        if q in ct:
            cols += [ct[q][k] for k in sorted(ct[q])] + [STT[q]['shot GC'], STT[q]['shot LD']]
        elif ct:
            cols += [np.zeros_like(prior[q])] * 7
        if pick:
            cols += [hyb[q], addon['/' + q]['saliency']]
        return np.stack(cols, 1).astype(np.float32)

    def toks(q, with_prior):
        xs = [XV[q]]
        if ht is not None:
            xs.append(XT.get(q, np.zeros((len(XV[q]), 768), np.float32)))
        return xs + ([pvec(q)] if with_prior else [])

    perm = list(np.random.RandomState(100 * seed + split).permutation(train))
    tag = 'ours (full)' if pick else 'ours'
    heads = [(f'{tag} + supervised head (all labels)', True, None, prior),
             ('supervised head, no prior (all labels)', False, None, prior)]
    heads += [(f'{tag} + supervised head, k = {k}', True, k, prior) for k in KS[name]]
    if pick:
        heads.append(('ours (hybrid + text) + supervised head (all labels)', True, None, hyb))
    tt = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    for lb, wp, k, pr in ([] if NO_HEADS else heads):
        tr = [(toks(q, wp), pr[q], GT[q]) for q in (perm[:k] if k else perm)]
        h = train_head(tr, wp, seed, device)
        with torch.no_grad():
            scores[lb] = {q: h([tt(x) for x in toks(q, wp)], tt(pr[q])).cpu().numpy() for q in test}
    res = {lb: {'/' + q: evaluate(name, hv[q], s) for q, s in d.items()} for lb, d in scores.items()}
    tmp = path + '.tmp'
    pickle.dump({'rows': res, 'seconds': time.time() - t0}, open(tmp, 'wb'))
    os.replace(tmp, path)
    print(f'{name} seed {seed} split {split}: {len(res)} rows, {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------ summary (our λ = 0 method as baseline)
def report(name, data, out, log):
    splits = json.load(open(f'{data}/splits/{name}_splits.json'))
    R = {}
    for sd in SEEDS[name]:
        for s in range(5):
            p = f'{out}/{name}_seed{sd}_split{s}.pkl'
            if os.path.exists(p):
                R[(sd, s)] = pickle.load(open(p, 'rb'))['rows']
    if not R:
        return None
    rows = list(next(iter(R.values())))
    # λ nested: per (seed, split), the λ with the best mean τ on held-out validation videos of the other splits
    lam_rows = [OURS] + [f'ours + {JL[JOINT]}, λ = {lam:g}' for lam in LAMBDAS[1:]]
    picks = {}
    for (sd, s) in R:
        te = set(splits[s]['test_keys'])
        val = [[R[(sd, j)][lb]['/' + q][1] for lb in lam_rows] for j in range(5) if j != s and (sd, j) in R
               for q in splits[j]['test_keys'] if q not in te]
        picks[(sd, s)] = lam_rows[int(np.nanargmax(np.nanmean(val, 0)))] if val else OURS
        R[(sd, s)][f'ours + {JL[JOINT]}, λ nested (validation)'] = R[(sd, s)][picks[(sd, s)]]
    rows.insert(rows.index(lam_rows[-1]) + 1, f'ours + {JL[JOINT]}, λ nested (validation)')
    full_rows = [FULL] + [f'ours (full) + {JL[JOINT]}, λ = {lam:g}' for lam in LAMBDAS[1:]]
    if all(lb in rows for lb in full_rows):
        for (sd, s) in R:
            te = set(splits[s]['test_keys'])
            val = [[R[(sd, j)][lb]['/' + q][1] for lb in full_rows] for j in range(5) if j != s and (sd, j) in R
                   for q in splits[j]['test_keys'] if q not in te]
            R[(sd, s)][f'ours (full) + {JL[JOINT]}, λ nested (validation)'] = \
                R[(sd, s)][full_rows[int(np.nanargmax(np.nanmean(val, 0)))] if val else FULL]
        rows.insert(rows.index(full_rows[-1]) + 1, f'ours (full) + {JL[JOINT]}, λ nested (validation)')
    seeds = sorted({sd for sd, _ in R})

    def std_mean(lb):
        ps = np.array([np.mean([np.nanmean(list(R[(sd, s)][lb].values()), 0) for s in range(5) if (sd, s) in R], 0)
                       for sd in seeds])
        return ps.mean(0), ps.std(0)

    def distinct(lb):
        pv = {}
        for v in R.values():
            for q, r in v[lb].items():
                pv.setdefault(q, []).append(r)
        return {q: np.nanmean(x, 0) for q, x in pv.items()}

    out_rows = {}
    w = lambda t: (print(t, flush=True), log.write(t + '\n'))
    lam_of = dict(zip(lam_rows, [f'{lam:g}' for lam in LAMBDAS]))
    for ref in [OURS] + ([FULL] if FULL in rows else []):
        base = distinct(ref)
        ks = sorted(base)
        bt = np.array([base[q][1] for q in ks])
        bm = std_mean(ref)[0]
        w(f'\n== {name}: baseline = {ref}; {len(R)} models (seeds {seeds}); {len(ks)} distinct test videos')
        if ref == OURS:
            w('   λ nested picks per (seed, split): ' + ', '.join(f'{k}: {lam_of[picks[k]]}' for k in sorted(picks)))
        w(f'   {"row":52s} {"F1":>6s} {"tau":>16s} {"rho":>7s} {"mAP@5":>6s} {"shotAP":>6s} {"dtau":>8s} '
          f'{"better":>6s} {"p":>8s}')
        for lb in rows:
            m, sd = std_mean(lb)
            pv = distinct(lb)
            d = np.array([pv[q][1] for q in ks]) - bt
            ok = np.isfinite(d)
            p = wilcoxon(d[ok]).pvalue if lb != ref and np.any(d[ok] != 0) else np.nan
            b = np.mean(d[ok] > 0) if lb != ref else np.nan
            out_rows.setdefault(ref, {})[lb] = dict(mean=m, std=sd, dtau=m[1] - bm[1], p=p, better=b)
            w(f'   {lb:52s} {m[0]:6.2%} {m[1]:.4f} ± {sd[1]:.4f} {m[2]:.4f} {m[3]:6.3f} {m[4]:6.3f} '
              f'{m[1] - bm[1]:+8.4f} {b:6.2f} {p:8.2g}')
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/interim')
    ap.add_argument('--out', default='text_exp_logs/ctvsum_supervised')
    ap.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    ap.add_argument('--seeds', nargs='+', type=int, default=None, help='default: SEEDS per dataset')
    ap.add_argument('--splits', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--report', action='store_true', help='only print the summary of existing result files')
    ap.add_argument('--joint', choices=['mse', 'bce', 'full'], default='mse', help='option 3 label term (bce = DR-DSN style)')
    ap.add_argument('--lambdas', nargs='+', type=float, default=None, help='default: LAMBDAS (must start with 0)')
    ap.add_argument('--no-heads', action='store_true', help='skip option 2 heads')
    a = ap.parse_args()
    global JOINT, NO_HEADS, LAMBDAS
    JOINT, NO_HEADS = a.joint, a.no_heads
    if a.lambdas:
        assert a.lambdas[0] == 0, 'λ = 0 (our method) must come first'
        LAMBDAS = a.lambdas
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    print(f'device {a.device}', flush=True)
    if not a.report:
        for name in a.names:
            for sd in (a.seeds or SEEDS[name]):
                for s in a.splits:
                    run_job(name, sd, s, a.data, a.out, a.device)
    with open(f'{a.out}/summary.log', 'a') as log:
        summ = {n: report(n, a.data, a.out, log) for n in a.names}
    pickle.dump(summ, open(f'{a.out}/summary_{"_".join(a.names)}.pkl', 'wb'))


if __name__ == '__main__':
    main()
