"""Recompute every training-free / cached recipe of the thesis with ALL metrics, one protocol per dataset (no titles).

Metrics per test video (one (seed, split) model at a time, the model's own test videos):
  F1         knapsack 15% summary vs user summaries (CTVSUM's evaluator: TVSum / SumMe LitModel.evaluate_scores with
             its dataset transform; MoSu / VideoXum adaptive_gc_mosu_exp.evaluate), Gaussian sigma 1 as in CTVSUM
  tau, rho   Kendall / Spearman (TVSum: vs each user, averaged; SumMe: vs each user summary; MoSu / VideoXum: vs gtscore)
  mAP@5      highlight-detection protocol of UMT / QD-DETR / UniVTG on TVSum: 2 s clips (TVSum / SumMe 4 steps of 15
             frames at ~30 fps; MoSu / VideoXum 2 steps, ASSUMING 1 step = 1 s), clip gt = mean gtscore, positive =
             clip gt above the video's median clip gt, rank clips by mean predicted score, AP over the top 5
  shot AP    KTS shots, positive = top 20% shots by mean gtscore, AP over the full ranking (supervised_objectives_exp)
Aggregation (the standard protocol): mean over test videos of a split -> mean over splits -> mean ± std over seeds.
Also: 'distinct' = per video mean over the models that held it out, then mean over distinct videos (the protocol of
level_grid / and_attention / attention_replace / few-shot logs), and a Wilcoxon on distinct videos vs trained CTVSUM.
Rows are the recipes of summary_results, adaptive_gc_grid (nested selection reproduced from the grid cache),
level_grid, shot checks, and_attention_check, attention_replace_check; each defined exactly as in its script.

Usage: PYTHONPATH=. python experiments/results_table.py [--names tvsum summe mosu videoxum] [--workers 4]   -> text_exp_logs/results_table_{name}.pkl
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch

from adaptive_gc_grid import CTVSUM, CTVSUM_TEXT, FEATS, HYBRID, RAW_LD, RECIPES, W_FUSE, norm01, terms
from and_attention_check import received
from few_shot_calibration import untrained_ld_gc
from shot_level_check import shot_terms

W = 0.2
VIS = {'tvsum': 'google_pool5', 'summe': 'google_pool5', 'mosu': 'clip', 'videoxum': 'clip'}
TXT = {'tvsum': 'cap-mpnet-qwen', 'summe': 'cap-mpnet-qwen', 'mosu': 'roberta'}
CLIP_STEPS = {'tvsum': 4, 'summe': 4, 'mosu': 2, 'videoxum': 2}


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def map_top5(gt, s, step):
    c = np.arange(len(gt)) // step
    g = np.array([gt[c == i].mean() for i in np.unique(c)])
    p = np.array([s[c == i].mean() for i in np.unique(c)])
    y = (g > np.median(g)).astype(int)[np.argsort(-p, kind='stable')][:5]
    if y.sum() == 0:
        return 0.0
    return float((np.cumsum(y)[y > 0] / (np.flatnonzero(y) + 1)).mean())


def shot_ap(gt, s, shot):
    ids = np.unique(shot)
    g = np.array([gt[shot == i].mean() for i in ids])
    p = np.array([s[shot == i].mean() for i in ids])
    k = max(1, int(np.ceil(0.2 * len(ids))))
    y = np.zeros(len(ids), int)
    y[np.argsort(-g, kind='stable')[:k]] = 1
    y = y[np.argsort(-p, kind='stable')]
    return float((np.cumsum(y)[y > 0] / (np.flatnonzero(y) + 1)).mean())


def rec(cv, ct, rc, w=1.0):
    v = norm01(terms(cv, *rc[0], w))
    return v if rc[1] is None or ct is None else W_FUSE * v + (1 - W_FUSE) * norm01(terms(ct, *rc[1], 1.0))


def untrained(x, shot):
    """level_grid / and_attention terms of one modality (untrained), plus received attention."""
    x = unit(x)
    ld, gc = untrained_ld_gc(x)
    st = shot_terms(x, shot, ks=(2,))
    T = {'LD': ld, 'GC': gc, 'shot LD': st['LD k2'], 'shot GC': st['GC'], 'length': st['length']}
    S = x @ x.T
    for tau in (0.05, 0.2):
        lr = np.log(received(S, tau) + 1e-12)
        T[f'Rt{tau}'], T[f'Rr{tau}'] = norm01(lr), norm01(-lr)
    return T


def fam(T, f, unq=None, level='frame+shot', ld=None, a='LD', b='GC'):
    ld = T[a] if ld is None else ld
    frame = ld * (T[b] if f == 'typicality' else 1.0) * (unq if unq is not None else 1.0)
    shot = T['shot GC'] if f == 'typicality' else T['shot LD']
    return {'frame': frame, 'shot': shot, 'frame+shot': norm01(frame) + W * shot}[level]


def fused(Tv, Tt, f, uv=None, ut=None, level='frame+shot', ld=None, a='LD', b='GC'):
    s = norm01(fam(Tv, f, uv, level, ld, a, b))
    if Tt is not None:
        s = W_FUSE * s + (1 - W_FUSE) * norm01(fam(Tt, f, ut, level, ld, a, b))
    return s


def rows_for(name, cv, ct, Tv, Tt, w_soft, sal, clip, nested):
    """label -> (group, score). Groups: baseline / positive / negative / family / attention."""
    has_t = Tt is not None
    L = len(Tv['LD'])
    R = {}
    R['CTVSUM visual (trained, paper)'] = ('baseline', rec(cv, None, CTVSUM))
    R['untrained LD (Pang et al. L*)'] = ('baseline', rec(cv, None, RAW_LD))
    R['untrained LD x GC'] = ('baseline', rec(cv, None, (('raw', 'raw', 0), None)))
    R['position: earlier is better'] = ('baseline', 1 - np.arange(L) / max(L - 1, 1))
    R['shot length: shorter is better'] = ('baseline', 1 - Tv['length'])
    if name != 'videoxum':
        R['CTVSUM + soft spike flip (visual)'] = ('negative', rec(cv, None, (('trained', 'trained-soft', 1), None), w_soft))
    if name == 'videoxum':
        nest = norm01(terms(cv, 'trained', 'raw', 0, 1.0))          # picked in all 5 VideoXum splits
        R['nested pick: trained LD x raw GC'] = ('positive', nest)
        R['nested pick + 0.2 visual shot GC'] = ('positive', nest + W * Tv['shot GC'])
        R['visual shot GC alone'] = ('positive', Tv['shot GC'])
        R['nested pick + 0.2 visual shot LD'] = ('negative', nest + W * Tv['shot LD'])
        base = None
    else:
        R['CTVSUM + text (trained, 0.7/0.3)'] = ('positive', rec(cv, ct, CTVSUM_TEXT))
        R['text only (trained CTVSUM on text)'] = ('negative', norm01(terms(ct, 'trained', 'trained', 1, 1.0)))
        R['hybrid visual (raw LD x raw GC x trained UNQ)'] = ('positive', rec(cv, None, (('raw', 'raw', 1), None)))
        base = rec(cv, ct, HYBRID)
        R['hybrid + text (pre-specified)'] = ('positive', base)
        if nested is not None:
            R['nested selection over 260 recipes'] = ('positive', rec(cv, ct, nested, w_soft))
        R['hybrid + text + 0.2 text shot GC'] = ('positive' if name == 'tvsum' else 'negative', base + W * Tt['shot GC'])
        R['hybrid + text + 0.2 visual shot GC'] = ('positive' if name == 'mosu' else 'negative', base + W * Tv['shot GC'])
        R['hybrid + text + 0.2 visual shot LD'] = ('positive' if name == 'summe' else 'negative', base + W * Tv['shot LD'])
        rawld = rec(cv, None, RAW_LD)
        R['untrained LD + 0.2 visual shot LD'] = ('positive' if name == 'summe' else 'negative', rawld + W * Tv['shot LD'])
        if sal is not None:
            R['hybrid + text + 0.2 LLM saliency (no title)'] = ('positive' if name == 'tvsum' else 'negative', base + W * sal)
            R['hybrid + text + 0.2 text shot GC + 0.2 saliency'] = ('positive' if name == 'tvsum' else 'negative',
                                                                   base + W * Tt['shot GC'] + W * sal)
        if clip is not None:
            v, c = clip
            S = v @ c.T
            A = np.exp(100 * (S - S.max(1, keepdims=True)))
            A /= A.sum(1, keepdims=True)
            rar = (A / A.sum(0, keepdims=True)).sum(1)
            R['hybrid + text + 0.2 cross-modal rarity (CLIP attention)'] = ('negative', base + W * norm01(rar))
    # families (level_grid): untrained LD / GC / shot terms, UNQ from the trained model of this split
    uv = np.asarray(cv['unq'], np.float64)
    ut = np.asarray(ct['unq'], np.float64) if has_t else None
    ms = [('V', None)] + ([('V+T', Tt)] if has_t else [])
    for mlab, Tm in ms:
        for f in ('typicality', 'rarity'):
            for unq in (False, True):
                for lv in ('frame', 'shot', 'frame+shot'):
                    if lv == 'shot' and unq:
                        continue
                    R[f'family {mlab} | {lv} | {f}{" x UNQ" if unq else ""}'] = (
                        'family', fused(Tv, Tm, f, uv if unq else None, ut if unq else None, lv))
    # attention / AND on the untrained frame+shot families (and_attention_check, attention_replace_check)
    Tm = Tt if has_t else None
    mlab = 'V+T' if has_t else 'V'
    for f in ('typicality', 'rarity'):
        sign = 1 if f == 'typicality' else -1
        b = fused(Tv, Tm, f)
        r_v = Tv['Rt0.2'] if sign > 0 else Tv['Rr0.2']
        R[f'attn {mlab} {f} + 0.2 received attention V global tau 0.2'] = ('attention', b + W * r_v)
        if has_t:
            r_t = Tt['Rt0.2'] if sign > 0 else Tt['Rr0.2']
            R[f'attn {mlab} {f} + 0.2 received attention T global tau 0.2'] = ('attention', b + W * r_t)
            R[f'attn {mlab} {f} AND prod (LD_v x LD_t)'] = ('attention', fused(Tv, Tm, f, ld=Tv['LD'] * Tt['LD']))
            R[f'attn {mlab} {f} AND min'] = ('attention', fused(Tv, Tm, f, ld=np.minimum(Tv['LD'], Tt['LD'])))
        if f == 'typicality':
            R[f'attn {mlab} typicality GC -> R (tau 0.2)'] = ('attention', fused(Tv, Tm, f, b='Rt0.2'))
            R[f'attn {mlab} typicality LD -> R (tau 0.05)'] = ('attention', fused(Tv, Tm, f, a='Rr0.05'))
            R[f'attn {mlab} typicality both -> R'] = ('attention', fused(Tv, Tm, f, a='Rr0.05', b='Rt0.2'))
        else:
            R[f'attn {mlab} rarity LD -> R (tau 0.05)'] = ('attention', fused(Tv, Tm, f, a='Rr0.05'))
    return R


def task(args):
    name, seed, s, nested = args
    from adaptive_gc_exp import make_cfg
    from lit_models.lit_aln_uni_adaptive import gc_weight
    from video_stats import video_stats
    cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
    cvd = cache[(VIS[name], seed, s)]
    ctd = cache.get((TXT[name], seed, s)) if name in TXT else None
    hv = h5py.File(f'data/interim/eccv16_dataset_{name}_{VIS[name]}.h5', 'r')
    ht = h5py.File(f'data/interim/eccv16_dataset_{name}_{TXT[name]}.h5', 'r') if name in TXT else None
    sal = clipf = None
    if name in ('tvsum', 'summe'):
        from datasets import DPLDatasetRand
        from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
        from text_saliency_fusion import step_saliency
        sal, _ = step_saliency(name, 'data/interim/saliency', 'notitle')
        clipf = (h5py.File(f'data/interim/eccv16_dataset_{name}_clip-img.h5', 'r'),
                 h5py.File(f'data/interim/eccv16_dataset_{name}_clip-cap-qwen.h5', 'r'))
        cfg = make_cfg(name, s, 'google_pool5', 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()
        videos = [(v.name, v) for v in DPLDatasetRand(cfg.data, 'test').test_data]

        def evalf(v, sc):
            ev.evaluate_scores(v, torch.tensor(sc))
            return ev.fms[-1], ev.tau_list[-1], ev.r_list[-1]
    else:
        from adaptive_gc_mosu_exp import evaluate
        videos = [(k, hv[k.lstrip('/')]) for k in sorted(cvd)]
        evalf = evaluate
    gc_cfg = dict(make_cfg(name if name != 'videoxum' else 'mosu', 0, VIS[name], 'soft',
                           d_inp=hv[videos[0][0].lstrip('/')]['features'].shape[1]).adaptive_gc)
    out = {}
    for k, v in videos:
        h = k.lstrip('/')
        g = hv[h]
        shot = np.searchsorted(g['change_points'][:, 1], g['picks'][...])
        feats = g['features'][...]
        Tv = untrained(feats, shot)
        Tt = untrained(ht[h]['features'][...], shot) if ht is not None and h in ht else None
        w_soft = gc_weight(video_stats(feats), gc_cfg)
        clip = None if clipf is None else (unit(clipf[0][h]['features'][...]), unit(clipf[1][h]['features'][...]))
        R = rows_for(name, cvd[k], ctd[k] if ctd is not None else None, Tv, Tt, w_soft,
                     None if sal is None else sal[k], clip, nested)
        gt = g['gtscore'][...].astype(np.float64)
        res = {}
        for lb, (grp, sc) in R.items():
            sc = norm01(np.nan_to_num(np.asarray(sc, np.float64)))
            f1, t, r = evalf(v, sc)
            res[lb] = (grp, f1, t, r, map_top5(gt, sc, CLIP_STEPS[name]), shot_ap(gt, sc, shot))
        out[k] = res
    return seed, s, out


def nested_picks(name):
    """Reproduce adaptive_gc_grid.nested_choice from its cache: per (seed, split) the recipe with the best mean tau on
    the other splits' test videos that are not in this split's test set."""
    path = f'text_exp_logs/adaptive_gc_grid_{name}.pkl'
    if not os.path.exists(path):
        return {}
    entries = pickle.load(open(path, 'rb'))
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    picks = {}
    for (seed, s) in entries:
        test = set(splits[s]['test_keys'])
        val = [entries[(seed, j)]['/' + k][:, 1] for j in range(5) if j != s
               for k in splits[j]['test_keys'] if k not in test]
        picks[(seed, s)] = RECIPES[int(np.nanargmax(np.nanmean(val, axis=0)))]
    return picks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for name in args.names:
        path = f'text_exp_logs/results_table_{name}.pkl'
        if os.path.exists(path):
            print(f'{name}: cached {path}')
            continue
        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        entries = sorted({(sd, s) for f, sd, s in cache if f == VIS[name]})
        picks = nested_picks(name)
        with Pool(args.workers) as pool:
            res = pool.map(task, [(name, sd, s, picks.get((sd, s))) for sd, s in entries])
        pickle.dump({(sd, s): out for sd, s, out in res}, open(path, 'wb'))
        print(f'{name}: {len(entries)} models done -> {path}', flush=True)


if __name__ == '__main__':
    main()
