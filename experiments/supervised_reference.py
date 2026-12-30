"""Supervised comparability check, with OUR unsupervised method as the baseline. Main work stays unsupervised.

(1) Supervised reference: the 2-layer transformer of supervised_objectives_exp (Scorer, loss_fn), trained on gtscore
    of the training split only, same 5 splits / seeds / evaluator / features as results_table.
      sup V regress      visual features, MSE on gtscore  (the usual supervised summarizer)
      sup V rank         visual features, pairwise RankNet on gtscore (highlight-detection objective)
      sup V+T regress    visual ++ text features (same text stream as our method; not VideoXum)
    The scorer has no positional encoding, so it cannot learn the MoSu / VideoXum position bias from step index.
(2) Label-efficiency curve: sup V regress trained on the first k videos of a fixed random permutation of the training
    split (nested subsets, permutation seeded by seed and split). Updates = clip(40 epochs x k, 800, 10000): tiny k
    is not under-trained by step count; the cap (>= 10 epochs on MoSu / VideoXum) does not handicap the supervised
    model: MoSu seed 0 split 0, sup V regress, tau 0.084 at 10k vs 0.074 at 32k updates (longer training overfits). k = all is the full row of (1).
(5) Human ceiling, leave-one-annotator-out, no training, distinct videos:
      TVSum   tau / rho of annotator u's user_scores vs mean of the others (same per-annotator form as our τ);
              F1 of u's user_summary vs the others ('avg', as the evaluator)
      SumMe   same on user_summary[::15] (as the evaluator); F1 'max'
      VideoXum  10 user_summary rows; tau vs the other annotators' mean (our τ is vs gtscore, so only indicative);
              F1 'avg'
      MoSu    one label per video -> no ceiling.

Baseline = our pre-specified method: 'hybrid + text (pre-specified)' (TVSum, SumMe, MoSu),
'nested pick + 0.2 visual shot GC' (VideoXum, pre-specified confirmation run). Every row: Δ vs baseline, two-sided
Wilcoxon on per-video τ of distinct held-out videos vs baseline. CTVSUM shown for reference.

Usage: PYTHONPATH=. python experiments/supervised_reference.py [--names tvsum summe mosu videoxum] [--workers 4]
Cache: text_exp_logs/supervised_reference_{name}.pkl  {(seed, split, cond): {video: (F1, tau, rho, mAP@5, shotAP)}}
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from results_table import CLIP_STEPS, TXT, VIS, map_top5, shot_ap
from supervised_objectives_exp import EPOCHS, LR, Scorer, loss_fn

MIN_UPDATES, MAX_UPDATES = 800, 10000
KS = {'tvsum': [5, 10, 20], 'summe': [5, 10], 'mosu': [5, 10, 20, 50, 100, 200],
      'videoxum': [5, 10, 20, 50, 100, 200]}
BASE = {'tvsum': 'hybrid + text (pre-specified)', 'summe': 'hybrid + text (pre-specified)',
        'mosu': 'hybrid + text (pre-specified)', 'videoxum': 'nested pick + 0.2 visual shot GC'}
CTV = 'CTVSUM visual (trained, paper)'


def n01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def conds(name):
    c = [('sup V regress', 'V', 'regress', None), ('sup V rank', 'V', 'rank', None)]
    if name in TXT:
        c.append(('sup V+T regress', 'V+T', 'regress', None))
    c += [(f'sup V regress k={k}', 'V', 'regress', k) for k in KS[name]]
    return c


def feats(hv, ht, key, inp):
    x = hv[key]['features'][...].astype(np.float32)
    if inp == 'V+T':
        t = ht[key]['features'][...].astype(np.float32) if key in ht else np.zeros((len(x), 768), np.float32)
        x = np.concatenate([x, t], 1)
    return x


def evaluator(name, split):
    if name in ('tvsum', 'summe'):
        from adaptive_gc_exp import make_cfg
        from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
        cfg = make_cfg(name, split, 'google_pool5', 'soft')
        ev = AdaptiveGCLitModel(cfg, cfg.hparams)
        ev.on_test_start()

        def f(v, s):
            ev.evaluate_scores(v, torch.tensor(s))
            return ev.fms[-1], ev.tau_list[-1], ev.r_list[-1]
        return f
    from adaptive_gc_mosu_exp import evaluate
    return evaluate


def run_job(job):
    name, seed, split, (cond, inp, obj, k) = job
    torch.set_num_threads(2)
    hv = h5py.File(f'data/interim/eccv16_dataset_{name}_{VIS[name]}.h5', 'r')
    ht = h5py.File(f'data/interim/eccv16_dataset_{name}_{TXT[name]}.h5', 'r') if name in TXT else None
    sp = json.load(open(f'data/interim/splits/{name}_splits.json'))[split]
    keys = list(np.random.RandomState(100 * seed + split).permutation(sp['train_keys']))
    keys = keys[:k] if k else keys
    train = [(torch.tensor(feats(hv, ht, q, inp))[None], torch.tensor(hv[q]['gtsummary'][...]).float(),
              torch.tensor(hv[q]['gtscore'][...]).float()) for q in keys]
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = Scorer(train[0][0].shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    n_upd, done = min(max(EPOCHS * len(train), MIN_UPDATES), MAX_UPDATES), 0
    model.train()
    while done < n_upd:
        for i in rng.permutation(len(train)):
            x, gs, gt = train[i]
            loss = loss_fn(obj, model(x), gs, gt, rng)
            opt.zero_grad()
            loss.backward()
            opt.step()
            done += 1
            if done >= n_upd:
                break
    model.eval()
    ev = evaluator(name, split)
    out = {}
    with torch.no_grad():
        for q in sp['test_keys']:
            g = hv[q]
            s = n01(model(torch.tensor(feats(hv, ht, q, inp))[None]).numpy().astype(np.float64))
            gt = g['gtscore'][...].astype(np.float64)
            shot = np.searchsorted(g['change_points'][:, 1], g['picks'][...])
            out['/' + q] = (*ev(g, s), map_top5(gt, s, CLIP_STEPS[name]), shot_ap(gt, s, shot))
    return (seed, split, cond), out


def human_ceiling(name):
    """Per distinct video, averaged over annotators u: (F1, tau, rho) of u vs the mean of the others (consensus
    ceiling) and (tau, rho) of u vs each other annotator (single-annotator agreement, as Otani et al. 2019)."""
    import vsum_tools
    from lit_models.lit_aln_uni import kendall, spearman
    if name == 'mosu':
        return None
    hv = h5py.File(f'data/interim/eccv16_dataset_{name}_{VIS[name]}.h5', 'r')
    keys = sorted({q for s in json.load(open(f'data/interim/splits/{name}_splits.json')) for q in s['test_keys']})
    metric = 'max' if name == 'summe' else 'avg'
    out = {}
    for q in keys:
        g = hv[q]
        us = g['user_summary'][...].astype(np.float64)
        corr = g['user_scores'][...].astype(np.float64) if name == 'tvsum' else (us[:, ::15] if name == 'summe' else us)
        f1, t, r, tp, rp = [], [], [], [], []
        for u in range(len(us)):
            rest = np.delete(np.arange(len(us)), u)
            ref = corr[rest].mean(0)
            t.append(kendall(corr[u], ref)[0])
            r.append(spearman(corr[u], ref)[0])
            f1.append(vsum_tools.evaluate_summary(us[u], us[rest], metric)[0])
            tp += [kendall(corr[u], corr[v])[0] for v in rest]
            rp += [spearman(corr[u], corr[v])[0] for v in rest]
        out['/' + q] = (np.nanmean(f1), np.nanmean(t), np.nanmean(r), np.nanmean(tp), np.nanmean(rp))
    return out


def standard(D, seeds):
    """mean over test videos per split -> mean over splits -> mean ± std over seeds; D[(seed, split)] = {video: row}."""
    ps = np.array([np.mean([np.nanmean(list(D[(sd, s)].values()), 0) for s in range(5) if (sd, s) in D], 0)
                   for sd in seeds if any((sd, s) in D for s in range(5))])
    return ps.mean(0), ps.std(0)


def distinct(D):
    pv = {}
    for vids in D.values():
        for q, r in vids.items():
            pv.setdefault(q, []).append(r)
    return {q: np.nanmean(v, 0) for q, v in pv.items()}


def report(name, cache):
    RT = pickle.load(open(f'text_exp_logs/results_table_{name}.pkl', 'rb'))
    seeds = sorted({sd for sd, _ in RT})
    rows = {}
    for lb in (BASE[name], CTV):
        rows[lb] = {e: {q: np.array(r[lb][1:], float) for q, r in vids.items()} for e, vids in RT.items()}
    for cond, *_ in conds(name):
        rows[cond] = {(sd, s): {q: np.array(r, float) for q, r in cache[(sd, s, c)].items()}
                      for (sd, s, c) in cache if c == cond}
    pb = distinct(rows[BASE[name]])
    ks = sorted(pb)
    base_t = np.array([pb[q][1] for q in ks])
    print(f'\n== {name}: baseline = OUR method "{BASE[name]}"; seeds {seeds}; {len(ks)} distinct test videos', flush=True)
    print(f'   {"row":34s} {"F1":>6s} {"tau":>15s} {"rho":>7s} {"mAP@5":>6s} {"shotAP":>6s}  {"dtau vs ours":>12s} '
          f'{"better on":>9s} {"p":>8s}')
    res = {}
    for lb, D in rows.items():
        if not D:
            continue
        m, sd = standard(D, seeds)
        pv = distinct(D)
        x = np.array([pv[q][1] for q in ks])
        d = x - base_t
        ok = np.isfinite(d)
        p = wilcoxon(d[ok]).pvalue if lb != BASE[name] else np.nan
        bt = np.mean(d[ok] > 0) if lb != BASE[name] else np.nan
        res[lb] = dict(mean=m, std=sd, dtau=m[1] - standard(rows[BASE[name]], seeds)[0][1], p=p, better=bt,
                       n_models=len(D))
        tag = 'ours (baseline)' if lb == BASE[name] else lb
        print(f'   {tag:34s} {m[0]:6.2%} {m[1]:.4f} ± {sd[1]:.4f} {m[2]:.4f} {m[3]:6.3f} {m[4]:6.3f}  '
              f'{res[lb]["dtau"]:+12.4f} {bt:9.2f} {p:8.2g}', flush=True)
    hc = human_ceiling(name)
    if hc is None:
        print('   human ceiling: n/a (one label per video)')
    else:
        h = np.array([hc[q] for q in ks])
        hm = np.nanmean(h, 0)
        ours_std = standard(rows[BASE[name]], seeds)[0][1]
        ours_dist = np.nanmean(base_t)
        note = '  [VideoXum: humans vs annotators, ours vs gtscore -> indicative]' if name == 'videoxum' else ''
        for lb, ti, ri, f1 in (('human: consensus of other annotators', 1, 2, hm[0]),
                               ('human: single other annotator', 3, 4, np.nan)):
            d = h[:, ti] - base_t
            ok = np.isfinite(d)
            res[lb] = dict(mean=np.array([f1, hm[ti], hm[ri], np.nan, np.nan]), std=np.full(5, np.nan),
                           dtau=hm[ti] - ours_std, p=wilcoxon(d[ok]).pvalue, better=np.mean(d[ok] > 0), n_models=0,
                           share=ours_dist / hm[ti])
            print(f'   {lb:34s} {f1:6.2%} {hm[ti]:.4f}          {hm[ri]:.4f}' + ' ' * 16 +
                  f'{hm[ti] - ours_std:+12.4f} {np.mean(d[ok] > 0):9.2f} {wilcoxon(d[ok]).pvalue:8.2g}  '
                  f'ours = {ours_dist / hm[ti]:.0%} of it (distinct){note}', flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu', 'videoxum'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for name in args.names:
        path = f'text_exp_logs/supervised_reference_{name}.pkl'
        cache = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
        seeds = sorted({sd for sd, _ in pickle.load(open(f'text_exp_logs/results_table_{name}.pkl', 'rb'))})
        todo = [(name, sd, s, c) for c in conds(name) for sd in seeds for s in range(5) if (sd, s, c[0]) not in cache]
        todo.sort(key=lambda j: -(j[3][3] or 10 ** 6))          # big training sets first
        if todo:
            print(f'{name}: {len(todo)} models to train', flush=True)
            with Pool(min(args.workers, len(todo))) as pool:
                for i, (key, out) in enumerate(pool.imap_unordered(run_job, todo), 1):
                    cache[key] = out
                    pickle.dump(cache, open(path, 'wb'))
                    if i % 10 == 0 or i == len(todo):
                        print(f'   {name}: {i}/{len(todo)}', flush=True)
        res = report(name, cache)
        pickle.dump(res, open(f'text_exp_logs/supervised_reference_summary_{name}.pkl', 'wb'))


if __name__ == '__main__':
    main()
