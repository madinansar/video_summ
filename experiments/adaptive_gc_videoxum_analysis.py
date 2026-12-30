"""VideoXum (4000 test videos, 10 annotators): power check of the main findings, visual CLIP terms only.

Scores: the 20 visual recipes of adaptive_gc_grid.py (LD raw/trained x GC none/raw/raw-soft/trained/trained-soft x
UNQ), cached CTVSUM terms (train_videoxum.py, 3 seeds x 5 splits; every test video tested once per seed), plus position
baselines (earlier better; centre). Evaluation as for MoSu (adaptive_gc_mosu_exp.evaluate: F1 'avg' over the 10 user
summaries, tau / rho against the mean of the 10 annotators; gaussian sigma 1, knapsack 15% over KTS segments).
1. untrained vs trained: recipe table, nested selection (recipe chosen on the other splits' videos), per-video
   Wilcoxon (untrained LD vs trained LD vs trained CTVSUM, nested vs CTVSUM).
2. routing power: per-video decisions (label = which side has the higher tau); AUC of 13 label-free video statistics,
   permutation p for the best of them, 5-fold cross-validated logistic router (supervised upper estimate) vs the best
   fixed side and the oracle.
3. split-half annotators: the 10 annotators split into two random halves (5 / 5, 20 random splits). Per video and
   decision, the tau difference between the two sides measured against half A and against half B: winner agreement
   between halves and the correlation of the per-video differences (how stable the per-video best recipe is), and the
   per-video oracle chosen on half A scored on half B, against the best fixed side.

Usage: PYTHONPATH=. python experiments/adaptive_gc_videoxum_analysis.py [--workers 5]
"""
import argparse
import json
import pickle
from multiprocessing import Pool

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, rankdata, spearmanr, wilcoxon

from adaptive_gc_grid import V_GRID, label, n_, norm01, terms
from adaptive_gc_route_auc import auc, logistic
from video_stats import STATS, video_stats

H5 = 'data/interim/eccv16_dataset_videoxum_clip.h5'
REC = [(v, None) for v in V_GRID]
CTV = (('trained', 'trained', 1), None)
RAWLD = (('raw', 'none', 0), None)
TRLD = (('trained', 'none', 0), None)
DECISIONS = {'untrained LD vs CTVSUM': (RAWLD, CTV),
             'untrained LD vs trained LD': (RAWLD, TRLD),
             'soft flip vs CTVSUM': ((('trained', 'trained-soft', 1), None), CTV),
             'UNQ vs no UNQ (untrained LD*GC)': ((('raw', 'raw', 1), None), (('raw', 'raw', 0), None)),
             'untrained LD*GC vs CTVSUM': ((('raw', 'raw', 0), None), CTV)}
G = {}


def init(w_soft):
    G['cache'] = pickle.load(open('text_exp_logs/adaptive_gc_videoxum.pkl', 'rb'))
    G['w'] = w_soft


def task(args):
    seed, s = args
    from adaptive_gc_mosu_exp import evaluate
    cv = G['cache'][('clip', seed, s)]
    out = {}
    with h5py.File(H5, 'r') as f:
        for k, c in cv.items():
            v = f[k.lstrip('/')]
            T = len(n_(c, 'laln'))
            t = np.arange(T, dtype=np.float64)
            sc = [norm01(terms(c, *vr, G['w'][k])) for vr, _ in REC]
            sc += [1 - t / max(T - 1, 1), -np.abs(t - (T - 1) / 2)]
            out[k] = (np.array([evaluate(v, x)[:2] for x in sc]),
                      [gaussian_filter1d(np.asarray(x, dtype=np.float64), 1) for x in sc])
    return seed, s, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    from adaptive_gc_exp import make_cfg
    from lit_models.lit_aln_uni_adaptive import gc_weight
    f = h5py.File(H5, 'r')
    splits = json.load(open('data/interim/splits/videoxum_splits.json'))
    gc_cfg = dict(make_cfg('videoxum', 0, 'clip', 'soft', d_inp=512).adaptive_gc)
    test = [k for s in splits for k in s['test_keys']]
    vst = {'/' + k: video_stats(f[k]['features'][...]) for k in test}
    w_soft = {k: gc_weight(st, gc_cfg) for k, st in vst.items()}
    cache_keys = pickle.load(open('text_exp_logs/adaptive_gc_videoxum.pkl', 'rb')).keys()
    seeds = sorted({sd for _, sd, _ in cache_keys})
    with Pool(args.workers, initializer=init, initargs=(w_soft,)) as pool:
        res = pool.map(task, [(sd, s) for sd in seeds for s in range(5)])
    labels = [label(r) for r in REC] + ['position: earlier is better', 'position: centre']
    idx = {r: i for i, r in enumerate(REC)}
    # per video: tau of each recipe averaged over seeds; smoothed scores averaged over seeds (split-half)
    acc, smooth, split_of = {}, {}, {}
    for sd, s, out in res:
        for k, (m, sm) in out.items():
            acc.setdefault(k, []).append(m)
            smooth.setdefault(k, []).append(sm)
            split_of[k] = s
    vids = sorted(acc)
    TAU = np.array([np.nanmean([m[:, 1] for m in acc[k]], 0) for k in vids])       # videos x recipes
    F1 = np.array([np.nanmean([m[:, 0] for m in acc[k]], 0) for k in vids])
    seed_tau = np.array([np.nanmean([m[:, 1] for x, s, out in res if x == sd for m, _ in out.values()], 0)
                         for sd in seeds])
    print(f'== VideoXum: {len(vids)} test videos, seeds {seeds}; mean tau (± std over seeds), F1')
    for i in np.argsort(-TAU.mean(0)):
        print(f'   {labels[i]:36s} tau {seed_tau[:, i].mean():.4f} ± {seed_tau[:, i].std():.4f}  F1 {np.nanmean(F1[:, i]):.2%}')
    # nested selection: per split, recipe with the best mean tau on the other splits' test videos (content recipes only)
    sp = np.array([split_of[k] for k in vids])
    nested = np.array([TAU[n, int(np.nanargmax(np.nanmean(TAU[sp != sp[n], :len(REC)], 0)))] for n in range(len(vids))])
    picks = {s: labels[int(np.nanargmax(np.nanmean(TAU[sp != s, :len(REC)], 0)))] for s in range(5)}
    print(f'   nested selection: tau {np.nanmean(nested):.4f}; picks {picks}')

    def test(a, b, name):
        d = a - b
        d = d[~np.isnan(d)]
        print(f'   {name:46s} dtau {d.mean():+.4f}  better on {np.mean(d > 0):.2f}  p {wilcoxon(d).pvalue:.2g}  (n {len(d)})')
    print('-- 1. untrained vs trained (per-video Wilcoxon)')
    test(TAU[:, idx[RAWLD]], TAU[:, idx[TRLD]], 'untrained LD vs trained LD')
    test(TAU[:, idx[RAWLD]], TAU[:, idx[CTV]], 'untrained LD vs trained CTVSUM')
    test(TAU[:, idx[(('raw', 'raw', 0), None)]], TAU[:, idx[CTV]], 'untrained LD*GC vs trained CTVSUM')
    test(nested, TAU[:, idx[CTV]], 'nested selection vs trained CTVSUM')
    test(TAU[:, idx[(('trained', 'trained-soft', 1), None)]], TAU[:, idx[CTV]], 'soft flip vs CTVSUM')
    test(TAU[:, len(REC)], TAU[:, idx[CTV]], 'position (earlier better) vs CTVSUM')
    print(f'   videos flipped by the soft rule (w < 0.5): {sum(w_soft[k] < 0.5 for k in vids)} of {len(vids)}')

    # 2. routing power
    print('-- 2. routing power: label-free video statistics -> which side wins (per video)')
    cache = pickle.load(open('text_exp_logs/adaptive_gc_videoxum.pkl', 'rb'))
    comp = {}
    for (_, sd, s), d in cache.items():
        for k, c in d.items():
            comp.setdefault(k, c)
    names = list(STATS) + ['log length', 'raw LD peak', 'raw vs trained LD corr', 'UNQ std', 'raw GC std']
    X = np.nan_to_num(np.array([[vst[k][s] for s in STATS] + [
        np.log(len(n_(comp[k], 'laln'))),
        np.sort(n_(comp[k], 'laln_raw'))[::-1][:max(1, len(n_(comp[k], 'laln')) // 20)].mean() / (n_(comp[k], 'laln_raw').mean() + 1e-12),
        spearmanr(n_(comp[k], 'laln_raw'), n_(comp[k], 'laln'))[0], n_(comp[k], 'unq').std(), n_(comp[k], 'lunif_raw').std()]
        for k in vids]))
    rng = np.random.default_rng(0)
    folds = rng.permutation(len(vids)) % 5
    for dname, (a, b) in DECISIONS.items():
        ta, tb = TAU[:, idx[a]], TAU[:, idx[b]]
        ok = ~(np.isnan(ta) | np.isnan(tb))
        y, Xd, ta, tb, fo = (ta[ok] > tb[ok]).astype(int), X[ok], ta[ok], tb[ok], folds[ok]
        aucs = np.array([auc(Xd[:, j], y) for j in range(Xd.shape[1])])
        st = np.maximum(aucs, 1 - aucs)
        null = [max(max(auc(Xd[:, j], yp), 1 - auc(Xd[:, j], yp)) for j in range(Xd.shape[1]))
                for yp in (rng.permutation(y) for _ in range(300))]
        pred = np.zeros(len(y))
        for q in range(5):
            pred[fo == q] = logistic(Xd[fo != q], y[fo != q])(Xd[fo == q])
        routed = np.where(pred == 1, ta, tb)
        best = ta if ta.mean() > tb.mean() else tb
        j = int(np.argmax(st))
        d = routed - best
        print(f'   {dname:34s} A wins {y.mean():.2f}; best stat {names[j]} AUC {st[j]:.3f} (perm p {np.mean(np.array(null) >= st[j]):.3f}); '
              f'CV router acc {np.mean(pred == y):.2f} (majority {max(y.mean(), 1 - y.mean()):.2f}), tau {routed.mean():.4f} vs '
              f'best fixed {best.mean():.4f} (p {wilcoxon(d).pvalue if np.any(d) else 1:.2g}), oracle {np.maximum(ta, tb).mean():.4f}')

    # 3. split-half annotators
    print('-- 3. split-half annotators (5 vs 5, 20 random halvings): is the per-video winner stable?')
    SM = {k: [np.mean([sm[i] for sm in smooth[k]], 0) for i in range(len(labels))] for k in vids}
    US = {k: f[k.lstrip('/')]['user_summary'][...].astype(np.float64) for k in vids}
    for dname, (a, b) in DECISIONS.items():
        ia, ib = idx[a], idx[b]
        agree, corr, orc, fix = [], [], [], []
        for h in range(20):
            r = np.random.default_rng(100 + h)
            dA, dB = [], []
            for k in vids:
                perm = r.permutation(US[k].shape[0])
                gA, gB = US[k][perm[:5]].mean(0), US[k][perm[5:]].mean(0)
                if gA.std() == 0 or gB.std() == 0:
                    continue
                tA = [kendalltau(gA, SM[k][i])[0] for i in (ia, ib)]
                tB = [kendalltau(gB, SM[k][i])[0] for i in (ia, ib)]
                dA.append(tA[0] - tA[1])
                dB.append(tB[0] - tB[1])
            dA, dB = np.nan_to_num(np.array(dA)), np.nan_to_num(np.array(dB))
            agree.append(np.mean(np.sign(dA) == np.sign(dB)))
            corr.append(np.corrcoef(dA, dB)[0, 1])
            # oracle chosen on half A, scored on half B (difference relative to always the side better on A overall)
            fixed_side = np.sign(dA.mean())
            orc.append(np.mean(np.where(dA > 0, dB, -dB)) / 2)
            fix.append(np.mean(fixed_side * dB) / 2)
        print(f'   {dname:34s} winner agreement between halves {np.mean(agree):.2f} (0.5 = chance); corr of per-video '
              f'differences {np.mean(corr):.2f}; per-video oracle from half A scored on half B {np.mean(orc):+.4f} vs '
              f'fixed side {np.mean(fix):+.4f} (tau relative to the mean of the two sides)')


if __name__ == '__main__':
    main()
