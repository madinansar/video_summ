"""Audio as a third modality: untrained CTVSUM terms on audio features, late-fused with the visual (+ text) score.

Audio features, aligned with the CTVSUM frame picks:
  TVSum / SumMe  PANNs Cnn14 (AudioSet) 2048-d, 1 s windows centred on the picks (vidsum/data/features/*/audio_pann.h5,
                 with a mask: 0 = no audio track / silent placeholder)
  MoSu           TripleSumm AST 768-d, 1 per second (make_mosu_audio_subset.py -> eccv16_dataset_mosu_ast.h5)
Audio terms, untrained (CTVSUM's L*_align / L*_uniform on the features themselves, no training):
  audio LD, audio GC, audio LD * GC; masked frames get the mean of the video's unmasked frames (neutral), a video
  without audio contributes nothing (the fused score falls back to the base).
Scores (cached 5-seed CTVSUM terms), all weights fixed beforehand:
  base                      trained CTVSUM, CTVSUM + text, hybrid + text (+ the MoSu nested pick)
  base + audio              visual-only bases: 0.7 V + 0.3 A; bases with text: 0.6 V + 0.2 T + 0.2 A
  audio alone
Mean tau over seeds (± std); per-video Wilcoxon against the base.

Usage: PYTHONPATH=. python experiments/adaptive_gc_audio_fusion.py [--names tvsum summe mosu] [--seeds 0 1 2 3 4]
"""
import argparse
import json
import pickle

import h5py
import numpy as np
import torch
from scipy.stats import wilcoxon

from adaptive_gc_exp import make_cfg
from adaptive_gc_grid import CTVSUM, CTVSUM_TEXT, FEATS, HYBRID, RAW_LD, n_, norm01, terms
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel

AUDIO = {'tvsum': ('../vidsum/data/features/tvsum/audio_pann.h5', 2048),
         'summe': ('../vidsum/data/features/summe/audio_pann.h5', 2048),
         'mosu': ('data/interim/eccv16_dataset_mosu_ast.h5', 768)}
NESTED = (('trained', 'raw', 0), ('trained', 'trained', 0))


def audio_terms(name):
    path, dim = AUDIO[name]
    cfg = make_cfg(name if name != 'mosu' else 'tvsum', 0, 'google_pool5', d_inp=dim)
    model = AdaptiveGCLitModel(cfg, cfg.hparams).eval()
    out, n_silent = {}, 0
    with h5py.File(path, 'r') as f, torch.no_grad():
        for k in f:
            x = f[k]['features'][...]
            m = f[k]['mask'][...].astype(bool) if 'mask' in f[k] else np.ones(len(x), bool)
            if m.sum() < 5:
                out['/' + k] = None
                n_silent += 1
                continue
            c = model.score_components({'features': x})
            t = {}
            for nm, s in [('LD', n_(c, 'laln_raw')), ('GC', n_(c, 'lunif_raw'))]:
                s = s.copy()
                s[~m] = s[m].mean()
                t[nm] = s
            t['LD*GC'] = t['LD'] * t['GC']
            out['/' + k] = t
    print(f'{name}: audio for {len(out) - n_silent} of {len(out)} videos', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe', 'mosu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    for name in args.names:
        (fv, _), (ft, _) = FEATS[name]
        aud = audio_terms(name)
        cache = pickle.load(open(f'text_exp_logs/adaptive_gc_{name}.pkl', 'rb'))
        bases = {'trained CTVSUM': CTVSUM, 'CTVSUM + text': CTVSUM_TEXT, 'hybrid + text': HYBRID, 'untrained visual LD': RAW_LD}
        if name == 'mosu':
            bases['nested pick'] = NESTED
        per_seed, per_video = {}, {}
        for seed in args.seeds:
            for s in range(5):
                cv, ct = cache[(fv, seed, s)], cache[(ft, seed, s)]
                if name == 'mosu':
                    from adaptive_gc_mosu_exp import evaluate
                    hf = h5py.File(f'data/interim/eccv16_dataset_mosu_{fv}.h5', 'r')
                    keys = ['/' + k for k in json.load(open('data/interim/splits/mosu_splits.json'))[s]['test_keys']]
                    ev_one = lambda k, sc: evaluate(hf[k[1:]], sc)[1]
                else:
                    from datasets import DPLDatasetRand
                    cfg = make_cfg(name, s, fv, 'soft')
                    ev = AdaptiveGCLitModel(cfg, cfg.hparams)
                    ev.on_test_start()
                    vids = {v.name: v for v in DPLDatasetRand(cfg.data, 'test').test_data}
                    keys = list(vids)

                    def ev_one(k, sc):
                        ev.evaluate_scores(vids[k], torch.tensor(sc))
                        return ev.tau_list[-1]
                for k in keys:
                    a = aud[k]
                    cand = {}
                    if a is not None:
                        for an in ('LD', 'GC', 'LD*GC'):
                            cand[f'audio {an} alone'] = norm01(a[an])
                    for bn, (vr, tr) in bases.items():
                        V = norm01(terms(cv[k], *vr, 1.0))
                        T = None if tr is None else norm01(terms(ct[k], *tr, 1.0))
                        base = V if T is None else 0.7 * V + 0.3 * T
                        cand[bn] = base
                        for an in ('LD', 'GC', 'LD*GC'):
                            if a is None:
                                cand[f'{bn} + audio {an}'] = base
                            elif T is None:
                                cand[f'{bn} + audio {an}'] = 0.7 * V + 0.3 * norm01(a[an])
                            else:
                                cand[f'{bn} + audio {an}'] = 0.6 * V + 0.2 * T + 0.2 * norm01(a[an])
                    for lb, sc in cand.items():
                        t = ev_one(k, sc)
                        per_seed.setdefault(lb, {}).setdefault(seed, []).append(t)
                        per_video.setdefault(lb, {}).setdefault(k, []).append(t)
            print(f'{name} seed {seed} done', flush=True)
        print(f'\n== {name}: mean tau over seeds {args.seeds} (± std); per-video Wilcoxon vs the base')
        for lb in per_seed:
            m = [np.nanmean(x) for x in per_seed[lb].values()]
            base = lb.split(' + audio')[0] if ' + audio' in lb else ('trained CTVSUM' if 'alone' in lb else None)
            line = f'   {lb:34s} tau {np.mean(m):.4f} ± {np.std(m):.4f}'
            if base:
                ks = [k for k in per_video[lb] if k in per_video[base]]
                d = np.array([np.nanmean(per_video[lb][k]) - np.nanmean(per_video[base][k]) for k in ks])
                d = d[~np.isnan(d)]
                line += f'   d {d.mean():+.4f}, better on {np.mean(d > 0):.2f}, p {wilcoxon(d).pvalue if np.any(d) else 1.0:.2g} (n {len(d)}) [vs {base}]'
            print(line, flush=True)


if __name__ == '__main__':
    main()
