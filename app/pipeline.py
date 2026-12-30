"""CTVSUM components and recipes for one video, reusing the research code unchanged:
LitModel (LD, GC, UNQ), shot_level_check.shot_terms (shot LD / GC), adaptive_gc_grid.terms (recipe products),
vsum_tools.generate_summary (knapsack).

Recipes = component-wise majority of the 25 nested-selection picks per dataset (text_exp_logs/nested_*_picks.json):
  overview    TVSum side, typicality   0.6 [raw LD * trained GC * UNQ] + 0.4 text [trained LD * raw GC * UNQ]
                                       + 0.2 visual shot LD + 0.2 text shot GC + 0.2 saliency
  highlights  SumMe side, rarity       0.8 [raw LD] + 0.2 text [trained LD * raw GC]
                                       + 0.2 visual shot LD + 0.2 text shot LD + 0.2 saliency
  ctvsum      the original CTVSUM (Pang et al., WACV 2023), frames only: trained LD * trained GC * UNQ, nothing added
Without captions the text and saliency parts are dropped and the visual recipe is used alone.
"""
import warnings

import numpy as np
import torch
from omegaconf import OmegaConf

from adaptive_gc_grid import norm01, terms
from app.features import ROOT
from lit_models.lit_aln_uni_adaptive import AdaptiveGCLitModel
from shot_level_check import shot_terms
from vsum_tools import generate_summary

warnings.filterwarnings('ignore')
W_ADD = 0.2
RECIPES = {
    'overview': {'visual': ('raw', 'trained', 1), 'text': ('trained', 'raw', 1), 'w': 0.6,
                 'addons': ['visual shot LD', 'text shot GC', 'saliency']},
    'highlights': {'visual': ('raw', 'none', 0), 'text': ('trained', 'raw', 0), 'w': 0.8,
                   'addons': ['visual shot LD', 'text shot LD', 'saliency']},
    'ctvsum': {'visual': ('trained', 'trained', 1), 'text': None, 'w': 1.0, 'addons': []},
}


def build_model(d_inp):
    cfg = OmegaConf.load(f'{ROOT}/configs/aln_uni_adaptive_config.yml')
    cfg.model.d_inp = d_inp
    return AdaptiveGCLitModel(cfg, cfg.hparams)


def load_model(path, d_inp):
    m = build_model(d_inp)
    m.model.load_state_dict(torch.load(path, map_location='cpu'))
    return m.eval()


def components(model, x):
    """LD / GC raw and trained, UNQ, each scaled to [0, 1] over the sequence x (T, C)."""
    keep = model.hpms.ratio_k1
    model.hpms.ratio_k1 = max(keep, 1.001 / len(x))          # at least one neighbour on very short sequences
    try:
        c = model.score_components({'features': np.asarray(x, dtype=np.float32)})
    finally:
        model.hpms.ratio_k1 = keep
    return {k: np.nan_to_num(v.numpy().astype(np.float64)) for k, v in c.items()}


def visual_parts(model, x, shot):
    s = shot_terms(x, shot, ks=(2,))
    return {'visual': components(model, x), 'visual shot LD': s['LD k2'], 'visual shot GC': s['GC']}


def text_parts(model, t, shot, per_shot):
    """per_shot: t has one caption vector per shot -> the terms compare shots with shots, then every step gets its
    shot's value. Otherwise t has one caption vector per step (the benchmark protocol)."""
    if per_shot:
        c = {k: v[shot] for k, v in components(model, t).items()}
        s = {k: v[shot] for k, v in shot_terms(t, np.arange(len(t)), ks=(2,)).items()}
    else:
        c, s = components(model, t), shot_terms(t, shot, ks=(2,))
    return {'text': c, 'text shot LD': s['LD k2'], 'text shot GC': s['GC']}


def combine(parts, mode):
    """-> (score per step in [0, 1], {name: weighted contribution per step before the final rescale})."""
    r, out = RECIPES[mode], {}
    has_text = r['text'] is not None and 'text' in parts
    out['visual frames'] = (r['w'] if has_text else 1.0) * norm01(terms(parts['visual'], *r['visual'], 1.0))
    if has_text:
        out['caption frames'] = (1 - r['w']) * norm01(terms(parts['text'], *r['text'], 1.0))
    for a in r['addons']:
        if a in parts:
            out[a] = W_ADD * parts[a]
    return norm01(sum(out.values())), out


def select(score, segs, picks, n_frames, proportion, mode):
    """Knapsack over shots, with CTVSUM's score transform (its SumMe one for highlights, else its TVSum one). segs: inclusive frame ranges. -> list of shot indices."""
    from scipy.ndimage import gaussian_filter1d
    s = gaussian_filter1d(np.exp(score - 1) if mode != 'highlights' else score + 0.05, 1)
    nfps = (segs[:, 1] - segs[:, 0] + 1).tolist()
    y = generate_summary(s, segs, n_frames, nfps, np.asarray(picks), proportion=proportion)
    starts = np.concatenate([[0], np.cumsum(nfps)[:-1]])
    return [i for i, a in enumerate(starts) if y[int(a)] > 0]
