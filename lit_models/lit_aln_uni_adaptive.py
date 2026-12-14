"""CTVSUM with video-type adaptive global consistency (training and every other term unchanged, see lit_aln_uni.py).

Each test video is classified from its feature statistics (video_stats.py):
  fluctuating -> global consistency as in CTVSUM: reward frames close to the video average   gc = lunif
  spike       -> reward frames far from the video average (the one event)                   gc = 1 - lunif
and the importance score is laln * gc (* uniqueness), exactly as CTVSUM with lunif replaced by gc.

cfg.adaptive_gc:
  mode:   hard  gc weight 1 (fluctuating) or 0 (spike) from the threshold
          soft  weight = sigmoid((thresh - stat) / temp), a smooth mix of the two
          off   always fluctuating (= original CTVSUM)      spike: always spike (ablation)
  stat:   which video_stats statistic is the spike score (default wvar_cv)
  thresh: spike if stat > thresh
  temp:   soft mode temperature
  beta:   spike-proportional exponent, gc ** b with b = 1 + beta * (1 - w): the spikier the video, the more gc
          dominates the product (event frames stay near 1, the rest are pushed down); fluctuating videos (w = 1)
          keep b = 1. beta = 0 is the plain adaptive gc.
Statistics use the visual part of the features only (first d_vis dims when the input is [visual | caption]).
"""
import numpy as np
import torch

from lit_models.lit_aln_uni import LitModel
from video_stats import video_stats

GC_DEFAULTS = {'mode': 'soft', 'stat': 'wvar_cv', 'thresh': 0.8, 'temp': 0.1, 'beta': 0.0}


def gc_weight(stats, gc_cfg):
    """1 = fluctuating (reward closeness to the average), 0 = spike (reward distance from it); 1 - weight is the
    continuous spike strength."""
    mode, s, thresh = gc_cfg['mode'], stats[gc_cfg['stat']], gc_cfg['thresh']
    if mode == 'off':
        return 1.0
    if mode == 'spike':
        return 0.0
    if mode == 'hard':
        return float(s <= thresh)
    if mode == 'soft':
        return float(1 / (1 + np.exp((s - thresh) / gc_cfg['temp'])))
    raise ValueError(mode)


def gc_term(lunif, w, beta=0.0):
    """Adaptive global consistency: (w * lunif + (1 - w) * (1 - lunif)) ** (1 + beta * (1 - w)), lunif scaled to [0, 1]."""
    return (w * lunif + (1 - w) * (1 - lunif)) ** (1 + beta * (1 - w))


class AdaptiveGCLitModel(LitModel):
    def __init__(self, cfg, hpms):
        super().__init__(cfg, hpms)
        assert self.use_unif, 'adaptive global consistency needs use_unif: True'
        self.gc_cfg = {**GC_DEFAULTS, **cfg.get('adaptive_gc', {})}

    def video_stats(self, video):
        return video_stats(video['features'][...][:, :self.d_vis])

    def gc_weight(self, stats):
        return gc_weight(stats, self.gc_cfg)

    @torch.no_grad()
    def score_components(self, video):
        """The terms of LitModel.compute_scores, each scaled to [0, 1]."""
        norm = lambda x: (x - x.min()) / (x.max() - x.min())
        feats = torch.Tensor(video['features'][...]).to(self.device).unsqueeze(0)
        proj, unq_scores = self(feats)

        laln_raw, lunif_raw = self.get_values(feats, feats, unq_scores, train=False)
        laln, lunif = self.get_values(self.neighbour_feats(feats), proj, unq_scores, train=False)
        return {'laln_raw': norm(laln_raw.flatten().cpu()), 'lunif_raw': norm(lunif_raw.flatten().cpu()),
                'laln': norm(laln.flatten().cpu()), 'lunif': norm(lunif.flatten().cpu()),
                'unq': norm(unq_scores.flatten().cpu())}

    def combine(self, c, w):
        """CTVSUM's score with lunif replaced by gc = (w * lunif + (1 - w) * (1 - lunif)) ** (1 + beta * (1 - w))."""
        gc = lambda lunif: gc_term(lunif, w, self.gc_cfg['beta'])
        if self.is_raw:
            return c['laln_raw'] * gc(c['lunif_raw'])
        scores = c['laln'] * gc(c['lunif'])
        if self.use_unq:
            scores = scores * c['unq']
        return scores

    def compute_scores(self, video):
        return self.combine(self.score_components(video), self.gc_weight(self.video_stats(video)))
