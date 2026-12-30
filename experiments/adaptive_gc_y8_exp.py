"""Video-type adaptive global consistency on CTVSUM's Youtube8M setting (train on Youtube8M, test on all TVSum / SumMe).

A CTVSUM model trained on Youtube8M (main_y8.py, quantized Inception features) is loaded from its checkpoint; the
training loss does not depend on use_unif, so one model serves every scoring rule:
  ctvsum   laln * unq                 CTVSUM's Youtube8M config (use_unif: False), the paper's baseline
  off      laln * lunif * unq         CTVSUM with global consistency
  soft     laln * gc * unq            adaptive gc, continuous spike strength 1 - w from the Inception features' wvar_cv
  spike    laln * (1 - lunif) * unq   every video spike (ablation)
The thresh / temp come from the TVSum / SumMe GoogLeNet experiments (configs/aln_uni_adaptive_config.yml), not re-tuned.
Evaluation is copied from lit_aln_uni_y8.LitModel.on_train_epoch_end, so the 'ctvsum' row reproduces y8_train.log.

Usage: PYTHONPATH=. python experiments/adaptive_gc_y8_exp.py [--ckpt logs/aln/2026-10-20T00-30-55/checkpoints/last.ckpt] [--temps 0.1 0.2]
"""
import argparse
import os

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

import vsum_tools
from lit_models.lit_aln_uni_adaptive import GC_DEFAULTS, gc_term, gc_weight
from lit_models.lit_aln_uni_y8 import LitModel, kendall, spearman
from video_stats import video_stats

CKPT = 'logs/aln/2026-10-20T00-30-55/checkpoints/last.ckpt'


def load_model(ckpt):
    cfg = OmegaConf.load(os.path.join(os.path.dirname(os.path.dirname(ckpt)), 'configs',
                                      os.listdir(os.path.join(os.path.dirname(os.path.dirname(ckpt)), 'configs'))[0]))
    model = LitModel(cfg, cfg.hparams)
    model.load_state_dict(torch.load(ckpt, map_location='cpu')['state_dict'])
    return model.eval(), cfg


@torch.no_grad()
def components(model, feats):
    norm = lambda x: (x - x.min()) / (x.max() - x.min())
    feats = torch.Tensor(feats).float().unsqueeze(0)
    proj, unq = model(feats)
    laln, lunif = model.get_values(feats, proj, unq, train=False)
    return {'laln': norm(laln.flatten()), 'lunif': norm(lunif.flatten()), 'unq': norm(unq.flatten())}


def evaluate(name, video, scores):
    """(F1, tau, rho) of one video, as in lit_aln_uni_y8.LitModel.on_train_epoch_end."""
    scores = np.exp(scores.numpy() - 1) if name == 'tvsum' else scores.numpy() + 0.05
    scores = gaussian_filter1d(scores, 1)
    tau = r = 0.
    if name == 'tvsum':
        user_scores = video['user_scores'][...]
        for us in user_scores:
            tau += kendall(us, scores)[0]
            r += spearman(us, scores)[0]
    else:
        user_scores = video['user_summary'][...]
        for us in user_scores:
            us = us[:len(us) - (len(us) % 15)].reshape(-1, 15).mean(-1)
            if len(us) > len(scores):
                us = us[:len(scores)]
            elif len(us) < len(scores):
                scores = scores[:len(us)]
            tau += kendall(us, scores)[0]
            r += spearman(us, scores)[0]
    machine_summary = vsum_tools.generate_summary(scores, video['change_points'][...], video['n_frames'][()],
                                                  video['n_frame_per_seg'][...].tolist(), video['picks'][...])
    fm = vsum_tools.evaluate_summary(machine_summary, video['user_summary'][...],
                                     'avg' if name == 'tvsum' else 'max')[0]
    return fm, tau / len(user_scores), r / len(user_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default=CKPT)
    parser.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
    parser.add_argument('--temps', nargs='+', type=float, default=[0.1, 0.2], help='soft mode temperatures')
    args = parser.parse_args()

    model, cfg = load_model(args.ckpt)
    gc_cfg = {**GC_DEFAULTS, **OmegaConf.load('configs/aln_uni_adaptive_config.yml').adaptive_gc}
    print(f'checkpoint {args.ckpt}; gc rule: stat {gc_cfg["stat"]}, thresh {gc_cfg["thresh"]}')

    for name in args.names:
        data = h5py.File(cfg.data.paths.interim + f'/{name}_inception_v3.h5', 'r')
        rules = {'ctvsum': None, 'off': {**gc_cfg, 'mode': 'off'}, 'spike': {**gc_cfg, 'mode': 'spike'},
                 **{f'soft t{t:g}': {**gc_cfg, 'mode': 'soft', 'temp': t} for t in args.temps}}
        results = {rule: [] for rule in rules}
        strength = {rule: [] for rule in rules}
        for key in data:
            video = data[key]
            feats = model.dequantize(video['features'][...])
            c, stats = components(model, feats), video_stats(feats)
            for rule, rc in rules.items():
                if rc is None:
                    scores = c['laln'] * c['unq']
                else:
                    w = gc_weight(stats, rc)
                    strength[rule].append(1 - w)
                    scores = c['laln'] * gc_term(c['lunif'], w, rc['beta']) * c['unq']
                results[rule].append(evaluate(name, video, scores))

        print(f'\n== {name} (Youtube8M-trained, {len(data)} test videos)')
        for rule in rules:
            m = np.mean(results[rule], axis=0)
            s = f'  mean spike strength {np.mean(strength[rule]):.3f}' if strength[rule] else ''
            print(f'{rule:9s} F1 {m[0]:.2%}  tau {m[1]:.4f}  rho {m[2]:.4f}{s}', flush=True)


if __name__ == '__main__':
    main()
