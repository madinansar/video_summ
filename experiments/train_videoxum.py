"""Train CTVSUM (label-free, visual CLIP 512-d) on VideoXum and cache the score components of the test videos.

Same model / config as adaptive_gc_exp.py (configs/aln_uni_adaptive_config.yml); one model per (seed, split), trained on
the split's 1000 train videos (make_videoxum_h5.py). Jobs run in parallel processes, each writing its own
text_exp_logs/videoxum_parts/{seed}_{split}.pkl; finally merged into text_exp_logs/adaptive_gc_videoxum.pkl keyed
('clip', seed, split) -> {video: components}, the format of adaptive_gc_exp.cached_components. Resumable.

Usage: PYTHONPATH=. python experiments/train_videoxum.py [--seeds 0 1 2] [--workers 4]
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool

PARTS = 'text_exp_logs/videoxum_parts'


def job(args):
    seed, split = args
    path = f'{PARTS}/{seed}_{split}.pkl'
    if os.path.exists(path):
        return path
    import torch
    torch.set_num_threads(2)
    from adaptive_gc_exp import make_cfg, train
    from datasets import DPLDatasetRand
    t = time.time()
    cfg = make_cfg('videoxum', split, 'clip', d_inp=512)
    model = train(cfg, seed)
    comps = {v.name: model.score_components(v) for v in DPLDatasetRand(cfg.data, 'test').test_data}
    pickle.dump(comps, open(path, 'wb'))
    print(f'seed {seed} split {split}: {len(comps)} test videos, {time.time() - t:.0f}s', flush=True)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    os.makedirs(PARTS, exist_ok=True)
    jobs = [(sd, s) for sd in args.seeds for s in range(5)]
    with Pool(args.workers) as pool:
        pool.map(job, jobs, chunksize=1)
    cache = {('clip', sd, s): pickle.load(open(f'{PARTS}/{sd}_{s}.pkl', 'rb')) for sd, s in jobs}
    pickle.dump(cache, open('text_exp_logs/adaptive_gc_videoxum.pkl', 'wb'))
    print('merged into text_exp_logs/adaptive_gc_videoxum.pkl')


if __name__ == '__main__':
    main()
