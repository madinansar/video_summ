"""Build feature-variant h5 files for the text-feature experiments.

Each variant is a copy of eccv16_dataset_{name}_google_pool5.h5 with `features` replaced, written as
data/interim/eccv16_dataset_{name}_{variant}.h5 (use with data.features={variant} model.d_inp=<dim>).

  llmvs-gen     answer (a) embeddings only                       5120   needs llama_emb/
  llmvs-query   query (q) embeddings only                        5120   needs llama_emb/
  llmvs-std     max(q, a), standardized per dimension            5120
  visual+llmvs  [L2(GoogLeNet), L2(max(q, a))] concatenated      6144
  visual+cap-mpnet  [L2(GoogLeNet), L2(mpnet caption)]           1792   needs cap-mpnet h5 (make_caption_features.py)
  visual70+cap-mpnet  same, weighted 70% visual / 30% caption    1792

Usage: python make_text_variants.py [--llama_emb PATH_TO/llama_emb]
"""
import argparse
import os

import h5py
import numpy as np

DATA = 'data/interim'


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def write_variant(name, variant, feats):
    src_path = f'{DATA}/eccv16_dataset_{name}_llmvs_pool5.h5'   # has user_scores rebuilt for TVSum
    dst_path = f'{DATA}/eccv16_dataset_{name}_{variant}.h5'
    with h5py.File(src_path, 'r') as src, h5py.File(dst_path, 'w') as dst:
        for k in src:
            g = dst.create_group(k)
            for d in src[k]:
                if d != 'features':
                    src.copy(src[k][d], g, d)
            assert feats[k].shape[0] == src[k]['features'].shape[0], (name, k)
            g.create_dataset('features', data=feats[k].astype(np.float32))
    dim = next(iter(feats.values())).shape[1]
    print(f'wrote {dst_path}  (d_inp={dim})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--llama_emb', default='data/interim/llama_emb')
    args = parser.parse_args()

    for name in ['tvsum', 'summe']:
        with h5py.File(f'{DATA}/eccv16_dataset_{name}_llmvs_pool5.h5', 'r') as f:
            text = {k: f[k]['features'][()] for k in f}
        with h5py.File(f'{DATA}/eccv16_dataset_{name}_google_pool5.h5', 'r') as f:
            visual = {k: f[k]['features'][()] for k in f}

        # standardize with statistics over all frames of the dataset (unsupervised, no labels used)
        allf = np.concatenate(list(text.values()))
        mu, sd = allf.mean(0), allf.std(0) + 1e-6
        write_variant(name, 'llmvs-std', {k: (v - mu) / sd for k, v in text.items()})

        write_variant(name, 'visual+llmvs', {k: np.concatenate([l2(visual[k]), l2(text[k])], 1) for k in text})

        cap_path = f'{DATA}/eccv16_dataset_{name}_cap-mpnet.h5'
        if os.path.exists(cap_path):
            with h5py.File(cap_path, 'r') as f:
                cap = {k: f[k]['features'][()] for k in f}
            write_variant(name, 'visual+cap-mpnet', {k: np.concatenate([l2(visual[k]), l2(cap[k])], 1) for k in text})
            # weighted: cosine(fused) = 0.7 * cosine(visual) + 0.3 * cosine(caption)
            w = 0.7
            write_variant(name, 'visual70+cap-mpnet',
                          {k: np.concatenate([np.sqrt(w) * l2(visual[k]), np.sqrt(1 - w) * l2(cap[k])], 1) for k in text})
        else:
            print(f'skip {name} visual+cap-mpnet: {cap_path} not found')

        emb = f'{args.llama_emb}/{name}_sum'
        for variant, sub in [('llmvs-gen', 'gen/gen_pool.h5'), ('llmvs-query', 'user_prompt/user_prompt_pool.h5')]:
            path = f'{emb}/{sub}'
            if not os.path.exists(path):
                print(f'skip {name} {variant}: {path} not found')
                continue
            with h5py.File(path, 'r') as f:
                write_variant(name, variant, {k: f[k][()][:, 0] for k in text})   # [T,1,5120] -> [T,5120]


if __name__ == '__main__':
    main()
