"""Experiment 5: embed each frame's caption on its own with a sentence encoder (no Llama, no window).

Reads data/interim/captions/{name}_captions{_source}.json and writes
data/interim/eccv16_dataset_{name}_cap-{encoder}{-source}.h5 (copy of the llmvs file with `features` = caption embeddings).
  --source llava (default): captions_{name}_captions.json        -> cap-mpnet, cap-clip
  --source qwen:            captions_{name}_captions_qwen.json   -> cap-mpnet-qwen, cap-clip-qwen
  --source qwen_short:      captions_{name}_captions_qwen_short.json -> cap-mpnet-qwen_short, cap-clip-qwen_short

Needs sentence-transformers, which the CTVSUM .venv does not have; run it from a separate environment with -I
(CTVSUM's datasets.py would otherwise shadow the Hugging Face `datasets` package):
    python -I data_prep/make_caption_features.py --source qwen --encoders mpnet
"""
import argparse
import json

import h5py
import numpy as np
from sentence_transformers import SentenceTransformer

DATA = 'data/interim'
ENCODERS = {
    'mpnet': 'sentence-transformers/all-mpnet-base-v2',
    'clip': 'sentence-transformers/clip-ViT-L-14',      # CLIP ViT-L/14 text tower (LLaVA-1.5 uses its vision tower)
}

parser = argparse.ArgumentParser()
parser.add_argument('--source', default='llava', choices=['llava', 'qwen', 'qwen_short'])
parser.add_argument('--encoders', nargs='+', default=list(ENCODERS), choices=list(ENCODERS))
args = parser.parse_args()
cap_suffix = '' if args.source == 'llava' else f'_{args.source}'
var_suffix = '' if args.source == 'llava' else f'-{args.source}'

for tag in args.encoders:
    model = SentenceTransformer(ENCODERS[tag], device='cpu')
    for name in ['tvsum', 'summe']:
        caps = json.load(open(f'{DATA}/captions/{name}_captions{cap_suffix}.json'))
        # embed each distinct caption once (many repeat)
        uniq = sorted({c for v in caps.values() for c in v})
        emb = model.encode(uniq, batch_size=128, show_progress_bar=True, convert_to_numpy=True)
        lookup = dict(zip(uniq, emb))

        src_path = f'{DATA}/eccv16_dataset_{name}_llmvs_pool5.h5'
        dst_path = f'{DATA}/eccv16_dataset_{name}_cap-{tag}{var_suffix}.h5'
        with h5py.File(src_path, 'r') as src, h5py.File(dst_path, 'w') as dst:
            for k in src:
                g = dst.create_group(k)
                for d in src[k]:
                    if d != 'features':
                        src.copy(src[k][d], g, d)
                feats = np.stack([lookup[c] for c in caps[k]]).astype(np.float32)
                assert feats.shape[0] == src[k]['features'].shape[0], (name, k)
                g.create_dataset('features', data=feats)
        print(f'wrote {dst_path}  (d_inp={emb.shape[1]})')
