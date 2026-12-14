"""Our prior (mosu_official.py build_prior: our score + all LD / GC / UNQ terms + shot GC / LD, visual and text) as
<data>/mosu/mosu_prior.h5 for TripleSumm + prior. Columns standardised with TRAIN videos' statistics only.
Lengths checked against the visual features (TripleSumm concatenates them per step).
  python make_prior_h5.py <prior_seed0.pkl> <data dir with mosu/>   -> prints the prior dim"""
import json, os, pickle, sys
import h5py, numpy as np

prior = pickle.load(open(sys.argv[1], 'rb'))
d = os.path.join(sys.argv[2], 'mosu')
split = json.load(open(os.path.join(d, 'mosu_split.json')))
keys = split['train_keys'] + split['val_keys'] + split['test_keys']
tr = np.concatenate([prior[k] for k in split['train_keys']])
mu, sd = tr.mean(0), tr.std(0) + 1e-6
vis = h5py.File(os.path.join(d, 'mosu_feat_visual_clip.h5'), 'r')
bad = 0
with h5py.File(os.path.join(d, 'mosu_prior.h5'), 'w') as f:
    for k in keys:
        p = ((prior[k] - mu) / sd).astype(np.float32)
        T = vis[k].shape[0]
        if len(p) != T:
            bad += 1
            p = p[:T] if len(p) > T else np.concatenate([p, np.repeat(p[-1:], T - len(p), 0)])
        f.create_dataset(k, data=p)
print(f'prior dim {tr.shape[1]}; {len(keys)} videos; length fixes {bad}', file=sys.stderr)
print(tr.shape[1])
