"""Local MoSu subset in TripleSumm's file format, from the 1000 videos already in data/interim (no big downloads).
Split = the official mosu_split.json restricted to those videos (819 train / 100 val / 81 test).
gt = the official mosu_gt.h5 groups for those videos.  usage: make_local_subset.py <split.json> <gt.h5> <out_dir>"""
import json, os, sys
import h5py, numpy as np

split_p, gt_p, out = sys.argv[1:4]
dst = os.path.join(out, 'mosu'); os.makedirs(dst, exist_ok=True)
src = {'mosu_feat_visual_clip.h5': 'data/interim/eccv16_dataset_mosu_clip.h5',
       'mosu_feat_text_roberta.h5': 'data/interim/eccv16_dataset_mosu_roberta.h5',
       'mosu_feat_audio_ast.h5': 'data/interim/eccv16_dataset_mosu_ast.h5'}
loc = set(h5py.File(src['mosu_feat_visual_clip.h5'], 'r').keys())
s = json.load(open(split_p))
sub = {k: [v for v in s[k] if v in loc] for k in ('train_keys', 'val_keys', 'test_keys')}
json.dump(sub, open(os.path.join(dst, 'mosu_split.json'), 'w'))
keys = sub['train_keys'] + sub['val_keys'] + sub['test_keys']
print({k: len(v) for k, v in sub.items()})

worst = 0.0
with h5py.File(gt_p, 'r') as gi, h5py.File(os.path.join(dst, 'mosu_gt.h5'), 'w') as go, \
        h5py.File(src['mosu_feat_visual_clip.h5'], 'r') as ours:
    for k in keys:
        gi.copy(gi[k], go, name=k)
        a, b = gi[k]['gt_score'][...], ours[k]['gtscore'][...]
        worst = max(worst, np.abs(a - b).max() if a.shape == b.shape else np.inf)
print('max |official gt_score - our gtscore| =', worst)

for fn, sp in src.items():
    with h5py.File(sp, 'r') as fi, h5py.File(os.path.join(dst, fn), 'w') as fo:
        for k in keys:
            fo.create_dataset(k, data=fi[k]['features'][...].astype(np.float16))
    print(fn, 'written')
