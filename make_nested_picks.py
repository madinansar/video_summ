"""Export the main nested full-grid pick (nested_tvsum.py, 'nested: full grid (main)') per (seed, split) as JSON,
so ctvsum_supervised.py can rebuild OUR full method (frame recipe + shot terms + no-title saliency) on any video.
Same selection as nested_tvsum.pick(seed, s, every): best mean tau over the other splits' test videos that are not in
split s's test set. Reads text_exp_logs/nested_{name}_taus.pkl; writes text_exp_logs/nested_{name}_picks.json.
  python make_nested_picks.py --names tvsum summe
"""
import argparse
import json
import pickle

import numpy as np

from nested_tvsum import ADDONS, CANDS, label

ap = argparse.ArgumentParser()
ap.add_argument('--names', nargs='+', default=['tvsum', 'summe'])
for name in ap.parse_args().names:
    splits = json.load(open(f'data/interim/splits/{name}_splits.json'))
    E = pickle.load(open(f'text_exp_logs/nested_{name}_taus.pkl', 'rb'))
    out = {}
    for (sd, s) in sorted(E):
        test = set(splits[s]['test_keys'])
        val = [E[(sd, j)]['/' + k][:, 0] for j in range(5) if j != s for k in splits[j]['test_keys'] if k not in test]
        i = int(np.nanargmax(np.nanmean(val, axis=0)))
        (v, t, w), a = CANDS[i]
        out[f'{sd}_{s}'] = {'visual': list(v), 'text': None if t is None else list(t), 'w': w,
                            'addons': [n for n, on in zip(ADDONS, a) if on], 'label': label(CANDS[i]), 'index': i}
    json.dump(out, open(f'text_exp_logs/nested_{name}_picks.json', 'w'), indent=1)
    u, c = np.unique([p['label'] for p in out.values()], return_counts=True)
    print(f'{name}: {len(out)} picks')
    for n, lb in sorted(zip(c, u), reverse=True):
        print(f'   {n:2d}x  {lb}')
