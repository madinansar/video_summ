"""Add N random official TEST videos to the local subset by HTTP range reads (no 46 GB downloads).
<ext>/mosu/<modality>.h5 = HDF5 external links to the videos in <mosu_local> (no copy, no write to those files)
+ the fetched test videos (float16, length aligned to gt_score: trim / repeat last row, counted).
mosu_gt.h5 = symlink to the full official gt; mosu_split.json: train / val as local, test = local test + fetched,
official order. Resumable; the random order is a fixed shuffle, so any n is a prefix of a larger n.
  python fetch_test_ext.py <official split.json> <official gt.h5> <mosu_local dir> <ext dir> <n_extra>"""
import json, os, random, sys, time
from multiprocessing import Pool
import h5py, numpy as np

BASE = 'https://huggingface.co/datasets/hminjeong/TripleSumm-MoSu/resolve/main/'
FILES = ['mosu_feat_visual_clip.h5', 'mosu_feat_text_roberta.h5', 'mosu_feat_audio_ast.h5']
_h = None


def _open():
    import fsspec
    return [h5py.File(fsspec.filesystem('http').open(BASE + f, 'rb', block_size=1 << 16, cache_type='readahead'), 'r')
            for f in FILES]


def fetch(k):
    global _h
    for attempt in range(5):
        try:
            if _h is None:
                _h = _open()
            return k, [h[k][...].astype(np.float16) for h in _h]
        except Exception as e:
            print(f'{k}: retry {attempt + 1} ({type(e).__name__}: {e})', flush=True)
            _h = None
            time.sleep(5 * (attempt + 1))
    return k, None


def main():
    split_p, gt_p, local, ext, n = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    d, e = os.path.abspath(os.path.join(local, 'mosu')), os.path.join(ext, 'mosu')
    os.makedirs(e, exist_ok=True)
    off = json.load(open(split_p))
    sub = json.load(open(os.path.join(d, 'mosu_split.json')))
    loc = sub['train_keys'] + sub['val_keys'] + sub['test_keys']
    pool_keys = [k for k in off['test_keys'] if k not in set(sub['test_keys'])]
    random.Random(0).shuffle(pool_keys)
    extra = pool_keys[:n]
    outs = [h5py.File(os.path.join(e, f), 'a') for f in FILES]
    for o, f in zip(outs, FILES):
        for k in loc:
            if k not in o:
                o[k] = h5py.ExternalLink(os.path.join(d, f), '/' + k)
    if not os.path.lexists(os.path.join(e, 'mosu_gt.h5')):
        os.symlink(os.path.abspath(gt_p), os.path.join(e, 'mosu_gt.h5'))
    gi = h5py.File(gt_p, 'r')
    todo = [k for k in extra if not all(k in o for o in outs)]
    print(f'{len(extra)} extra test videos, {len(todo)} to fetch', flush=True)
    t0, done, mism, failed = time.time(), 0, 0, []
    hours = float(os.environ.get('FETCH_HOURS', 'inf'))
    with Pool(int(os.environ.get('WORKERS', 8))) as p:
        for k, arrs in p.imap_unordered(fetch, todo):
            if time.time() - t0 > hours * 3600:
                print(f'time limit {hours} h reached', flush=True)
                break
            if arrs is None:
                failed.append(k)
                continue
            T = gi[k]['gt_score'].shape[0]
            for o, a in zip(outs, arrs):
                if len(a) != T:
                    mism += 1
                    a = a[:T] if len(a) > T else np.concatenate([a, np.repeat(a[-1:], T - len(a), 0)])
                if k in o:
                    del o[k]
                o.create_dataset(k, data=a)
            done += 1
            if done % 100 == 0 or done == 8:
                for o in outs:
                    o.flush()
                print(f'   {done}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
    got = set.intersection(*[set(o.keys()) for o in outs])
    for o in outs:
        o.close()
    test = [k for k in off['test_keys'] if k in set(sub['test_keys']) or (k in set(extra) and k in got)]
    json.dump({'train_keys': sub['train_keys'], 'val_keys': sub['val_keys'], 'test_keys': test},
              open(os.path.join(e, 'mosu_split.json'), 'w'))
    print(f'fetched {done}, failed {len(failed)}, length mismatches fixed {mism}; test set now {len(test)}', flush=True)


if __name__ == '__main__':
    main()
