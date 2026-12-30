"""Live feature extraction for the demo: the same three ingredients as the benchmark .h5 files, from a raw video.

visual   GoogLeNet pool5 (1024-d, torchvision weights, L2-normalised). NOT the same basis as eccv16_*_google_pool5.h5
         (another export of the network; same-frame cosine ~0.4), so models trained on those files must not be used on
         these features. app/train_live.py trains CTVSUM on features from this file.
shots    KTS on the visual features (../vidsum/src/vidsum/eval/kts.py), one shot per ~5 s as in the TVSum h5
text     all-mpnet-base-v2 caption embeddings (768-d), as make_caption_features.py
"""
import importlib.util
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
_nets = {}


def googlenet():
    if 'g' not in _nets:
        import torchvision
        net = torchvision.models.googlenet(weights='IMAGENET1K_V1')
        net.fc = torch.nn.Identity()
        _nets['g'] = net.eval().to(DEVICE)
    return _nets['g']


@torch.no_grad()
def embed_frames(frames, on_progress=None, bs=32):
    """frames: (T, 224, 224, 3) uint8 RGB -> (T, 1024) unit vectors."""
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), bs):
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + bs])).permute(0, 3, 1, 2).float() / 255
        out.append(googlenet()(((x - mean) / std).to(DEVICE)).cpu())
        if on_progress:
            on_progress(min(i + bs, len(frames)) / len(frames))
    return F.normalize(torch.cat(out), dim=-1).numpy()


def read_frames(path, picks=None, step=None, thumb_w=0, on_progress=None):
    """Decode sequentially and keep the frames in `picks` (or every `step`-th).
    -> (224x224 RGB array, thumbnails (list of BGR, empty if thumb_w=0), picks, n_frames)"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError('OpenCV cannot open this video')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    want = None if picks is None else set(int(p) for p in picks)
    small, thumbs, kept, i = [], [], [], 0
    while cap.grab():
        if (i in want) if want is not None else (i % step == 0):
            ok, f = cap.retrieve()
            if ok:
                small.append(cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1])
                kept.append(i)
                if thumb_w:
                    h, w = f.shape[:2]
                    s = min(1.0, thumb_w / max(h, w))
                    thumbs.append(cv2.resize(f, (max(2, round(w * s)), max(2, round(h * s))),
                                             interpolation=cv2.INTER_AREA))
                if on_progress and len(kept) % 20 == 0:
                    on_progress(min(1.0, i / total))
        i += 1
    cap.release()
    if not kept:
        raise ValueError('no frame could be decoded from this video')
    return np.stack(small), thumbs, np.array(kept), i


def kts_segments(x, n_shots, lmin=2):
    """(T, C) unit features -> (S, 2) inclusive [first, last] step of each shot. The number of shots is given, as in the
    benchmark files (TVSum h5: exactly one shot per 10 sampled frames = 5 s); KTS places the boundaries."""
    if 'kts' not in _nets:
        spec = importlib.util.spec_from_file_location('kts', os.path.join(ROOT, '../vidsum/src/vidsum/eval/kts.py'))
        _nets['kts'] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_nets['kts'])
    n = len(x)
    x = x.astype(np.float64)
    m = int(np.clip(n_shots, 1, n // (lmin + 1))) - 1
    cps = _nets['kts'].cpd_nonlin(x @ x.T, m, lmin=lmin)[0] if m > 0 else []
    b = sorted({0, n} | {int(c) for c in cps if 0 < c < n})
    return np.array([[a, c - 1] for a, c in zip(b[:-1], b[1:])], dtype=np.int64)


@torch.no_grad()
def embed_texts(texts, bs=32):
    if 't' not in _nets:
        from transformers import AutoModel, AutoTokenizer
        name = 'sentence-transformers/all-mpnet-base-v2'
        _nets['t'] = (AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval())
    tok, net = _nets['t']
    uniq = sorted(set(texts))
    out = []
    for i in range(0, len(uniq), bs):
        b = tok(uniq[i:i + bs], padding=True, truncation=True, max_length=384, return_tensors='pt')
        h = net(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).float()
        out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1))
    lookup = dict(zip(uniq, torch.cat(out).numpy()))
    return np.stack([lookup[t] for t in texts])
