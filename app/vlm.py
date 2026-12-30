"""Captions and shot saliency from any OpenAI-compatible vision endpoint (default OpenRouter).

captions   one per shot (its middle frame), several frames per request, because free models are limited per request
           (OpenRouter: 20 / min and 50 / day, or 1000 / day after buying $10 of credits)
saliency   the prompt of LLM_saliency_kaggle.ipynb: rate every shot 1-10 from the captions of the whole video
"""
import base64
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

BASE = os.environ.get('VLM_BASE_URL', 'https://openrouter.ai/api/v1').rstrip('/')
DEFAULT_MODEL = os.environ.get('VLM_MODEL', 'google/gemma-4-31b-it:free')
PER_REQUEST = 8
FREE_ORDER = ['google/gemma-4-31b-it:free', 'google/gemma-4-26b-a4b-it:free', 'nvidia/nemotron-3.5-super-vl:free',
              'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free']
CAPTION = ('These are {n} separate frames of one video, numbered in order. For each frame, provide a detailed '
           'one-sentence description of what it shows. Describe only what is visible in that frame.\n'
           'Answer with exactly one line per frame, in the form <frame number>: <description>, and nothing else.')
RATE = ('Below are descriptions of the consecutive shots of one video, in order.\n'
        'Rate how important each shot is for a short summary of this video (the summary keeps about {pct}% of the '
        'video), from 1 (unimportant, can be skipped) to 10 (essential). Judge the video as a whole: what it is about '
        'and which moments a viewer would most want to see. Give low scores to repetitive or uninformative shots.\n'
        'Answer with exactly one line per shot, in the form <shot number>: <score>, and nothing else.')


class VLMError(RuntimeError):
    busy = False                                     # True: this model is overloaded or gone, another one may answer


class Session:
    """One video's key and model. A free model that is overloaded is replaced by the next free one for the rest of the
    video; a paid model is never substituted, and a free one is never replaced by a paid one."""
    def __init__(self, key, model):
        self.key, self.models, self.i, self.lock = key, [model], 0, threading.Lock()
        if model.endswith(':free'):
            self.models += [m for m in FREE_ORDER if m != model]

    @property
    def model(self):
        return self.models[self.i]

    def ask(self, content, max_tokens):
        while True:
            i = self.i
            try:
                return chat(content, self.key, self.models[i], max_tokens, tries=2 if len(self.models) > 1 else 4)
            except VLMError as e:
                with self.lock:
                    if not e.busy:
                        raise
                    if self.i == i:                  # otherwise another request already moved on
                        if i + 1 == len(self.models):
                            raise VLMError(f'every free model is busy; try later or pick a paid one. Last: {e}')
                        self.i = i + 1


def list_models():
    """Vision models: every free one, then the cheap Qwen-VL family (closest to the thesis captioner)."""
    if 'openrouter.ai' not in BASE:
        return [{'id': DEFAULT_MODEL, 'free': None}]
    out = []
    for m in requests.get(f'{BASE}/models', timeout=15).json()['data']:
        a, p = m.get('architecture', {}), m.get('pricing', {})
        if 'image' not in a.get('input_modalities', []) or a.get('output_modalities') != ['text']:
            continue
        free = m['id'].endswith(':free')
        if free or re.match(r'qwen/qwen[\d.]+-vl-[^:]+$', m['id']):
            out.append({'id': m['id'], 'free': free, 'in': float(p['prompt']) * 1e6, 'out': float(p['completion']) * 1e6})
    return sorted(out, key=lambda m: (m['id'] != DEFAULT_MODEL, not m['free'], m['in']))


def chat(content, key, model, max_tokens, tries=4):
    body = {'model': model, 'messages': [{'role': 'user', 'content': content}], 'temperature': 0,
            'max_tokens': max_tokens}
    if 'openrouter.ai' in BASE:
        body['reasoning'] = {'enabled': False}
    err, busy = '', True
    for t in range(tries):
        try:
            r = requests.post(f'{BASE}/chat/completions', json=body, headers={'Authorization': f'Bearer {key}'},
                              timeout=(10, 60))
        except requests.RequestException as e:
            err = f'network error ({type(e).__name__})'
            time.sleep(2 * (t + 1))
            continue
        try:
            d = r.json()
        except ValueError:
            d = {}
        e = d.get('error')
        if r.ok and not e and d.get('choices'):
            return d['choices'][0]['message'].get('content') or ''
        e = e if isinstance(e, dict) else {'message': str(e or r.reason)}
        err = f"{r.status_code}: {e.get('message', '')} {(e.get('metadata') or {}).get('raw', '')}".strip()[:180]
        if r.status_code == 400 and 'reasoning' in body and 'reasoning' in err.lower():
            del body['reasoning']                    # some models cannot switch reasoning off
            body['max_tokens'] = max_tokens + 3000
            continue
        if r.status_code in (400, 401, 402, 403, 404) or 'per-day' in err:
            busy = r.status_code == 404
            break                                    # retrying cannot help
        wait = r.headers.get('Retry-After', '')
        if t + 1 < tries:
            time.sleep(min(20.0, float(wait) if wait.isdigit() else 4 * 2 ** t))
    e = VLMError(err)
    e.busy = busy
    raise e


def parse_lines(text, n):
    out = [None] * n
    for m in re.finditer(r'^\W*(?:frame|shot)?\s*(\d+)\W*[:.)\-]\W*(.+)$', text, flags=re.M | re.I):
        i = int(m.group(1)) - 1
        if 0 <= i < n and out[i] is None:
            out[i] = m.group(2).strip(' *')
    return out


def caption(paths, session, on_result):
    """on_result(done, captions so far) after every request. -> (captions, how many had to be borrowed)"""
    out = [None] * len(paths)

    def ask(ids):
        c = []
        for j, i in enumerate(ids):
            b = base64.b64encode(open(paths[i], 'rb').read()).decode()
            c += [{'type': 'text', 'text': f'Frame {j + 1}:'},
                  {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b}'}}]
        c.append({'type': 'text', 'text': CAPTION.format(n=len(ids))})
        for i, t in zip(ids, parse_lines(session.ask(c, 90 * len(ids) + 60), len(ids))):
            out[i] = t

    for _ in range(2):                               # second pass: only frames the model skipped
        todo = [i for i, t in enumerate(out) if t is None]
        chunks = [todo[a:a + PER_REQUEST] for a in range(0, len(todo), PER_REQUEST)]
        with ThreadPoolExecutor(3) as pool:
            futs = [pool.submit(ask, c) for c in chunks]
            try:
                for f in futs:
                    f.result()
                    on_result(sum(t is not None for t in out), list(out))
            except VLMError:
                for f in futs:
                    f.cancel()
                raise
    have = [i for i, t in enumerate(out) if t is not None]
    if len(have) < 0.7 * len(out):
        raise VLMError(f'the model described only {len(have)} of {len(out)} shots; try another model')
    return [t if t is not None else out[min(have, key=lambda h: abs(h - i))] for i, t in enumerate(out)], len(out) - len(have)


def saliency(captions, session, pct=15, title=None):
    """-> 1-10 score per shot (NaN where the answer has none)."""
    n = len(captions)
    lines = '\n'.join(f'{i + 1}: {t}' for i, t in enumerate(captions))
    head = f'Video title: {title}\n\n' if title else ''
    ans = parse_lines(session.ask(f'{head}{RATE.format(pct=pct)}\n\nShots:\n{lines}', 10 * n + 64), n)
    s = np.full(n, np.nan)
    for i, a in enumerate(ans):
        m = re.match(r'\d+(?:\.\d+)?', a or '')
        if m and 1 <= float(m.group()) <= 10:
            s[i] = float(m.group())
    if np.isnan(s).mean() > 0.5:
        raise VLMError('the model did not return usable shot scores')
    return s
