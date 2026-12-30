"""Local web app: upload a video, watch the CTVSUM components being computed, get the summary video.
Run from unsup_videosumm/:  .venv/bin/python -m app.server      then open http://127.0.0.1:7860"""
import os
import re
import shutil
import subprocess
import threading
import traceback
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(f'{HERE}/.env'):                           # OPENROUTER_API_KEY=..., optional VLM_MODEL / VLM_BASE_URL
    for ln in open(f'{HERE}/.env'):
        k, eq, v = ln.strip().partition('=')
        if eq and not k.startswith('#'):
            os.environ.setdefault(k.strip(), v.strip().strip('"\''))

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import cv2
import imageio_ffmpeg
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app import stored, vlm
from app.features import embed_frames, embed_texts, kts_segments, read_frames
from app.pipeline import RECIPES, combine, load_model, select, text_parts, visual_parts

RUNS, FF = f'{HERE}/runs', imageio_ffmpeg.get_ffmpeg_exe()
MAX_MB, MAX_STEPS, STEP_FPS = 1024, 1200, 2.0
MAX_SHOTS = 120                                              # = 15 caption requests


def shot_seconds(duration):
    """5 s as in the TVSum / SumMe files; shorter under 2 min, where 5 s shots cannot fill a 15% summary"""
    return float(np.clip(duration / 24, 2.0, 5.0))


STAGES = ['prepare', 'frames', 'features', 'shots', 'visual', 'captions', 'saliency', 'score']
os.makedirs(RUNS, exist_ok=True)
JOBS, BUSY, RENDER = {}, threading.Lock(), threading.Lock()
app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost'])
_models = {}


def models():
    if not _models:
        _models.update(visual=load_model(f'{HERE}/weights/visual.pt', 1024), text=load_model(f'{HERE}/weights/text.pt', 768))
    return _models


def ff(*args):
    r = subprocess.run([FF, '-y', '-hide_banner', '-loglevel', 'error', *args], capture_output=True, text=True)
    if r.returncode:
        raise ValueError('ffmpeg: ' + (r.stderr.strip().splitlines() or ['failed'])[-1][:300])


class Job:
    def __init__(self, src, title, key, model, sample=None, vlm_on=True):
        self.vlm_on = vlm_on
        self.sample = sample                                 # 'tvsum/video_1': stored captions, no API
        self.id = uuid.uuid4().hex[:12]
        self.dir = f'{RUNS}/{self.id}'
        self.src, self.title, self.key, self.model = src, title, key, model
        self.stages = {s: {'state': 'wait', 'progress': 0, 'note': ''} for s in STAGES}
        self.parts, self.rev, self.error, self.done = {}, {}, None, False

    def put(self, name, value):
        self.parts[name] = value
        self.rev[name] = self.rev.get(name, 0) + 1

    def stage(self, s, state=None, progress=None, note=None):
        d = self.stages[s]
        if state: d['state'] = state
        if progress is not None: d['progress'] = round(float(progress), 3)
        if note is not None: d['note'] = note

    def run(self):
        cur = 'prepare'
        try:
            with BUSY:                                       # one video at a time: 8 GB machines
                for cur, f in (('prepare', self.prepare), ('frames', self.frames), ('features', self.features),
                               ('shots', self.shots), ('visual', self.visual), ('captions', self.language),
                               ('score', self.score)):
                    self.stage(cur, 'run')
                    f()
                    if self.stages[cur]['state'] == 'run':
                        self.stage(cur, 'done', 1)
                self.done = True
        except Exception as e:
            traceback.print_exc()
            self.stage(cur, 'fail')
            self.error = str(e) or type(e).__name__
        finally:
            self.key = None

    def prepare(self):
        """constant frame rate, <= 720p H.264 copy: plays in every browser and frame number / fps = time"""
        self.video = f'{self.dir}/video.mp4'
        ff('-i', self.src, '-map', '0:v:0', '-map', '0:a:0?', '-fpsmax', '30', '-fps_mode', 'cfr', '-vf',
           "scale='trunc(iw*min(1,720/min(iw,ih))/2)*2':'trunc(ih*min(1,720/min(iw,ih))/2)*2'",
           '-c:v', 'libx264', '-preset', 'superfast', '-crf', '26', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2',
           '-movflags', '+faststart', self.video)
        if not self.sample:
            os.remove(self.src)                              # the upload; benchmark files are never touched

    def frames(self):
        cap = cv2.VideoCapture(self.video)
        self.fps, n = cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        step = max(1, round(self.fps / STEP_FPS), int(np.ceil(n / MAX_STEPS)))
        self.small, thumbs, self.picks, self.n = read_frames(
            self.video, step=step, thumb_w=512, on_progress=lambda p: self.stage('frames', progress=p))
        if len(self.picks) < 12:
            raise ValueError('This video is too short: at least about 6 seconds are needed.')
        os.makedirs(f'{self.dir}/t')
        for i, t in enumerate(thumbs):
            cv2.imwrite(f'{self.dir}/t/{i}.jpg', t, [cv2.IMWRITE_JPEG_QUALITY, 82])
        h, w = thumbs[0].shape[:2]
        self.put('meta', {'title': self.title, 'duration': self.n / self.fps, 'times': (self.picks / self.fps).round(3).tolist(),
                          'aspect': w / h, 'step_s': step / self.fps})
        self.stage('frames', note=f'{len(self.picks)} frames, one every {step / self.fps:.2g} s')

    def features(self):
        self.x = embed_frames(self.small, lambda p: self.stage('features', progress=p))
        del self.small

    def shots(self):
        self.steps = kts_segments(self.x, min(MAX_SHOTS, round(self.n / self.fps / shot_seconds(self.n / self.fps))))
        starts = self.picks[self.steps[:, 0]]
        self.segs = np.stack([starts, np.append(starts[1:], self.n) - 1], 1).astype(np.int64)
        self.shot = np.repeat(np.arange(len(self.steps)), self.steps[:, 1] - self.steps[:, 0] + 1)
        self.put('shots', [{'a': round(a / self.fps, 3), 'b': round((b + 1) / self.fps, 3), 'mid': int((s + e + 1) // 2)}
                           for (a, b), (s, e) in zip(self.segs.tolist(), self.steps.tolist())])
        self.stage('shots', note=f'{len(self.segs)} shots')

    def visual(self):
        self.P = visual_parts(models()['visual'], self.x, self.shot)
        v = self.P['visual']
        self.put('visual', pack({'v_ld': v['laln_raw'], 'v_ld_tr': v['laln'], 'v_gc': v['lunif'], 'v_unq': v['unq'], 'v_shot_ld': self.P['visual shot LD']}))

    def use_text(self, caps):
        T = text_parts(models()['text'], embed_texts(caps), self.shot, True)
        t = T['text']
        self.P.update(T)
        self.put('text', pack({'t_ld': t['laln'], 't_gc': t['lunif_raw'], 't_unq': t['unq'],
                               't_shot_ld': T['text shot LD'], 't_shot_gc': T['text shot GC']}))

    def use_saliency(self, sal):
        """sal: 1-10 per shot, NaN = unrated -> number of unrated shots"""
        miss = int(np.isnan(sal).sum())
        sal[np.isnan(sal)] = np.nanmedian(sal)
        self.P['saliency'] = ((sal - sal.min()) / (sal.max() - sal.min() + 1e-12))[self.shot]
        self.put('saliency', {**pack({'saliency': self.P['saliency']}), 'ratings': sal.tolist()})
        return miss

    def language_stored(self):
        t = self.picks / self.fps
        caps, rate = stored.language(self.sample, t[[s['mid'] for s in self.parts['shots']]], self.n / self.fps)
        self.put('captions', caps)
        self.use_text(caps)
        self.stage('captions', 'done', 1, f'{len(caps)} stored Qwen2.5-VL captions')
        s, k = rate(t), np.arange(len(caps))                 # benchmark shots -> mean over each of our shots
        self.use_saliency(np.array([np.nanmean(s[self.shot == i]) if np.isfinite(s[self.shot == i]).any() else np.nan for i in k]))
        self.stage('saliency', 'done', 1, 'stored Qwen2.5-7B ratings')

    def language(self):
        if self.sample:
            return self.language_stored()
        if not self.key:
            for s in ('captions', 'saliency'):
                self.stage(s, 'skip', note='no API key, frames only' if self.vlm_on else 'turned off, frames only')
            return
        cur = 'captions'
        try:
            vs = vlm.Session(self.key, self.model)
            mids = [s['mid'] for s in self.parts['shots']]
            n = len(mids)

            def show(done, caps):
                self.stage('captions', progress=done / n)
                self.put('captions', caps)
            caps, borrowed = vlm.caption([f'{self.dir}/t/{i}.jpg' for i in mids], vs, show)
            self.put('captions', caps)
            self.stage('captions', 'done', 1, f'{n} captions by {vs.model}' + (f', {borrowed} borrowed from the nearest shot' if borrowed else ''))
            cur = 'saliency'
            self.stage('saliency', 'run')
            self.use_text(caps)
            sal = vlm.saliency(caps, vs)
            miss = self.use_saliency(sal)
            self.stage('saliency', 'done', 1, f'{miss} unrated shots set to the median' if miss else 'every shot rated 1 to 10')
        except vlm.VLMError as e:                            # visible in the UI; the visual recipe still works
            self.stage(cur, 'fail', note=str(e))
            if cur == 'captions':
                self.stage('saliency', 'skip', note='needs captions')
                self.parts.pop('captions', None)

    def score(self):
        self.S, out = {}, {}
        for mode, r in RECIPES.items():
            self.S[mode], c = combine(self.P, mode)
            text = r['text'] is not None and 'text' in self.P
            out[mode] = {'score': self.S[mode].round(4).tolist(), 'parts': pack(c), 'text': text,
                         'w': r['w'] if text else 1.0, 'visual': r['visual'], 'textr': r['text'] if text else None,
                         'addons': [a for a in r['addons'] if a in self.P]}
        self.put('scores', out)
        if self.sample:                                      # shown for comparison only, never used by a method
            self.S['human'], n = stored.human(self.sample, self.picks / self.fps, self.n / self.fps)
            self.put('human', {**pack({'score': self.S['human']}), 'viewers': n, 'metrics': stored.metrics(
                self.sample, self.picks / self.fps, self.n / self.fps, {m: self.S[m] for m in RECIPES})})


def pack(d):
    return {k: np.asarray(v).round(4).tolist() for k, v in d.items()}


@app.get('/api/config')
def config():
    try:
        ms, err = vlm.list_models(), None
    except Exception:
        ms, err = [{'id': vlm.DEFAULT_MODEL, 'free': True}], 'model list unavailable (offline?)'
    return {'has_key': bool(os.environ.get('OPENROUTER_API_KEY')), 'models': ms, 'default': vlm.DEFAULT_MODEL, 'error': err}


@app.post('/api/jobs')
def create(file: UploadFile = File(...), title: str = Form(''), api_key: str = Form(''), model: str = Form(''),
           use_vlm: bool = Form(True)):
    if file.size and file.size > MAX_MB * 1e6:
        raise HTTPException(413, f'The file is larger than {MAX_MB} MB.')
    if shutil.disk_usage(RUNS).free < 3 * (file.size or 0) + 5e8:
        raise HTTPException(507, 'Not enough free disk space for this video.')
    key = (api_key.strip() or os.environ.get('OPENROUTER_API_KEY', '')) if use_vlm else ''
    title = title.strip()[:200]
    job = Job(None, title or os.path.splitext(os.path.basename(file.filename or 'video'))[0], key,
              model or vlm.DEFAULT_MODEL, vlm_on=use_vlm)
    os.makedirs(job.dir)
    job.src = f'{job.dir}/upload'
    with open(job.src, 'wb') as f:
        shutil.copyfileobj(file.file, f, 1 << 20)
    return start(job)


def start(job):
    JOBS[job.id] = job
    threading.Thread(target=job.run, daemon=True).start()
    return {'id': job.id}


@app.get('/api/samples')
def samples():
    try:
        return [{'id': k, 'title': v['title']} for k, v in stored.videos().items()]
    except OSError:                                          # benchmark data not on this machine
        return []


class Sample(BaseModel):
    id: str


@app.post('/api/samples')
def create_sample(q: Sample):
    v = stored.videos().get(q.id)
    if not v:
        raise HTTPException(404, 'Unknown benchmark video.')
    job = Job(v['path'], v['title'], '', '', sample=q.id)
    os.makedirs(job.dir)
    return start(job)


def get(jid):
    if jid not in JOBS:
        raise HTTPException(404, 'This run is gone (the server was restarted). Upload the video again.')
    return JOBS[jid]


@app.get('/api/jobs/{jid}')
def status(jid: str):
    j = get(jid)
    return {'stages': j.stages, 'rev': {k: v for k, v in j.rev.items() if k in j.parts}, 'error': j.error, 'done': j.done}


@app.get('/api/jobs/{jid}/part/{name}')
def part(jid: str, name: str):
    j = get(jid)
    if name not in j.parts:
        raise HTTPException(404)
    return j.parts[name]


class Ask(BaseModel):
    mode: str
    percent: int


def pick(j, q, human=False):
    """human: the same shot selection on the viewers' score, with one fixed transform whatever the method"""
    if q.mode not in RECIPES or not 3 <= q.percent <= 70:
        raise HTTPException(422, 'bad mode or percent')
    if not j.done:
        raise HTTPException(409, 'still analysing')
    p, score = q.percent / 100, j.S['human' if human else q.mode]
    ids = select(score, j.segs, j.picks, j.n, p, 'highlights' if human else q.mode)
    if ids:
        cuts, whole = [j.segs[i].tolist() for i in ids], True
    else:                                                    # every shot is longer than the budget
        w = max(1, int(j.n * p))
        s = np.concatenate([[0], np.cumsum(np.repeat(score, np.diff(np.append(j.picks, j.n))))])
        a = int(np.argmax(s[w:] - s[:-w]))
        cuts, whole = [[a, a + w - 1]], False
        ids = sorted({int(np.searchsorted(j.segs[:, 1], x)) for x in cuts[0]})
    merged = []
    for a, b in cuts:
        if merged and merged[-1][1] + 1 == a:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return ids, merged, whole


@app.post('/api/jobs/{jid}/select')
def do_select(jid: str, q: Ask):
    j = get(jid)
    ids, cuts, whole = pick(j, q)
    n = sum(b - a + 1 for a, b in cuts)
    sec = lambda cs: [[a / j.fps, (b + 1) / j.fps] for a, b in cs]
    out = {'shots': ids, 'cuts': sec(cuts), 'whole_shots': whole, 'seconds': n / j.fps, 'share': n / j.n}
    if 'human' in j.S:
        hids, hcuts, hwhole = pick(j, q, human=True)
        # no overlap figure: short shots win the knapsack, so random scores already overlap by 47-70%
        out['human'] = {'shots': hids, 'cuts': sec(hcuts), 'whole_shots': hwhole}
    return out


@app.post('/api/jobs/{jid}/render')
def render(jid: str, q: Ask):
    j = get(jid)
    _, cuts, _ = pick(j, q)
    name = f'summary_{q.mode}_{q.percent}.mp4'
    dst = f'{j.dir}/{name}'
    with RENDER:
        if not os.path.exists(dst):
            v = '+'.join(f'between(n,{a},{b})' for a, b in cuts)
            t = '+'.join(f'between(t,{a / j.fps:.4f},{(b + 1) / j.fps:.4f})' for a, b in cuts)
            ff('-i', j.video, '-map', '0:v:0', '-map', '0:a:0?', '-vf', f"select='{v}',setpts=N/({j.fps:.6f}*TB)",
               '-af', f"aselect='{t}',asetpts=N/SR/TB", '-r', f'{j.fps:.6f}', '-c:v', 'libx264', '-preset', 'veryfast',
               '-crf', '21', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', dst + '.part.mp4')
            os.replace(dst + '.part.mp4', dst)
    safe = re.sub(r'[^\w\- ]+', '', j.title).strip() or 'video'
    return {'url': f'/runs/{jid}/{name}', 'filename': f'{safe} - {q.mode} {q.percent}%.mp4'}


@app.get('/')
def index():
    return FileResponse(f'{HERE}/static/index.html', headers={'Cache-Control': 'no-store'})


app.mount('/runs', StaticFiles(directory=RUNS), name='runs')
app.mount('/static', StaticFiles(directory=f'{HERE}/static'), name='static')

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=int(os.environ.get('PORT', 7860)), log_level='warning')
