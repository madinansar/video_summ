# CTVSUM bench: upload a video, watch the method work, get the summary

```bash
cd implementations/unsup_videosumm
cp app/.env.example app/.env        # paste the OpenRouter key (or paste it in the page instead)
.venv/bin/python -m app.server      # http://127.0.0.1:7860
```

Extra packages (added to the existing .venv, nothing else changed version):
`pip install 'opencv-python-headless<4.9' 'transformers<4.40' fastapi uvicorn python-multipart imageio-ffmpeg`

## What runs where
| Step | Where |
|---|---|
| 2 fps sampling, GoogLeNet, KTS, LD / GC / UNQ, shot terms, knapsack, cutting | this computer |
| one caption per shot (8 frames per request), saliency rating | OpenRouter, or any OpenAI-compatible server via `VLM_BASE_URL` |

**Benchmark video** on the start page runs TVSum / SumMe videos with the captions and ratings already stored in
`data/interim` (`stored.py`): no key, nothing sent online. The final models were trained, label-free, on these videos.
The page then also shows the ground truth: the benchmark's mean viewer score, and the shots the same selection would
keep from that score. It is never used by a method. The
tau / rho / F1 table is the thesis evaluator (`ctvsum_supervised.evaluate`) on that one video, plus random scores.

A busy free model is replaced by the next free one, never by a paid one. Without a key, or if the model fails, the visual recipe is used alone and the page says so.

## Differences from the reported method
- **Features**: torchvision GoogLeNet is another export than `eccv16_*_google_pool5.h5` (same-frame cosine ~0.4), so
  CTVSUM was retrained label-free on features from this extractor (`extract_live.py`, `train_live.py final`).
- **Captions**: one per shot, not per frame, and not from Qwen2.5-VL-7B (no longer listed on OpenRouter).
- **Recipes**: component-wise majority of the 25 nested picks. Overview = TVSum picks, Highlights = SumMe picks.
- **Original CTVSUM** (third method): Pang et al., WACV 2023, trained LD x trained GC x UNQ on the frames, nothing else.
  Same scores as `LitModel.compute_scores` with the same weights; uses the paper's TVSum score transform. The weights
  are the retrained ones above, not the paper's.
- **Shots**: one per ~5 s as in the benchmark files, down to 2 s for videos under 2 minutes; at most 120.
- **Title**: names the file only; no model ever reads it.
- **Page**: draws only the tracks the chosen method uses. The shot-level terms (weight 0.2 each) count in the score but are
  not drawn.

## Check on the benchmarks
`python -m app.train_live check NAME SPLIT`, then `report`. 5 splits, seed 0, models trained without the test videos,
stored Qwen2.5-VL captions and Qwen2.5-7B saliency (NOT the OpenRouter model). The recipe itself was chosen with labels
of all splits, so these are slightly optimistic. SumMe has raw files for only 8 distinct test videos: too few to conclude.

| | TVSum F1 / tau / rho | SumMe (8 videos) |
|---|---|---|
| caption per frame | 60.5 / 0.170 / 0.224 | 51.4 / 0.097 / 0.118 |
| caption per shot (this app) | 60.4 / 0.166 / 0.219 | 47.2 / 0.086 / 0.106 |
| frames only, no VLM | 58.9 / 0.141 / 0.185 | 48.1 / 0.073 / 0.090 |
| original CTVSUM | 59.4 / 0.143 / 0.189 | 44.0 / 0.084 / 0.102 |

Uploads and results stay in `app/runs/` (git-ignored) until you delete them.
