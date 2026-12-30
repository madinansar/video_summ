# unsup_videosumm

> [!WARNING]
> **Preliminary: work in progress.** The method, numbers and code are still changing and have not been peer reviewed.

Multimodal unsupervised video summarization, built on [CTVSUM](https://github.com/pangzss/pytorch-CTVSUM) (Pang et al., WACV 2023). It scores how *typical* and how *rare* each moment is, on video frames, text captions and whole shots, and adds an importance rating from a language model.

## Method

1. **Frame scores.** CTVSUM's three label-free scores: local dissimilarity (LD, rarity), global consistency (GC, typicality) and uniqueness (UNQ, filters generic frames). LD and GC are used untrained or after CTVSUM's contrastive training.
2. **Caption scores.** The same scores on frame captions (Qwen2.5-VL-7B, embedded with MPNet), averaged with the visual ones: `s = w · visual + (1 − w) · text`, `w ∈ {0.6, 0.7, 0.8}`.
3. **Shot scores.** LD and GC between whole shots, so long shots do not dominate.
4. **LLM saliency.** Qwen2.5-7B rates each shot from 1 to 10 using the captions only, never the video title.
5. **Recipe.** `s + 0.2 · (any subset of the four shot scores and the saliency)`, 14,208 combinations in total. For each test split, the recipe is chosen on labelled videos outside that test set.

No network is trained on labels, but choosing the recipe uses the labels of 24 (TVSum) or 13 (SumMe) non-test videos, so the method is **not fully label-free**.

## Results

Rank correlation with human annotators (higher is better). Our rows: mean over 5 splits × 5 seeds.

| Method | TVSum τ | TVSum ρ | SumMe τ | SumMe ρ |
|---|---:|---:|---:|---:|
| **Same splits (our runs)** | | | | |
| CTVSUM, rerun | 0.152 | 0.199 | 0.055 | 0.067 |
| Ours, visual only ‡ | 0.157 | 0.207 | 0.094 | 0.115 |
| Ours, no LLM saliency ‡ | 0.168 | 0.220 | 0.105 | 0.129 |
| **Ours, full ‡** | **0.174** | **0.229** | **0.107** | **0.130** |
| **Published (own splits)** | | | | |
| SUM-GAN | −0.054 | −0.070 | −0.010 | −0.012 |
| DR-DSN | 0.020 | 0.026 | 0.043 | 0.050 |
| DR-DSN, 2000 epochs | 0.152 | 0.198 | −0.016 | −0.022 |
| AC-SUM-GAN | 0.031 | 0.041 | 0.102 | 0.088 |
| CSNet + GL + RPE | 0.070 | 0.091 | – | – |
| ISCRL | 0.092 | 0.138 | – | – |
| MA | 0.110 | 0.144 | 0.046 | 0.057 |
| CA-SUM | 0.160 | 0.210 | – | – |
| CTVSUM, untrained LD | 0.106 | 0.139 | 0.096 | 0.117 |
| CTVSUM | 0.161 | 0.212 | 0.036 | 0.044 |
| LLM scoring captions (from LLMVS) | 0.051 | 0.056 | 0.170 | 0.189 |
| TRIM † | 0.181 | 0.228 | 0.127 | 0.140 |
| TRIMMER † | 0.195 | 0.255 | 0.135 | 0.151 |
| *Human* | *0.176* | *0.202* | *0.180* | *0.186* |

‡ Recipe chosen with labels of videos outside the test set. † First training stage sees all videos, including test videos, without labels. Bold marks our full method, not the best result in the table.

- The gain over CTVSUM on the same splits is significant on both datasets (Wilcoxon, p = 0.002 on 34 TVSum videos, p = 0.005 on 18 SumMe videos).
- TRIM and TRIMMER score higher on both datasets (TRIM's TVSum ρ is a tie), and scoring captions with an LLM is best on SumMe.
- On SumMe, most of the gain comes from untrained rarity scores, not from language.
- Published rows are copied from the papers and use different splits, so small differences are not meaningful.

## Setup and usage

Python 3.10. Download the TVSum and SumMe `eccv16_*` feature files as described in the [CTVSUM repository](https://github.com/pangzss/pytorch-CTVSUM#dataset-preparation) into `data/interim/`. Feature files, saliency ratings and checkpoints are not in this repository.

```bash
pip install -r requirements.txt

# captions and saliency inputs (the caption step needs sentence-transformers in a separate environment)
python -I data_prep/make_caption_features.py --source qwen --encoders mpnet
python data_prep/make_saliency_inputs.py
# -> rate the shots with Qwen2.5-7B on a GPU, save the ratings in data/interim/saliency/

# label-free CTVSUM training on frames and on captions (scores are cached)
PYTHONPATH=. python experiments/adaptive_gc_fusion_exp.py --seeds 0 1 2 3 4 --captions cap-mpnet-qwen

# recipe selection and results
NESTED_NAME=tvsum python nested_tvsum.py
NESTED_NAME=summe python nested_tvsum.py
```

Side experiments run from the repository root: `PYTHONPATH=. python experiments/<script>.py`.

| Path | Content |
|---|---|
| `nested_tvsum.py`, `component_ablation.py` | main results (TVSum and SumMe) and ablation |
| `ctvsum_supervised.py`, `supervised_weights.py` | comparison with supervised training |
| `lit_models/`, `configs/`, `main_*.py` | CTVSUM model and training |
| `data_prep/`, `notebooks/`, `scripts/` | feature preparation, GPU notebooks, shell scripts |
| `experiments/` | side experiments, including negative results |
| `text_exp_logs/` | logs behind the reported numbers |
| `app/` | local web demo |

## Credits

Based on the CTVSUM code ([MIT license](LICENSE)). Features and evaluation code come from [DR-DSN](https://github.com/KaiyangZhou/pytorch-vsumm-reinforce).

```bibtex
@inproceedings{pang2023contrastive,
  title={Contrastive Losses Are Natural Criteria for Unsupervised Video Summarization},
  author={Pang, Zongshang and Nakashima, Yuta and Otani, Mayu and Nagahara, Hajime},
  booktitle={WACV},
  year={2023}
}
```
