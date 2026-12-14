#!/bin/bash
# Same experiment set as for the detailed Qwen captions, on cap-mpnet-qwen_short.
cd "$(dirname "$0")/.."
PY=.venv/bin/python; C=cap-mpnet-qwen_short
for d in tvsum summe; do
  $PY main_ablations.py is_raw=True data.name=$d data.features=$C model.d_inp=768 \
      -t True --base configs/aln_uni_llmvs_config.yml > text_exp_logs/raw_${C}_${d}.log 2>&1
  echo "raw $d: $(grep 'Average F-score' text_exp_logs/raw_${C}_${d}.log)"
done
$PY fuse_scores.py --seeds 0 1 2 --caption $C --weights 0.5 0.6 0.7 0.8 0.9 > text_exp_logs/score_fusion_qwen_short_ratios.log 2>&1
echo "fusion exit $?"
$PY cross_attn_exp.py --seeds 0 1 2 --caption $C > text_exp_logs/cross_attn_qwen_short.log 2>&1
echo "cross-attn exit $?"
