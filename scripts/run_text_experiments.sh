#!/bin/bash
# Train + test CTVSUM (Canonical, 5 splits) on each text-feature variant, one after another.
# Usage: bash scripts/run_text_experiments.sh [variant ...]   (default: every variant whose h5 files exist)
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p text_exp_logs

VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(llmvs-gen llmvs-query llmvs-std visual+llmvs cap-mpnet cap-clip)

for v in "${VARIANTS[@]}"; do
  case $v in visual+llmvs) dim=6144 ;; visual*+cap-*) dim=1792 ;; cap-*) dim=768 ;; *) dim=5120 ;; esac   # macOS bash 3.2: no associative arrays
  for d in tvsum summe; do
    if [ ! -f "data/interim/eccv16_dataset_${d}_${v}.h5" ]; then
      echo "skip $v $d (no h5)"; continue
    fi
    log="text_exp_logs/${v}_${d}.log"
    $PY main_ablations.py is_raw=False data.name=$d data.features=$v model.d_inp=$dim \
        -t True --base configs/aln_uni_llmvs_config.yml > "$log" 2>&1
    echo "$v $d (exit $?): $(grep 'Average F-score' "$log")"
  done
done
