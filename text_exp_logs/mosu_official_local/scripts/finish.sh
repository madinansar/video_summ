#!/bin/bash
# Strictly sequential after the fetch (pid FETCH) and TripleSumm training (pid TRAIN) have both exited.
SP=/private/tmp/claude-502/-Users-madinaalzhanova-Desktop-ITU-7th-semester-vlm-grad/50969f3f-f5a9-4f10-8070-a774d3eea1b1/scratchpad
REPO="/Users/madinaalzhanova/Desktop/ITU/7th semester/vlm_grad/implementations/unsup_videosumm"
PY="$REPO/.venv/bin/python"; OUT=$SP/out_ext; mkdir -p $OUT
say() { echo "[$(date +%H:%M)] $*" >> $SP/overnight.log; }
export OMP_NUM_THREADS=4 TS_DEVICE=cpu PYTHONUNBUFFERED=1
while kill -0 $1 2>/dev/null; do sleep 30; done
say "fetch done: $(tail -1 $SP/fetch.log)"
while kill -0 $2 2>/dev/null; do sleep 30; done
say "TripleSumm train finished: $(tr '\r' '\n' < $SP/ts_train.log | grep -a -E 'Early stopping|TEST Results|Error|Killed' | tr '\n' ' ')"
for run in released subset_seed0; do
  ck=$([ $run = released ] && echo $SP/hf/best_model_ckpt_mosu.pth || echo $SP/ts/outputs/mosu/triplesumm/subset_s0/best_model_ckpt.pth)
  [ -f "$ck" ] || { say "skip $run (no checkpoint)"; continue; }
  ( cd $SP/ts && "$PY" main.py --mode test --dataset mosu --model triplesumm --data_dir $SP/mosu_ext --num_workers 0 \
      --exp_name ext_$run --model_ckpt $ck 2>&1 | tr '\r' '\n' | grep -a -v Warning > $OUT/triplesumm_$run.log )
  say "TripleSumm $run on extended test: $(grep -a 'TEST Results' $OUT/triplesumm_$run.log | tail -1)"
done
say "ours: prior + heads on extended test"
cd "$REPO" && PYTHONPATH=. "$PY" experiments/mosu_official.py --data $SP/mosu_ext --out $OUT --seeds 0 --device cpu --workers 0 > $OUT/ours.log 2>&1
say "ours exit $?"
grep -a -A 20 "== MoSu" $OUT/ours.log >> $SP/overnight.log
say "all done"
