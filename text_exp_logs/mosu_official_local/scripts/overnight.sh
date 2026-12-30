#!/bin/bash
# Overnight: TripleSumm on the 819 train videos (parallel with fetching 2000 extra test videos), then every row
# re-evaluated on the extended test set. Progress: $SP/overnight.log
SP=/private/tmp/claude-502/-Users-madinaalzhanova-Desktop-ITU-7th-semester-vlm-grad/50969f3f-f5a9-4f10-8070-a774d3eea1b1/scratchpad
REPO="/Users/madinaalzhanova/Desktop/ITU/7th semester/vlm_grad/implementations/unsup_videosumm"
PY="$REPO/.venv/bin/python"
LOG=$SP/overnight.log
OUT=$SP/out_ext
mkdir -p $OUT
say() { echo "[$(date +%H:%M)] $*" >> $LOG; }
export OMP_NUM_THREADS=4 TS_DEVICE=cpu PYTHONUNBUFFERED=1

say "start: TripleSumm train (819) + fetch up to 2400 extra (2.5 h cap) test videos in parallel"
( cd $SP/ts && "$PY" -X faulthandler main.py --mode train --dataset mosu --model triplesumm --data_dir $SP/mosu_local \
    --num_workers 0 --exp_name subset_s0 --seed 0 > $SP/ts_train.log 2>&1
  echo "exit $?" >> $SP/ts_train.log ) &
TS=$!
FETCH_HOURS=2.5 WORKERS=12 "$PY" -I $SP/fetch_test_ext.py $SP/hf/mosu_split.json $SP/hf/mosu_gt.h5 $SP/mosu_local $SP/mosu_ext 2400 > $SP/fetch.log 2>&1
say "fetch done: $(tail -1 $SP/fetch.log)"
wait $TS
say "TripleSumm train: $(grep -a -E 'Early stopping|TEST Results' $SP/ts_train.log | tr '\r' '\n' | grep -a -E 'Early|TEST' | tail -2 | tr '\n' ' ') $(tail -1 $SP/ts_train.log)"

CK=$SP/ts/outputs/mosu/triplesumm/subset_s0/best_model_ckpt.pth
for run in released subset_seed0; do
  ck=$([ $run = released ] && echo $SP/hf/best_model_ckpt_mosu.pth || echo $CK)
  [ -f "$ck" ] || { say "skip $run (no checkpoint)"; continue; }
  ( cd $SP/ts && "$PY" main.py --mode test --dataset mosu --model triplesumm --data_dir $SP/mosu_ext --num_workers 0 \
      --exp_name ext_$run --model_ckpt $ck 2>&1 | tr '\r' '\n' | grep -a -v Warning > $OUT/triplesumm_$run.log )
  say "TripleSumm $run on extended test: $(grep -a 'TEST Results' $OUT/triplesumm_$run.log | tail -1)"
done

say "ours: prior + heads on extended test"
cd "$REPO" && PYTHONPATH=. "$PY" experiments/mosu_official.py --data $SP/mosu_ext --out $OUT --seeds 0 --device cpu --workers 0 > $OUT/ours.log 2>&1
say "ours exit $?"
grep -a -A 20 "== MoSu" $OUT/ours.log >> $LOG
say "all done"
