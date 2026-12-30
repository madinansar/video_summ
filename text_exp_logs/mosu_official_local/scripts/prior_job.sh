#!/bin/bash
# TripleSumm + our prior vs TripleSumm, equal labels (819 train videos), extended official test set.
# Starts only after the overnight pipeline (pid $1) has exited; one training at a time. Log: $SP/prior.log
SP=/private/tmp/claude-502/-Users-madinaalzhanova-Desktop-ITU-7th-semester-vlm-grad/50969f3f-f5a9-4f10-8070-a774d3eea1b1/scratchpad
PY="/Users/madinaalzhanova/Desktop/ITU/7th semester/vlm_grad/implementations/unsup_videosumm/.venv/bin/python"
LOG=$SP/prior.log
say() { echo "[$(date +%H:%M)] $*" >> $LOG; }
export OMP_NUM_THREADS=4 TS_DEVICE=cpu PYTHONUNBUFFERED=1
while kill -0 $1 2>/dev/null; do sleep 60; done
say "overnight finished; building prior h5"
[ -f $SP/out_ext/prior_seed0.pkl ] || { say "no prior_seed0.pkl (ours run failed?) - stop"; exit 1; }
P=$("$PY" $SP/make_prior_h5.py $SP/out_ext/prior_seed0.pkl $SP/mosu_ext 2>> $LOG) || { say "prior h5 failed"; exit 1; }
say "prior dim $P; free disk $(df -h / | tail -1 | awk '{print $4}')"
run() {   # name seed extra-args
  rm -rf $SP/ts/outputs/mosu/triplesumm/$1
  ( cd $SP/ts && "$PY" main.py --mode train --dataset mosu --model triplesumm --data_dir $SP/mosu_ext --num_workers 0 \
      --exp_name $1 --seed $2 ${@:3} 2>&1 | tr '\r' '\n' | grep -a -v Warning > $SP/out_ext/ts_$1.log )
  rm -f $SP/ts/outputs/mosu/triplesumm/$1/*attn*
  say "$1: $(grep -a -E 'Early stopping' $SP/out_ext/ts_$1.log | tail -1 | xargs) | $(grep -a 'TEST Results' $SP/out_ext/ts_$1.log | tail -1)"
}
say "TripleSumm + prior, seed 0 (baseline seed 0 = triplesumm_subset_seed0.log from the overnight run)"
run prior_s0 0 --prior_dim $P
for s in 1 2; do
  run base_s$s $s
  run prior_s$s $s --prior_dim $P
done
say "all done"
