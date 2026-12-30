#!/bin/bash
SP=/private/tmp/claude-502/-Users-madinaalzhanova-Desktop-ITU-7th-semester-vlm-grad/50969f3f-f5a9-4f10-8070-a774d3eea1b1/scratchpad
PY="/Users/madinaalzhanova/Desktop/ITU/7th semester/vlm_grad/implementations/unsup_videosumm/.venv/bin/python"
say() { echo "[$(date +%H:%M)] $*" >> $SP/overnight.log; }
export OMP_NUM_THREADS=4 TS_DEVICE=cpu PYTHONUNBUFFERED=1
rm -rf $SP/ts/outputs/mosu/triplesumm/subset_s0
say "TripleSumm train relaunched (micro-batches of 8, same gradient)"
cd $SP/ts && "$PY" -X faulthandler main.py --mode train --dataset mosu --model triplesumm --data_dir $SP/mosu_local \
    --num_workers 0 --exp_name subset_s0 --seed 0 > $SP/ts_train.log 2>&1
rc=$?
say "TripleSumm train exit $rc: $(tr '\r' '\n' < $SP/ts_train.log | grep -a -E 'Early stopping|TEST Results' | tr '\n' ' ')"
until grep -q "fetch done" $SP/overnight.log; do sleep 60; done
CK=$SP/ts/outputs/mosu/triplesumm/subset_s0/best_model_ckpt.pth
[ -f $CK ] || { say "no TripleSumm checkpoint"; exit 1; }
"$PY" main.py --mode test --dataset mosu --model triplesumm --data_dir $SP/mosu_ext --num_workers 0 --exp_name ext_subset \
    --model_ckpt $CK 2>&1 | tr '\r' '\n' | grep -a -v Warning > $SP/out_ext/triplesumm_subset_seed0.log
say "TripleSumm (819) on extended test: $(grep -a 'TEST Results' $SP/out_ext/triplesumm_subset_seed0.log | tail -1)"
