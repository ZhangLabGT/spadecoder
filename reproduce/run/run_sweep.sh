#!/bin/bash
# SpaDecoder (code_v2_sparse) timing sweep on GPU $1 (default 2). One run per setting, one-factor-at-a-time around
# the default (1000 spots/slice, 4 slices, K=20, 1000 permutations, gpu_batch 128). Each run -> results/runs/<id>.csv
# (one row per stage, incl. other GPU processes during the stage). Runs whose CSV ends with a 'save' row (or
# 'kernel' for the permutation sweep) are skipped. A run that runs out of GPU memory is recorded as OOM; in the
# spot sweep the larger sizes are then skipped.
GPU=${1:-2}
cd "${SPADECODER_DATA:?set SPADECODER_DATA}/spadecoder_timing"
PY="${SPADECODER_ENVS:?set SPADECODER_ENVS}/spadecoder/bin/python"
mkdir -p results/runs logs/runs
run() {  # spots slices K nsim [stop_after]
  id=sparse_spots$1_slices$2_K$3_nsim$4; csv=results/runs/$id.csv
  last=${5:-save}
  if [ -f $csv ] && tail -1 $csv | grep -q ",$last,[0-9.]*,ok,"; then echo "skip $id (done)"; return 0; fi
  echo "$(date '+%m-%d %H:%M') start $id"
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u "$(dirname "$0")/run_timed.py" --impl sparse \
     --n_spots $1 --n_slices $2 --num_augment $3 --nsim $4 ${5:+--stop_after $5} --out_csv $csv > logs/runs/$id.log 2>&1
  rc=$?; echo "$(date '+%m-%d %H:%M') end   $id exit $rc"; return $rc
}
# 0) real thymus sections, GPU alignment: check vs the CPU-alignment verification run (results/verify_gpualign)
if [ ! -f results/verify_gpualign/deconv_sparse_spots0_slices4_K20_nsim1000.pickle ]; then
  echo "$(date '+%m-%d %H:%M') start real-data run (GPU alignment)"
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u "$(dirname "$0")/run_timed.py" --impl sparse --n_spots 0 \
     --n_slices 4 --gpu_batch 64 --out_csv results/runs/sparse_real_thymus.csv --save_dir results/verify_gpualign > logs/runs/sparse_real_thymus.log 2>&1
  echo "$(date '+%m-%d %H:%M') end   real-data run exit $?"
fi
# 1) permutations (kernel only)
for n in 100 250 500 2000; do run 1000 4 20 $n kernel; done
# 2) default (full)
run 1000 4 20 1000
# 3) K
for k in 1 5 10 40; do run 1000 4 $k 1000; done
# 4) slices
for s in 2 8 12 16; do run 1000 $s 20 1000; done
# 5) spots per slice (stop at the first out-of-memory)
for n in 250 500 2000 4000 8000; do run $n 4 20 1000; rc=$?; [ $rc -eq 3 ] && { echo "OOM at $n spots - larger sizes skipped"; break; }; done
echo "$(date '+%m-%d %H:%M') SWEEP FINISHED"
