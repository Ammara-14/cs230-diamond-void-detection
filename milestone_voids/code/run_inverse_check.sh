#!/bin/bash
# Inverse check: three single-thread trainings in parallel (about 20 minutes on this 4-core machine).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-python}"
nice -n 10 $PY train_inverse.py mixed 0   > ../logs/followup/train_inverse_mixed_seed0.log 2>&1 &
nice -n 10 $PY train_inverse.py 0.5 1 0   > ../logs/followup/train_inverse_noise0.5_x1_seed0.log 2>&1 &
nice -n 10 $PY train_inverse.py 0.5 4 0   > ../logs/followup/train_inverse_noise0.5_x4_seed0.log 2>&1 &
wait
echo done > ../logs/followup/inverse.done
