#!/bin/bash
# Batch 1: three single-thread trainings in parallel (about 20 minutes on this 4-core machine).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-python}"
nice -n 10 $PY train_void.py plain 1800 0    > ../logs/train_plain_1800_seed0.log 2>&1 &
nice -n 10 $PY train_void.py residual 1800 0 > ../logs/train_residual_1800_seed0.log 2>&1 &
nice -n 10 $PY train_void.py residual 200 0  > ../logs/train_residual_200_seed0.log 2>&1 &
wait
echo done > ../logs/batch1.done
