#!/bin/bash
# Batch 2: second seed for both modes and the plain network with 200 maps (about 20 minutes).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-python}"
nice -n 10 $PY train_void.py plain 1800 1    > ../logs/train_plain_1800_seed1.log 2>&1 &
nice -n 10 $PY train_void.py residual 1800 1 > ../logs/train_residual_1800_seed1.log 2>&1 &
nice -n 10 $PY train_void.py plain 200 0     > ../logs/train_plain_200_seed0.log 2>&1 &
wait
echo done > ../logs/batch2.done
