#!/bin/bash
# Regularised inversion baseline on three measurement conditions (about 5 minutes each on one core).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LAMS=0.01,0.03,0.1,0.3,1,3
PY="${PY:-python}"
nice -n 5 $PY inverse_regularized.py 0.1 1 100 20 > ../logs/followup/inverse_regularized_noise0.1_x1.log 2>&1 &
while [ ! -f ../logs/followup/inverse_seeds.done ]; do sleep 5; done      # wait for free cores
nice -n 5 $PY inverse_regularized.py 0.5 1 100 20 > ../logs/followup/inverse_regularized_noise0.5_x1.log 2>&1 &
nice -n 5 $PY inverse_regularized.py 0.5 4 100 20 > ../logs/followup/inverse_regularized_noise0.5_x4.log 2>&1 &
wait
echo done > ../logs/followup/inverse_regularized.done
