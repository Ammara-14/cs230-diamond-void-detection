#!/bin/bash
# Inverse check, three more seeds of the all-conditions network (about 20 minutes, one core each).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-python}"
for s in 1 2 3; do
  nice -n 10 $PY train_inverse.py mixed $s > ../logs/followup/train_inverse_mixed_seed$s.log 2>&1 &
done
wait
echo done > ../logs/followup/inverse_seeds.done
