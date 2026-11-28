#!/bin/bash
# Inverse check: three seeds of the network trained on a range of void resistances (about 20 minutes).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-python}"
for s in 0 1 2; do
  nice -n 10 $PY train_inverse.py varres $s > ../logs/followup/train_inverse_varres_seed$s.log 2>&1 &
done
wait
echo done > ../logs/followup/inverse_varres.done
