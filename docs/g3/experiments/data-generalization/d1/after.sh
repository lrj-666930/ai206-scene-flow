#!/usr/bin/env bash
set -euo pipefail
exec 8>after.lock
flock -n 8
while ! grep -q '^BATCH_OK' batch4.log; do
 if grep -q 'Traceback' batch4.log; then exit 1; fi
 sleep 10
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=../fastnsf_adaptive/code ./py -Bu fit.py >> fit.log 2>&1
./py -Bu benchmark.py >> benchmark.log 2>&1
PYTHONPATH=scoring:lazy:jit:deps:tab:vision:extra:fix:../fastnsf_adaptive/code ./py -B rescore.py >> rescore.log 2>&1
echo SCORED
