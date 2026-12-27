#!/bin/bash
set -eu
exec 9>proceed.lock
flock -n 9
d=../g3-d1-v1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$d:$d/scoring:$d/lazy:$d/jit:$d/deps:$d/tab:$d/vision:$d/extra:$d/fix:../fastnsf_adaptive/code
while ! grep -q COLLECT_OK collect.log || ! grep -q GATE_OK val.log; do
    if tail -n 10 val.log collect.log | grep -q Traceback; then exit 1; fi
    sleep 15
done
$d/py -Bu test_rewards.py
$d/py -Bu fit.py
$d/py -Bu calibrate.py
PYTHONPATH=../fastnsf_adaptive/code $d/py -Bu benchmark.py
echo TEST_OK
