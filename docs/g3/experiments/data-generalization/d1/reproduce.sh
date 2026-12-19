#!/usr/bin/env bash
# Execute from a dedicated D1 working directory. Use the paths in README.md.
set -euo pipefail
exec 7>replay.lock
flock -n 7
export PYTHONPATH=jit:deps:tab:vision:extra:fix:scoring:../fastnsf_adaptive/code
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for item in 0:00a6ffc1 6:76038978 4:4f363f6a 5:63f32613 3:3ea6b5a0 7:86519a39 9:a88da814 13:ec02cf7e; do
  v=${item%:*}
  p=${item#*:}
  if ! compgen -G "raw/$p*/verified.json" >/dev/null; then
    case "$v" in
      5|7|9|13) ./py -B all_pairs.py "$v"; ./py -B screen.py "$p" ;;
      *) ./py -B extract.py "$v"; ./py -B prepare.py "$p" ;;
    esac
  fi
  if [[ "$p" == 00a6ffc1 && ! -f new/$p/complete.json ]]; then
    PILOT=1 PYTHONPATH=../fastnsf_adaptive/code ./py -B trajectory.py "$p"
  fi
done
PYTHONPATH=../fastnsf_adaptive/code ./py -Bu trajectory.py 00a6ffc1 76038978 4f363f6a 63f32613 3ea6b5a0 86519a39 a88da814 ec02cf7e | tee -a batch4.log
PYTHONPATH=../fastnsf_adaptive/code ./py -Bu fit.py | tee -a fit.log
./py -B held.py
./py -B test_inputs.py
PYTHONPATH= ./py -Bu benchmark.py | tee -a benchmark.log
./py -B rescore.py
./py -B verify.py
./py -B plot.py
