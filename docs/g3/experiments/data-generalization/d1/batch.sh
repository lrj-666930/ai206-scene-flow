#!/usr/bin/env bash
set -euo pipefail
exec 9>batch.lock
flock -n 9
for item in 6:76038978 4:4f363f6a 5:63f32613 3:3ea6b5a0 7:86519a39 9:a88da814 13:ec02cf7e; do
  v=${item%:*}
  p=${item#*:}
  df -B1 .
  if ! compgen -G "raw/$p*/pairs.json" >/dev/null; then ./py -B extract.py "$v"; fi
  if ! compgen -G "raw/$p*/verified.json" >/dev/null; then PYTHONPATH=lazy:jit:deps:tab:vision:extra:fix:../fastnsf_adaptive/code ./py -B prepare.py "$p"; fi
done
PYTHONPATH=../fastnsf_adaptive/code ./py -B trajectory.py 00a6ffc1 76038978 4f363f6a 63f32613 3ea6b5a0 86519a39 a88da814 ec02cf7e
echo BATCH_OK
