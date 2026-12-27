#!/usr/bin/env bash
set -eu
pids=()
for item in 7:86519a39 9:a88da814 13:ec02cf7e; do
  v=${item%:*}
  p=${item#*:}
  if compgen -G "raw/$p*/verified.json" >/dev/null; then continue; fi
  (
    if ! compgen -G "raw/$p*/all.json" >/dev/null; then ./py -B all_pairs.py "$v"; fi
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=lazy:jit:deps:tab:vision:extra:fix:../fastnsf_adaptive/code ./py -B screen.py "$p"
  ) >> "$p.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
bash batch.sh
