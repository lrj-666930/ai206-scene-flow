#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:?usage: run.sh DATA_DIRECTORY RESULTS_DIRECTORY}"
OUT="${2:?results directory required}"
mkdir -p "$OUT/logs"
if [ -n "${DT_CACHE_SOURCE:-}" ]; then
  python - "$DT_CACHE_SOURCE" "$OUT/dt_cache" <<'PY'
import os,sys
from pathlib import Path
source,dest=map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
for p in source.glob('*.pt'):
    target=dest/p.name
    if not target.exists():os.link(p,target)
PY
fi
python -u "$HERE/experiment.py" --stage inspect --data "$DATA" --split "$HERE/split_original.json" --out "$OUT" 2>&1 | tee "$OUT/logs/inspect.log"
for STAGE in smoke audit validate references evaluate diagnose; do
  python -u "$HERE/experiment.py" --stage "$STAGE" --out "$OUT" 2>&1 | tee "$OUT/logs/$STAGE.log"
done
python -u "$HERE/posthoc_cases.py" --out "$OUT" 2>&1 | tee "$OUT/logs/posthoc_cases.log"
python -u "$HERE/replay_cases.py" --out "$OUT" 2>&1 | tee "$OUT/logs/replay_cases.log"
if [ -n "${REPORT_FONT:-}" ]; then
  python -u "$HERE/make_report.py" --out "$OUT" --font "$REPORT_FONT" --data "$DATA" 2>&1 | tee "$OUT/logs/report.log"
else
  echo 'Measurements complete. Generate the Chinese report on an analysis machine with make_report.py --font PATH.'
fi
