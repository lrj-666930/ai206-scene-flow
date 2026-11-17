#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    printf 'Usage: %s ARCHIVE_DIR OPENSCENEFLOW_DIR smoke|full\n' "$0" >&2
    exit 2
fi
artifact="$(cd "$(dirname "$0")/.." && pwd)"
archive="$(realpath -e "$1")"
upstream="$(realpath -e "$2")"
python_bin="${FASTNSF_PYTHON:-python}"
case "$3" in
    smoke) run=smoke; subset=single; expected=smoke-metrics.json ;;
    full) run=full; subset=full; expected=metrics.json ;;
    *) exit 2 ;;
esac
test "$(git -C "$upstream" rev-parse HEAD)" = 72d2672a5dc74023a63849204c76c4d223734ff4
git -C "$upstream" diff --quiet HEAD -- src/dataset.py src/utils/eval_metric.py src/utils/av2_eval.py
test -f "$archive/$run/metrics.json"
test -d "$archive/data/$subset/val"
parent="$(realpath -e "${TMPDIR:-/tmp}")"
case "$parent/" in "$archive/"*) printf 'TMPDIR must be outside the archive.\n' >&2; exit 2 ;; esac
temp="$(mktemp -d "$parent/ai206-fastnsf-eval.XXXXXX")"
printf 'Verification copy: %s\n' "$temp"
mkdir -p "$temp/data/$subset"
cp -a -- "$archive/data/$subset/val" "$temp/data/$subset/"
cp -a -- "$archive/$run" "$temp/run"
export PYTHONPATH="$upstream" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$python_bin" "$artifact/scripts/verify_results.py" "$temp" "$temp/run" "$subset"
cmp -- "$artifact/results/$expected" "$temp/run/metrics.json"
printf 'VERIFIED: recomputed metrics are byte-for-byte identical to %s\n' "$expected"
