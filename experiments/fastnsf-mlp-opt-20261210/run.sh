#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
HERE="$(cd "$(dirname "$0")" && pwd)"
SOURCE="${1:-/root/autodl-tmp/fastnsf_adaptive/results}"
RESULTS="${2:-/root/autodl-tmp/fastnsf_mlp_opt/results}"
python -u "$HERE/mlp_opt.py" --source "$SOURCE" --out "$RESULTS" --stage all --repeats 2
