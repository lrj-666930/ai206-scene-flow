#!/usr/bin/env bash
set -eu
DATA=${1:?Pass prepared H5 directory}
RESULTS=${2:?Pass output directory containing frozen split.json and inventory.json}
python -u adaptive.py --data "$DATA" --out "$RESULTS" --stage pilot --cap 500 --seeds 42069 42070
python -u adaptive.py --data "$DATA" --out "$RESULTS" --stage trajectories --cap 500 --seeds 42069 42070
python -u adaptive.py --data "$DATA" --out "$RESULTS" --stage train
python -u adaptive.py --data "$DATA" --out "$RESULTS" --stage evaluate --cap 500 --seeds 42069 42070 --sweep
python verify.py "$RESULTS"
