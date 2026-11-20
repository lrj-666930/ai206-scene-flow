#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:?Usage: bash run-table2.sh smoke|full AUTHOR_DATA_ROOT FASTNSF_SOURCE_ROOT}
data=$(realpath -e "${2:?Expected an extracted author dataset root containing val/}")
source=$(realpath -e "${3:?Expected the pinned FastNSF checkout with the Open3D patch}")
case "$mode" in smoke|full) ;; *) exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
python=$(realpath -s -- "$(command -v "${FASTNSF_PYTHON:-python}")")
test -x "$python"
test -f "$source/optimization.py"
runs="${FASTNSF_RUNS:-$PWD/runs}"
mkdir -p -- "$runs"
runs=$(realpath -e -- "$runs")
run=$(mktemp -d "$runs/$mode.XXXXXX")
echo "Run directory: $run"
"$python" - "$data" "$run" "$mode" "$root/test-manifest.csv" <<'PY'
import csv, hashlib, sys
from pathlib import Path
import numpy as np
data, run = map(Path, sys.argv[1:3])
mode = sys.argv[3]
paths = sorted(data.glob("val/*/*.npz"))
if len(paths) != 212:
    raise SystemExit(f"Expected 212 author test samples; found {len(paths)} (verify data provenance separately)")
seen = set()
with (run/"test-manifest.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["sample_id", "sha256", "source_points", "target_points"])
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate data: {path}")
        seen.add(digest)
        with np.load(path, allow_pickle=False) as pack:
            source, target, truth = (pack[key] for key in ("pc1","pc2","flow"))
            if source.shape != truth.shape or any(x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all() for x in (source,target,truth)):
                raise ValueError(f"Invalid input or truth: {path}")
            rel = path.relative_to(data)
            writer.writerow([rel, digest, len(source), len(target)])
with open(sys.argv[4], newline="") as reference, (run/"test-manifest.csv").open(newline="") as actual:
    if list(csv.DictReader(reference)) != list(csv.DictReader(actual)):
        raise SystemExit("The dataset differs from the archived 212-sample benchmark manifest.")
if mode == "smoke":
    for path in paths[:3]:
        dest = run/"input"/path.relative_to(data)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(path)
PY
if [[ $mode == smoke ]]; then
    data="$run/input"
fi
cd "$run"
args=("$python" "$source/optimization.py" --device "${FASTNSF_DEVICE:-cuda:0}" --dataset ArgoverseSceneFlowDataset --dataset_path "$data" --exp_name table2 --batch_size 1 --iters 5000 --use_all_points --model neural_prior --hidden_units 128 --layer_size 8 --lr 0.008 --act_fn relu --earlystopping --early_patience 10 --early_min_delta 0.001 --grid_factor 10 --init_weight)
printf '%q ' "${args[@]}" > command.sh
printf '\n' >> command.sh
{ time -p "${args[@]}" 2>&1 | tee console.log; } 2> wall-time.txt
