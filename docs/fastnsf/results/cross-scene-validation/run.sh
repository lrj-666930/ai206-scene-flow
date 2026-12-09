#!/usr/bin/env bash
set -euo pipefail
P=/root/autodl-tmp/ai206-scene-flow
R="$P/runs/fastnsf"
S="$P/third_party/opensceneflow-fastnsf"
PY="$P/envs/ai206-fastnsf/bin/python"
W=$(cd "$(dirname "$0")" && pwd)
cd "$W"
sha256sum --strict -c frozen.sha256 > frozen-check.log
rev=72d2672a5dc74023a63849204c76c4d223734ff4
test "$(git -C "$S" rev-parse HEAD)" = "$rev"
git -C "$S" diff HEAD -- src/runner.py | cmp - "$R/prediction-export.patch"
mkdir src
git -C "$S" archive "$rev" | tar -xf - -C src
git -C src apply "$R/prediction-export.patch"
cp "$R/fastnsf_export.py" .
"$PY" -B patch_sweep.py "$W/src"
"$PY" -B patch_trial.py "$W/src"
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$W:$W/src"
nvidia-smi > gpu.txt
cd src
for phase in full; do
    out="$W/$phase"
    mkdir -p "$out"/{states,p10/traces,p50/traces}
    cp "$W/manifest.csv" "$out/"
    for group in p10 p50; do cp "$W/manifest.csv" "$out/$group/"; done
    export AI206_FASTNSF_EXPORT_DIR="$out" AI206_SEQUENCE_DIR="$out" AI206_LIMIT=15
    args=("$PY" -u eval.py model=fastnsf "dataset_path=$W/data" data_mode=val num_frames=2 leaderboard_version=1
          checkpoint=null supervised_flag=false wandb_mode=disabled +num_workers=0 "hydra.run.dir=$out/hydra")
    {
        printf 'cd %q\n' "$PWD"
        for name in CUDA_VISIBLE_DEVICES PYTHONNOUSERSITE PYTHONDONTWRITEBYTECODE OMP_NUM_THREADS OPENBLAS_NUM_THREADS PYTHONPATH AI206_FASTNSF_EXPORT_DIR AI206_SEQUENCE_DIR AI206_LIMIT; do
            printf 'export %s=%q\n' "$name" "${!name}"
        done
        printf '%q ' "${args[@]}"
        printf '\n'
    } > "$out/command.sh"
    "${args[@]}" --cfg job --resolve > "$out/config.yaml" 2> "$out/config.stderr.log"
    grep -q '    early_patience: 10' "$out/config.yaml"
    grep -q '    itr_num: 5000' "$out/config.yaml"
    grep -q '    min_delta: 5.0e-05' "$out/config.yaml"
    echo "Running $phase"
    "${args[@]}" > "$out/console.log" 2>&1
    "$PY" -B "$W/score.py" "$W" "$out" "$AI206_LIMIT"
done
