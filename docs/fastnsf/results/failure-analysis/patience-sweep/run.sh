#!/usr/bin/env bash
set -euo pipefail
P=/root/autodl-tmp/ai206-scene-flow
R="$P/runs/fastnsf"
S="$P/third_party/opensceneflow-fastnsf"
PY="$P/envs/ai206-fastnsf/bin/python"
W=$(cd "$(dirname "$0")" && pwd)
rev=72d2672a5dc74023a63849204c76c4d223734ff4
test "$(git -C "$S" rev-parse HEAD)" = "$rev"
git -C "$S" diff HEAD --exit-code -- . ':(exclude)src/runner.py'
git -C "$S" diff HEAD -- src/runner.py | cmp - "$R/prediction-export.patch"
(cd "$R"; sha256sum -c "$W/input-sha256.txt") > "$W/input-check.log"
printf '%s\n' "$rev" > "$W/upstream-commit.txt"
nvidia-smi > "$W/gpu.txt"
cp "$R"/{fastnsf_export.py,prediction-export.patch} "$W/"
cp "$R/full/config.yaml" "$W/archived-config.yaml"
cp "$R/full/command.sh" "$W/archived-command.sh"
cp "$R/full/pair-events.jsonl" "$W/archived-events.jsonl"
cp "$R/full/manifest.csv" "$W/manifest.csv"
mkdir "$W/src"
git -C "$S" archive "$rev" | tar -xf - -C "$W/src"
git -C "$W/src" apply "$W/prediction-export.patch"
cp "$W/src/src/runner.py" "$W/runner.before.py"
cp "$W/src/src/models/fastnsf.py" "$W/fastnsf.before.py"
"$PY" -B "$W/patch_sweep.py" "$W/src"
diff -u --label a/src/runner.py --label b/src/runner.py "$W/runner.before.py" "$W/src/src/runner.py" > "$W/diagnostic.patch" || test "$?" = 1
diff -u --label a/src/models/fastnsf.py --label b/src/models/fastnsf.py "$W/fastnsf.before.py" "$W/src/src/models/fastnsf.py" >> "$W/diagnostic.patch" || test "$?" = 1
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$W:$W/src"
cd "$W/src"
for phase in smoke full; do
    out="$W/$phase"
    mkdir -p "$out/states"
    cp "$W/manifest.csv" "$out/"
    for p in 5 10 20 30 50 60 70; do
        mkdir -p "$out/p$p/traces"
        cp "$W/manifest.csv" "$out/p$p/"
    done
    export AI206_FASTNSF_EXPORT_DIR="$out" AI206_SEQUENCE_DIR="$out" AI206_LIMIT=31
    if [[ "$phase" == smoke ]]; then export AI206_LIMIT=2; fi
    args=("$PY" -u eval.py model=fastnsf "dataset_path=$R/data/full" data_mode=val num_frames=2 leaderboard_version=1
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
    diff -u "$W/archived-config.yaml" "$out/config.yaml"
    echo "Running $phase"
    TIMEFORMAT='%3R'
    { time "${args[@]}" > "$out/console.log" 2>&1; } 2> "$out/wall-seconds.txt"
    "$PY" "$W/summarize.py" "$R" "$out" "$AI206_LIMIT"
done
