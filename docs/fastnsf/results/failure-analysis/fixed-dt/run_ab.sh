#!/usr/bin/env bash
set -euo pipefail
P=/root/autodl-tmp/ai206-scene-flow
R="$P/runs/fastnsf"
S="$P/third_party/opensceneflow-fastnsf"
PY="$P/envs/ai206-fastnsf/bin/python"
W="$(cd "$(dirname "$0")" && pwd)"
GIT_REV=72d2672a5dc74023a63849204c76c4d223734ff4
SCENE=25e5c600-36fe-3245-9cc0-40ef91620c22
T0=315966113460081000
T1=315966113560278000
test "$(git -C "$S" rev-parse HEAD)" = "$GIT_REV"
git -C "$S" diff HEAD --exit-code -- . ':(exclude)src/runner.py'
git -C "$S" diff HEAD -- src/runner.py | cmp - "$R/prediction-export.patch"
(
    cd "$R"
    sha256sum --strict -c "$W/input-sha256.txt"
) > "$W/input-validation.log"
printf '%s\n' "$GIT_REV" > "$W/upstream-commit.txt"
hostname > "$W/host.txt"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > "$W/gpu.csv"
cp "$R/full/config.yaml" "$W/archived-config.yaml"
cp "$R/full/command.sh" "$W/archived-command.sh"
cp "$R/prediction-export.patch" "$W/prediction-export.patch"
cp "$R/fastnsf_export.py" "$W/fastnsf_export.py"
mkdir "$W/src"
git -C "$S" archive "$GIT_REV" | tar -xf - -C "$W/src"
git -C "$W/src" apply "$W/prediction-export.patch"
cp "$W/src/src/models/fastnsf.py" "$W/fastnsf.before.py"
cp "$W/src/src/runner.py" "$W/runner.before.py"
"$PY" -B "$W/instrument.py" "$W/src"
diff -u --label a/src/models/fastnsf.py --label b/src/models/fastnsf.py "$W/fastnsf.before.py" "$W/src/src/models/fastnsf.py" > "$W/diagnostic.patch" || test "$?" = 1
diff -u --label a/src/runner.py --label b/src/runner.py "$W/runner.before.py" "$W/src/src/runner.py" >> "$W/diagnostic.patch" || test "$?" = 1
mkdir -p "$W/data/val"
ln -s "$R/data/full/val/$SCENE.h5" "$W/data/val/"
cp "$R/data/full/val/index_total.pkl" "$W/data/val/"
"$PY" -B - "$R/data/full/val" "$W/data/val" "$SCENE" "$T0" "$T1" <<'PYTHON'
import pickle
import sys
from pathlib import Path
old, new = map(Path, sys.argv[1:3])
scene, first, second = sys.argv[3:]
with (old / "index_total.pkl").open("rb") as stream:
    timeline = [(str(s), str(t)) for s, t in pickle.load(stream)]
assert timeline[timeline.index((scene, first)) + 1] == (scene, second)
with (old / "index_eval.pkl").open("rb") as stream:
    rows = [row for row in pickle.load(stream) if tuple(map(str, row)) == (scene, first)]
assert len(rows) == 1
with (new / "index_eval.pkl").open("xb") as stream:
    pickle.dump(rows, stream)
PYTHON
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$W:$W/src"
cd "$W/src"
"$PY" -c 'import sys,torch,importlib.metadata as m; print(sys.version); print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name()); print(m.version("FastGeodis"))' > "$W/environment.txt"

run_group() {
    local label="$1"
    shift
    local out="$W/$label"
    mkdir "$out"
    printf 'scene_id,timestamp0,timestamp1\n%s,%s,%s\n' "$SCENE" "$T0" "$T1" > "$out/manifest.csv"
    export AI206_FASTNSF_EXPORT_DIR="$out"
    local -a args=("$PY" -u eval.py model=fastnsf "dataset_path=$W/data" data_mode=val
        num_frames=2 leaderboard_version=1 checkpoint=null supervised_flag=false
        wandb_mode=disabled +num_workers=0 "hydra.run.dir=$out/hydra" "$@")
    {
        printf 'cd %q\n' "$PWD"
        printf 'export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
        printf 'export PYTHONPATH=%q AI206_FASTNSF_EXPORT_DIR=%q\n' "$PYTHONPATH" "$out"
        if [[ -n "${AI206_V81_LOCK_DT:-}" ]]; then
            printf 'export AI206_V81_LOCK_DT=%q\n' "$AI206_V81_LOCK_DT"
        fi
        printf '%q ' "${args[@]}"
        printf '\n'
    } > "$out/command.sh"
    "${args[@]}" --cfg job --resolve > "$out/config.yaml" 2> "$out/config.stderr.log"
    if [[ "$label" == A ]]; then
        diff -u "$W/archived-config.yaml" "$out/config.yaml" > "$W/archive-to-A-config.diff" || test "$?" = 1
        grep -E '^[+-][^+-]' "$W/archive-to-A-config.diff" | grep -vE '^[+-]dataset_path:' > "$W/A-unexpected-config-changes.txt" || true
        test ! -s "$W/A-unexpected-config-changes.txt"
    else
        diff -u "$W/A/config.yaml" "$out/config.yaml" > "$W/A-to-B-config.diff" || test "$?" = 1
        test "$(grep -E '^[+-][^+-]' "$W/A-to-B-config.diff")" = $'-    early_patience: 10\n+    early_patience: 50'
    fi
    echo "Running $label"
    local TIMEFORMAT='%3R'
    { time "${args[@]}" > "$out/console.log" 2>&1; } 2> "$out/wall-seconds.txt"
    "$PY" -B "$W/score_vehicle81.py" "$R" "$W" | tee "$W/metrics-$label.json"
}

run_group A
if "$PY" -B -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["stop_reason"] != "early_stopping")' "$W/A/optimization.json"; then
    run_group B model.target.early_patience=50
else
    echo "B skipped because A did not trigger finite-loss early stopping."
fi
