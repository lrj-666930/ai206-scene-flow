#!/usr/bin/env bash
set -euo pipefail
P=/root/autodl-tmp/ai206-scene-flow
R="$P/runs/fastnsf"
S="$P/third_party/opensceneflow-fastnsf"
PY="$P/envs/ai206-fastnsf/bin/python"
W="$(cd "$(dirname "$0")" && pwd)"
rev=72d2672a5dc74023a63849204c76c4d223734ff4
test "$(git -C "$S" rev-parse HEAD)" = "$rev"
printf '%s\n' "$rev" > "$W/upstream-commit.txt"
git -C "$S" diff HEAD --exit-code -- . ':(exclude)src/runner.py'
git -C "$S" diff HEAD -- src/runner.py | cmp - "$R/prediction-export.patch"
(cd "$R"; sha256sum -c "$W/input-sha256.txt") > "$W/input-check.log"
cp "$R"/{fastnsf_export.py,prediction-export.patch} "$W/"
cp "$R/full/config.yaml" "$W/archived-config.yaml"
cp "$R/full/command.sh" "$W/archived-command.sh"
cp "$R/full/manifest.csv" "$W/manifest.csv"
head -n 20 "$R/full/pair-events.jsonl" > "$W/archived-first20-events.jsonl"
mkdir "$W/src" "$W/A" "$W/B"
for group in A B; do head -n 1 "$W/manifest.csv" > "$W/$group/manifest.csv"; sed -n '20p' "$W/manifest.csv" >> "$W/$group/manifest.csv"; done
git -C "$S" archive "$rev" | tar -xf - -C "$W/src"
git -C "$W/src" apply "$W/prediction-export.patch"
cp "$W/src/src/runner.py" "$W/runner.before.py"
cp "$W/src/src/models/fastnsf.py" "$W/fastnsf.before.py"
"$PY" -B "$W/patch_sequence.py" "$W/src"
diff -u --label a/src/runner.py --label b/src/runner.py "$W/runner.before.py" "$W/src/src/runner.py" > "$W/diagnostic.patch" || test "$?" = 1
diff -u --label a/src/models/fastnsf.py --label b/src/models/fastnsf.py "$W/fastnsf.before.py" "$W/src/src/models/fastnsf.py" >> "$W/diagnostic.patch" || test "$?" = 1
printf 'Only at pair 19: early_patience A=10, B=50; all other optimization settings shared.\n' > "$W/A-to-B-config.diff"
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$W:$W/src" AI206_FASTNSF_EXPORT_DIR="$W" AI206_SEQUENCE_DIR="$W"
cd "$W/src"
args=("$PY" -u eval.py model=fastnsf "dataset_path=$R/data/full" data_mode=val num_frames=2
      leaderboard_version=1 checkpoint=null supervised_flag=false wandb_mode=disabled
      +num_workers=0 "hydra.run.dir=$W/hydra")
{
    printf 'cd %q\n' "$PWD"
    printf 'export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
    printf 'export PYTHONPATH=%q AI206_FASTNSF_EXPORT_DIR=%q AI206_SEQUENCE_DIR=%q\n' "$PYTHONPATH" "$W" "$W"
    printf '%q ' "${args[@]}"
    printf '\n'
} > "$W/command.sh"
"$PY" -c 'import sys, torch, importlib.metadata as m; print(sys.version); print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),m.version("FastGeodis"))' > "$W/environment.txt"
"${args[@]}" --cfg job --resolve > "$W/config.yaml" 2> "$W/config.stderr.log"
diff -u "$W/archived-config.yaml" "$W/config.yaml" > "$W/archive-config.diff"
TIMEFORMAT='%3R'
{ time "${args[@]}" > "$W/console.log" 2>&1; } 2> "$W/sequence-wall-seconds.txt"
"$PY" -B - "$W" <<'PYTHON'
import csv, json, sys
from pathlib import Path
work=Path(sys.argv[1])
with (work/"manifest.csv").open() as stream:
    manifest=list(csv.DictReader(stream))
assert len(manifest)==31
old=[json.loads(line) for line in (work/"archived-first20-events.jsonl").read_text().splitlines()]
new=[json.loads(line) for line in (work/"pair-events.jsonl").read_text().splitlines()]
assert len(new)==19
for observed, prior, expected in zip(new, old, manifest):
    assert observed["status"]==prior["status"]=="ok"
    assert all(observed[key]==prior[key]==value for key,value in expected.items())
print("Verified actual sequence: first 19 successful events match archived order.")
PYTHON
"$PY" -B "$W/score_vehicle81.py" "$R" "$W" > "$W/metrics.json"
sha256sum "$W/fork-state.pt" > "$W/fork-state.sha256"
cat "$W/metrics.json"
