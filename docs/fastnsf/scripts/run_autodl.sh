#!/usr/bin/env bash
set -eo pipefail
project=/root/autodl-tmp/ai206-scene-flow
src="$project/third_party/opensceneflow-fastnsf"
records="$(cd "$(dirname "$0")" && pwd)"
prefix="$project/envs/ai206-fastnsf"
set_name="$1"
out="$(realpath -m "$2")"
case "$set_name" in single|full) ;; *) exit 2 ;; esac
test "$(git -C "$src" rev-parse HEAD)" = 72d2672a5dc74023a63849204c76c4d223734ff4
git -C "$src" diff -- src/runner.py | cmp - "$records/prediction-export.patch"
test -f "$records/data/$set_name/val/index_eval.pkl"
mkdir "$out"
trap 'status=$?; printf "%s\n" "$status" >"$out/exit-code.txt"' EXIT
if [ "$set_name" = single ]; then
    head -n 2 "$records/manifest.csv" >"$out/manifest.csv"
else
    cp -- "$records/manifest.csv" "$out/manifest.csv"
fi
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$prefix"
export CUDA_VISIBLE_DEVICES=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$records:$src"
export AI206_FASTNSF_EXPORT_DIR="$out"
cd "$src"
args=(model=fastnsf "dataset_path=$records/data/$set_name" data_mode=val
      num_frames=2 leaderboard_version=1 checkpoint=null supervised_flag=false
      wandb_mode=disabled +num_workers=0 "hydra.run.dir=$out/hydra")
{
    printf 'cd %q\n' "$src"
    printf 'source /root/miniconda3/etc/profile.d/conda.sh\nconda activate %q\n' "$prefix"
    printf 'export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
    printf 'export PYTHONPATH=%q AI206_FASTNSF_EXPORT_DIR=%q\n' "$PYTHONPATH" "$AI206_FASTNSF_EXPORT_DIR"
    printf '%q ' python -u eval.py "${args[@]}"
    printf '\n'
} >"$out/command.sh"
python -u eval.py "${args[@]}" --cfg job --resolve >"$out/config.yaml" 2>"$out/config.stderr.log"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$out/gpu.csv"
TIMEFORMAT='wall_seconds=%3R'
{ time python -u eval.py "${args[@]}" >"$out/console.log" 2>&1; } 2>"$out/wall-time.txt"
