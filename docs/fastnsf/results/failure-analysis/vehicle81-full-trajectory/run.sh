#!/usr/bin/env bash
set -euo pipefail
p=/root/autodl-tmp/ai206-scene-flow
ref="$p/runs/vehicle81-diagnostics/sequence.KpYNxP"
orig="$p/third_party/opensceneflow-fastnsf"
rev=72d2672a5dc74023a63849204c76c4d223734ff4
w=$(cd "$(dirname "$0")" && pwd)
cd "$w"
cp "$ref"/{diagnostic.patch,prediction-export.patch,trace_vehicle81.py,config.yaml} .
mkdir src
git -C "$orig" archive "$rev" | tar -xf - -C src
git -C src apply "$w/prediction-export.patch"
git -C src apply "$w/diagnostic.patch"
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$w:$w/src"
py="$p/envs/ai206-fastnsf/bin/python"
printf 'cd %q\nexport CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\nexport PYTHONPATH=%q\n%q -u %q %q\n' "$w" "$PYTHONPATH" "$py" "$w/replay.py" "$w" > command.sh
nvidia-smi > gpu.txt
grep -q V100 gpu.txt
sha256sum -c <<EOF
cb213cff169953c88bf55f62057fb9669fad90de41512eee56faa0e2cf5faf3d  $ref/fork-state.pt
EOF
"$py" -B patch_loop.py "$w/src/src/models/fastnsf.py"

"$py" -u "$w/replay.py" "$w" 2>&1 | tee console.log
