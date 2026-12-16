#!/usr/bin/env bash
set -euo pipefail
# Run in an empty directory. Keep this directory separate from the published CSV.
H="$(cd "$(dirname "$0")" && pwd)"
F="$(realpath "$1")"
S="$(realpath "$2")"
OLD="$(realpath "$3")"
PY312="$(realpath "$4")"
test ! -e results && test ! -e data || exit 2
cp -R "$F/graph_controls/code" .
cp "$F/check_cpu.py" "$F/arrays.py" "$F/source/E_mlp.pkl" .
cp "$H"/{prepare_hold.py,bench.py,score.py} .
export PYTHONPATH="$S" PYTHONDONTWRITEBYTECODE=1
"$PY312" "$H/export.py" E_mlp.pkl frozen.npz
mkdir -p masks
curl -fsSL --retry 4 https://argoverse.s3.us-east-1.amazonaws.com/tasks/3d_scene_flow/zips/val-masks.zip -o masks/val-masks.zip
echo 'ad1aaaa1d501a91c0752e4c93d2ca8bbcf021863632e465a126a97f86a27eb95  masks/val-masks.zip' | sha256sum -c -
python -u prepare_hold.py .
cmp pairs.json "$H/pairs.json"
python - "$H" <<'PY'
import json,sys,hashlib,pathlib
for f,d in json.load(open(sys.argv[1]+'/freeze.json'))['files'].items():
    if not f.startswith('data/'):
        assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()==d,f
PY
export PYTHONPATH="$PWD/code:$S"
python -u bench.py "$OLD" | tee warm.log
python -u bench.py | tee run.log
python score.py . "$S"
"$PY312" "$H/audit.py" . E_mlp.pkl
"$PY312" "$H/plot.py" results

