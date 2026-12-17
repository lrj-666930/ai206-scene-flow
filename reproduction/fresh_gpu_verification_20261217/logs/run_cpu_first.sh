#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/fresh_verify_20261217
while ! grep -q '^COMPLETE' evidence/download_parallel.log; do sleep 15; done
while kill -0 2042 2>/dev/null; do sleep 15; done
python -m zipfile -t assets/FastNSF_G3_parallel.zip
mkdir -p G3
python -m zipfile -e assets/FastNSF_G3_parallel.zip G3
find G3 -maxdepth 3 -type f | head -30
date -Is
ENTRY=$(find G3 -name one_click.py | head -1)
env_cpu/bin/python "$ENTRY" --current-env --zip "$PWD/assets/demo-data-v2.zip"
date -Is
