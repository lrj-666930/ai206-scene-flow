#!/usr/bin/env bash
set -euo pipefail
# Set G3_DIR and DEMO_ZIP to your own downloaded, hash-verified inputs.
: "${G3_DIR:?directory containing one_click.py}"
: "${DEMO_ZIP:?fixed official demo-data-v2.zip}"
PYTHON="${PYTHON:-python}"
case "${1:-cpu}" in
 cpu) "$PYTHON" "$G3_DIR/one_click.py" --current-env --zip "$DEMO_ZIP" --runtime "${RUNTIME:-$PWD/runtime_cpu}" ;;
 gpu) "$PYTHON" "$G3_DIR/one_click.py" --gpu --zip "$DEMO_ZIP" --runtime "${RUNTIME:-$PWD/runtime_gpu}" ;;
 *) echo 'Use cpu or gpu; see README for installation and held-out commands.' >&2; exit 2 ;;
esac
