#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for bin in python3.12 curl nvcc g++; do command -v "$bin" || { echo "Missing $bin"; exit 1; }; done
unset PYTHONPATH
python3.12 -m venv .gpu
python3.12 -m venv .data
.gpu/bin/python -m pip install -r requirements.txt
.gpu/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.gpu/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'
.gpu/bin/python -m pip install FastGeodis==1.0.5 --no-build-isolation --no-deps
.data/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.data/bin/python -m pip install numpy==1.26.4 scipy==1.15.3 pandas==2.2.3 pyarrow==17.0.0 opencv-python==4.11.0.86 h5py==3.16.0 numba==0.61.2 matplotlib==3.10.5 rich tabulate fire tqdm pyproj av joblib click
.data/bin/python -m pip install --no-deps av2==0.2.1
.data/bin/python -c 'import dataprocess.extract_av2,src.utils.eval_metric'
.gpu/bin/python -c 'import FastGeodis,torch,sklearn;print("GPU dependencies ready")'
.gpu/bin/python reproduce.py verify
