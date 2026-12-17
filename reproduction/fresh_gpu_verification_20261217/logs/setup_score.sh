#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/fresh_verify_20261217
conda create -y -p "$PWD/env_score" python=3.12
env_score/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
env_score/bin/python -m pip install numpy==1.26.4 h5py==3.16.0 av2==0.2.1 pandas==2.2.3 scipy==1.15.3 pyarrow==17.0.0 tabulate==0.10.0 rich==15.0.0 opencv-python==4.11.0.86
