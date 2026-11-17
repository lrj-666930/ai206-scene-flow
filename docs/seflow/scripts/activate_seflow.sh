#!/usr/bin/env bash
source /raid5/qiaozm/miniconda3/etc/profile.d/conda.sh
conda activate opensf
export PATH=/opt/rh/devtoolset-7/root/usr/bin:/raid5/qiaozm/miniconda3/envs/opensf/bin:$PATH
export CC=/opt/rh/devtoolset-7/root/usr/bin/gcc
export CXX=/opt/rh/devtoolset-7/root/usr/bin/g++
export CUDA_HOME=/raid5/qiaozm/miniconda3/envs/opensf
export CPATH=/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/curand/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/cuda_runtime/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/nccl/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/cudnn/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/cusolver/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/cufft/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/cuda_nvrtc/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/nvtx/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/cusparse/include:/raid5/qiaozm/miniconda3/envs/opensf/lib/python3.8/site-packages/nvidia/cublas/include:"${CPATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST=7.5
export WANDB_MODE=disabled

export LD_LIBRARY_PATH=/raid5/qiaozm/seflow-nvrtc116/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=/raid5/qiaozm/seflow-nvrtc116/lib/libnvrtc.so.11.2
