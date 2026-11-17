#!/usr/bin/env bash
set -Ee -o pipefail
cd /raid5/qiaozm/OpenSceneFlow-main
source ./activate_seflow.sh
trap 'echo "FAILED at line $LINENO" > DEMO_STATUS.txt' ERR
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2>=4000 {if($2>max){max=$2;idx=$1}} END {if(max>0)print idx}')
if [ -z "$GPU" ]; then echo "Need a GPU with at least 4 GB free" > DEMO_STATUS.txt; exit 2; fi
echo "RUNNING on GPU $GPU" > DEMO_STATUS.txt
export CUDA_VISIBLE_DEVICES="$GPU"
python eval.py checkpoint="$PWD/checkpoints/seflow_best.ckpt" dataset_path="$PWD/data/demo/preprocess_v2/sensor" data_mode=val supervised_flag=False wandb_mode=disabled
echo "SUCCESS: official demo evaluation completed" > DEMO_STATUS.txt
