cd /root/autodl-tmp/ai206-scene-flow/runs/av2-cross-scene.ifNzea/src
export CUDA_VISIBLE_DEVICES=0
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONPATH=/root/autodl-tmp/ai206-scene-flow/runs/av2-cross-scene.ifNzea:/root/autodl-tmp/ai206-scene-flow/runs/av2-cross-scene.ifNzea/src
export AI206_FASTNSF_EXPORT_DIR=/root/autodl-tmp/ai206-scene-flow/runs/av2-cross-scene.ifNzea/full
export AI206_SEQUENCE_DIR=/root/autodl-tmp/ai206-scene-flow/runs/av2-cross-scene.ifNzea/full
export AI206_LIMIT=15
/root/autodl-tmp/ai206-scene-flow/envs/ai206-fastnsf/bin/python -u eval.py model=fastnsf dataset_path=/root/autodl-tmp/ai206-scene-flow/runs/av2-cross-scene.ifNzea/data data_mode=val num_frames=2 leaderboard_version=1 checkpoint=null supervised_flag=false wandb_mode=disabled +num_workers=0 hydra.run.dir=/root/autodl-tmp/ai206-scene-flow/runs/av2-cross-scene.ifNzea/full/hydra
