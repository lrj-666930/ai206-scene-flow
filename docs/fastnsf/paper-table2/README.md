# FastNSF 原论文表 2 复现

复现目标是 **ICCV 2023《Fast Neural Scene Flow》表 2 的 Argoverse 全点云 Ours 行**。使用作者发布的第一代 Argoverse 场景流测试数据，在 Tesla V100-PCIE-32GB 上完成 **212/212** 个样本，覆盖 **100%**。0 个失败指全部样本均完成程序运行并产出有限指标。此实验与 [AV2 demo 31 对实验](../README.md) 分开记录。[原论文表 2](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Fast_Neural_Scene_Flow_ICCV_2023_paper.pdf)

| 指标 | 论文全点云 Ours | V100 实测 | 差值（实测减论文） |
| --- | ---: | ---: | ---: |
| EPE ↓ | 0.071 m | 0.069780 m | −0.001220 m |
| Acc5 ↑ | 80.05% | 81.0544% | +1.0044 个百分点 |
| Acc10 ↑ | 90.71% | 90.8606% | +0.1506 个百分点 |
| 平均角度误差 ↓ | 0.289 rad | 0.282129 rad | −0.006871 rad |

[机器可读汇总](summary.json) · [逐样本指标](per-sample.csv) · [测试清单与 SHA-256](test-manifest.csv) · [作者程序日志](checkpoints/table2/run.log) · [完整控制台输出](console.log)

作者评价器对每个样本的全部源点评分，再对样本等权平均。EPE 是预测和真值位移的三维 L2 误差均值。Acc5 使用绝对误差小于 0.05 m 或相对误差小于 5%，Acc10 使用 0.10 m 或 10%。角度误差为预测与真值流方向夹角的均值，单位 rad，保留作者对零范数的处理。CSV 中的 Acc5 和 Acc10 为 0–1 小数，表中已乘以 100。脚本以作者相同的均值口径汇总。[评价实现](https://github.com/Lilac-Lee/FastNSF/blob/386ab3862be22a09542570abc7032e46fcea0802/optimization.py)

| 耗时来源 | 显卡 | 时间 | 计时范围 |
| --- | --- | ---: | --- |
| 论文表 2 | RTX 3090 Ti | 0.51 s/样本 | 论文报告的总时间 |
| 本次作者程序 `solver_timer` | V100-PCIE-32GB | 1.627 s/样本 | `solver` 内墙钟，含预计算、逐样本优化与其中的评价 |
| 本次整轮墙钟 | V100-PCIE-32GB | 353.45 s | 从启动评估进程到结束，含导入、加载、优化、评价与日志，数据 SHA-256 预检在计时前 |

显卡和计时范围有差异，分别报告。[本次墙钟原始记录](wall-time.txt)

## 数据和样本身份

从 [作者发布的 Argoverse 归档](https://drive.google.com/file/d/1qyTaLz1_CTF3IB1gr3XpIiIDh6klQOA4/view) 下载 `argoverse.zip` 并解压至含 `val/` 的目录。FastNSF 和 NSFP 的 README 指向同一归档。这 212 个测试样本来自 18 个场景，加载路径是 `val/<scene>/<timestamp0>_<timestamp1>.npz`。Argoverse 场景流标签源于第一代 Tracking v1.1 的位姿与三维目标轨迹。发布数据已做去地面等预处理；全点云表示使用每份已预处理 NPZ 的全部点。[作者数据说明](https://github.com/Lilac-Lee/FastNSF#dataset) · [原场景流数据说明](https://arxiv.org/pdf/2011.00320)

本地 ZIP SHA-256 为 `8bd0759fbf1847df729bdfb464b8aac58e1f0b41543b598f5683cc5380c445c5`。核对了 ZIP 内、Windows 解压目录和上传到 AutoDL 后的全部 212 个 NPZ 的逐文件 SHA-256。每个样本的 `pc1`、`pc2` 和 `flow` 均为非空有限的 N×3 数组，`flow` 与 `pc1` 形状一致；文件哈希无重复。本次没有取得作者独立发布的哈希或逐样本清单用于外部交叉验证。[归档复核记录](fastnsf-table2-archive-audit.json) · [上传后校验日志](upload-sha256-check.log)

## 在自己的 Linux CUDA 主机重跑

需要 Bash、Git、GNU coreutils、64 位 Python 3.8、支持 CUDA 11.8 的驱动及 CUDA 11.8 工具链和 C++ 编译器。本次使用 Python 3.8.10、PyTorch 2.0.0+cu118、NVCC 11.8、FastGeodis 1.0.4、NumPy 1.24.2、pandas 2.0.3、Matplotlib 3.7.1。[原环境版本快照](pip-freeze.txt)用于审计，里面的本机构建路径仅用于记录；下面是无界面运行的安装命令。

```bash
# 将下列路径换成自己的绝对路径
REPO=/path/to/ai206-scene-flow
WORK=/path/to/fastnsf-table2-work
DATA=/path/to/extracted/argoverse    # 其下直接包含 val/
PY38=/path/to/python3.8
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
B="$REPO/docs/fastnsf/paper-table2"
mkdir -p "$WORK"
git clone https://github.com/Lilac-Lee/FastNSF.git "$WORK/FastNSF"
SRC="$WORK/FastNSF"
git -C "$SRC" checkout --detach 386ab3862be22a09542570abc7032e46fcea0802
git -C "$SRC" apply --check "$B/headless-open3d.patch"
git -C "$SRC" apply "$B/headless-open3d.patch"
"$PY38" -m venv "$WORK/env"
export FASTNSF_PYTHON="$WORK/env/bin/python"
"$FASTNSF_PYTHON" -m pip install 'torch==2.0.0+cu118' --index-url https://download.pytorch.org/whl/cu118
"$FASTNSF_PYTHON" -m pip install numpy==1.24.2 pandas==2.0.3 matplotlib==3.7.1 setuptools==69.5.1 wheel==0.43.0 ninja==1.13.0
"$FASTNSF_PYTHON" -m pip install --no-build-isolation FastGeodis==1.0.4
"$FASTNSF_PYTHON" -c 'import torch, FastGeodis; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'

export FASTNSF_DEVICE=cuda:0
export FASTNSF_RUNS="$WORK/runs"
bash "$B/run-table2.sh" smoke "$DATA" "$SRC"
# 将路径换成上一条打印的 Run directory，确认试跑 3/3 和四项指标
SMOKE_RUN=/path/printed/by/smoke
"$FASTNSF_PYTHON" "$B/fastnsf-table2-summarize.py" "$SMOKE_RUN" 3
bash "$B/run-table2.sh" full "$DATA" "$SRC"
# 将路径换成全量运行打印的 Run directory
FULL_RUN=/path/printed/by/full
"$FASTNSF_PYTHON" "$B/fastnsf-table2-summarize.py" "$FULL_RUN" 212
```

[便携重跑脚本](run-table2.sh)在试跑和全量前均与归档清单逐项核对哈希和点数，试跑使用排序后的前三个样本。[汇总脚本](fastnsf-table2-summarize.py)从控制台提取逐样本结果并核对样本身份，生成新的 `per-sample.csv` 和 `summary.json`。查看归档数字无需 GPU；也可以把 [控制台输出](console.log)、[清单](test-manifest.csv) 和 [墙钟记录](wall-time.txt) 放在一个空目录，给汇总脚本传该目录和 `212`，用 Python 3.8 或更新版本重建两份表。GPU 重新优化的得分可能随环境变化。

便携脚本已用已有 AutoDL CUDA 环境通过 3/3 样本试跑；独立新装环境的命令尚未端到端验证。表 2 对照使用原始 212 样本完整运行。

## 本次运行记录和代码归属

- 复用了 [FastNSF 作者代码](https://github.com/Lilac-Lee/FastNSF/tree/386ab3862be22a09542570abc7032e46fcea0802)的模型、距离变换优化、加载与评价，按作者全点云参数逐样本优化，无需训练或预训练权重。NSFP 提供 [Argoverse 预处理参考](https://github.com/Lilac-Lee/Neural_Scene_Flow_Prior/blob/0e4f403c73cb3fcd5503294a7c461926a4cdd1ad/preprocess_sf_argoverse.py)。
- [Open3D 兼容补丁](headless-open3d.patch)仅把 Open3D 导入移到可视化分支，避开无界面环境导入异常；优化和评分逻辑沿用作者实现。[计时补丁](runner-timing.patch)仅在团队脚本里用 Bash 内置计时替换实例缺少的 `/usr/bin/time`。[CUDA 检查](cuda-check.txt)记录了原环境的实测。
- 本次 AutoDL 工作目录为 `/root/autodl-tmp/ai206-fastnsf-iccv2023/`，数据在其 `data/argoverse/`，解释器在 `env-copy/bin/python`。试跑 `runs/smoke.6Z5Ekx/` 完成 3/3，全量 `runs/full.zvWX59/` 完成 212/212。[原始启动脚本](original-run-table2.sh)和[实际执行命令](command.sh)保留当时的服务器路径。[源码下载哈希](source-sha256.txt)用于核对当时下载的源码归档。
