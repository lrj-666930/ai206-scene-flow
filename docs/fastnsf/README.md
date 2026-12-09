# FastNSF · AV2 demo val 单场景基线

本次在 AutoDL V100-PCIE-32GB 上完成场景 `25e5c600-36fe-3245-9cc0-40ef91620c22` 的 31 对点云。先验收首对，再运行完整清单。FastNSF 按默认配置对每对独立优化，无需预训练权重。真值用于评价和画图。

- [结果表](results/SUMMARY.md) · [完整聚合指标](results/metrics.json) · [原始评价器输出节选](results/official-metrics.txt) · [逐对结果](results/per-pair.csv)
- [典型样本](figures/typical_315966105460328000_315966105559861000.png) · [失败案例 1](figures/failure-1_315966113460081000_315966113560278000.png) · [失败案例 2](figures/failure-2_315966107460266000_315966107559799000.png)
- [31 对帧清单](manifest.csv) · [真实加载器核查](results/data-validation.csv) · [SeFlow 对照待核事项](seflow-comparison.md)
- [FastNSF 失败分析总览](results/failure-analysis/README.md) · 车辆 81 与 52 的归档复算、车辆 81 的三轮早停对照及完整证据索引。

- [双车七档快照重跑](results/failure-analysis/vehicle-patience-replay/README.md) · 新版车辆 EPE 图、实测耗时和复跑证据。

## A1、A2 · 数据和运行

使用 OpenSceneFlow 的 [demo-data-v2.zip](https://huggingface.co/kin-zhang/OpenSceneFlow/resolve/e16957f1b6093c912c7f90844b8a023e419145ff/demo-data-v2.zip)。从 `demo/val/` 提取目标场景 H5 和两个索引，下载脚本校验 ZIP CRC，成员 SHA-256 见 [数据设置](configs/data-settings.json)。AV2 Sensor 使用两台车顶 VLP-32C LiDAR，本次使用合成点云 XYZ（米）与自车位姿，标称 10 Hz，无相机输入。[AV2 官方说明](https://www.argoverse.org/av2.html)

源与目标时间戳是精确十进制纳秒。子集 `index_eval.pkl` 仅包含清单源帧，`index_total.pkl` 保留该场景 157 帧原有顺序。实际加载器检查了 31 对的时间戳、点序、点云、位姿、相应真值和掩码。[官方数据划分查询](configs/official-split)

[正式运行配置](configs/full.yaml) 使用 `model=fastnsf`、`num_frames=2`、`data_mode=val`、`leaderboard_version=1`、`checkpoint=null` 和 `wandb_mode=disabled`。[首对配置](configs/smoke.yaml) 使用相同方法设置。首对预启动曾因镜像缺少 GNU time 退出，改用 Bash 内置计时后通过。最终清单 31 对成功、0 对失败。其后如依据这批样本调参或改方法，应另选留出场景做正式评价。

## A3 · 指标与开销

评价器使用去地面后的 `eval_mask`，EPE 和 BNEPE 分支进一步保留有效、无 NaN 且源点 XY 半径 ≤35 m 的点。点加权 EPE 对所有有效点的三维端点误差取均值。Three-way EPE 由前景动态 FD、前景静态 FS 和背景静态 BS 三项组成，先在帧间平均对应分项，再等权平均。BNEPE 依上游实现扣除自车刚体流，在整个子集内按点数聚合类别与运动幅度桶，对有效动态桶归一化，再等权平均观测到的桶和类别。缺失桶见 [速度桶表](results/speed-buckets.csv)。WHEELED_VRU 未观测到有效动态桶，BACKGROUND 在实现中只累计静态桶。

硬件和驱动见 [GPU 记录](configs/gpu.csv)。模型耗时在 GPU 前后同步，包含距离变换和逐对优化，排除读取、传输、评价与写盘。整轮墙钟覆盖启动、读取、评价与写盘。峰值显存报告 PyTorch 分配和保留两种口径。[开销与精度表](results/SUMMARY.md)

## A4 · 可视化和失败案例

三张俯视图统一使用目标 LiDAR 坐标与箭头比例，三维位移及误差以米计，色阶为 0–2.5 m。背景灰点是同一视角的源点经自车位姿变换后的参考位置。典型样本按逐对 EPE 排序取中位。失败案例按动态实例平均误差选择，至少 30 个有效点。

- 实例 81，帧对 `315966113460081000 → 315966113560278000`。753 个有效动态点的 EPE 为 2.035 m，预测平均位移 0.051 m，真值为 1.999 m。沿真值位移的距离变换数据项实测由 0.415 降到 0.097。[对比图](figures/failure-1_315966113460081000_315966113560278000.png)
- 实例 52，帧对 `315966107460266000 → 315966107559799000`。630 个有效动态点的 EPE 为 2.031 m，预测平均位移 0.030 m，真值为 2.060 m。沿真值位移的数据项实测由 0.889 降到 0.120。[对比图](figures/failure-2_315966107460266000_315966107559799000.png)

两例的相关点均在模型输入范围内，证据支持该次优化留下明显的局部运动误差。全帧均值可能弱化少数移动点的影响。早停、初始化和局部最优的具体作用待验证。[图与误差证据](results/figure-evidence.json) · [距离变换对照](results/distance-transform-evidence.json)

## B1、R1 · 复算与材料访问

### 取得输入

- **真值**可用公开示例包重新获取，下面的准备命令只下载所需成员，按 [数据设置](configs/data-settings.json) 核对场景 H5 SHA-256。若已获得归档，可直接使用其 `data/single/val/` 或 `data/full/val/`。
- **对应的归档预测**目前保存在 AutoDL 的 `/root/autodl-tmp/ai206-scene-flow/runs/fastnsf/` 和负责同学的 Windows 备份。助教或队友需要负责人通过课程允许的私有共享渠道提供首对的 `smoke/` 与对应 `data/single/val/` 目录。其中 `smoke/` 还包含评价器输出和运行记录，用于复算后交叉核对。如果对方已经下载了公开场景，可以只传 `smoke/`，再按清单准备对应 val 目录。**目前尚未提供助教可自行访问的归档预测下载地址。**
- 审查全部 31 对时，将共享范围换为 `full/` 与 `data/full/val/`。报告和三个 PNG 可以直接在团队分支查看。

### 环境和代码

已验证环境是 Python 3.8.10、PyTorch `2.0.0+cu118`、torchvision `0.15.1+cu118`、CUDA 11.8（`nvcc 11.8.89`）、FastGeodis 1.0.4。复算使用已安装环境的 CPU，重新优化和距离变换诊断使用 GPU。上游环境写 CUDA 11.7，本次 CUDA 扩展用系统 nvcc 11.8 与 PyTorch cu118 对齐。环境锁定记录和依赖目录见 [configs/](configs)。

首次准备时，在 Linux 上检出下面的提交并创建独立环境。安装配方使用对应的 CUDA 工具链。AutoDL 已验收的环境可以直接用于下一节。

```bash
git clone https://github.com/KTH-RPL/OpenSceneFlow.git
git -C OpenSceneFlow checkout --detach 72d2672a5dc74023a63849204c76c4d223734ff4
S="$(realpath OpenSceneFlow)"
# B 是从团队分支 checkout 的 docs/fastnsf 绝对路径
conda create -n ai206-fastnsf python=3.8.10 pip -y
conda activate ai206-fastnsf
python -m pip install --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.0.0+cu118 torchvision==0.15.1+cu118
python -m pip install pip==24.2 setuptools==69.5.1 wheel==0.43.0 ninja==1.13.0
python -m pip install -c "$B/configs/constraints.txt" -r "$B/configs/requirements-fastnsf.txt"
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2
NATIVE_BUILD="$(mktemp -d)"
cp -a "$S/assets/cuda/mmcv" "$S/assets/cuda/chamfer3D" "$NATIVE_BUILD/"
python -m pip install --no-build-isolation 'FastGeodis==1.0.4' "$NATIVE_BUILD/mmcv" "$NATIVE_BUILD/chamfer3D"
python -m pip check
```

### 准备数据、复算、重建表和图

在 Linux 终端执行。设置 `B` 为团队分支 checkout 中本说明所在的绝对目录，`S` 为固定提交的工作副本，`ARCHIVE` 为收到的归档根目录。

```bash
# 当前 AutoDL 的已验证路径
P=/root/autodl-tmp/ai206-scene-flow
S="$P/third_party/opensceneflow-fastnsf"
ARCHIVE="$P/runs/fastnsf"
export FASTNSF_PYTHON="$P/envs/ai206-fastnsf/bin/python"

# 如需从公开包准备相同真值，在隔离目录执行
PREP="$(mktemp -d)"
mkdir -p "$PREP/data"
cp "$B/manifest.csv" "$PREP/"
PYTHONPATH="$S" "$FASTNSF_PYTHON" "$B/scripts/fetch_scene.py" "$PREP"
PYTHONPATH="$S" "$FASTNSF_PYTHON" "$B/scripts/prepare_subset.py" "$PREP"
# 如果复算材料只交付了 smoke/，把 smoke/ 复制到 PREP，再将 ARCHIVE 设为 PREP

# 两条都用临时副本并校验为对应的已报告指标，无需 GPU 或重训
CUDA_VISIBLE_DEVICES= bash "$B/scripts/recompute_archive.sh" "$ARCHIVE" "$S" smoke
CUDA_VISIBLE_DEVICES= bash "$B/scripts/recompute_archive.sh" "$ARCHIVE" "$S" full

# 从原始指标 JSON 生成 results/SUMMARY.md，输出可重定向到新文件
"$FASTNSF_PYTHON" "$B/scripts/make_summary.py" "$B/results/metrics.json" "$B/results/smoke-metrics.json"

# 用归档重建三张 PNG 和失败实例的可量化证据
FIGWORK="$(mktemp -d)"
mkdir -p "$FIGWORK/data"
cp -a "$ARCHIVE/data/source" "$FIGWORK/data/"
cp -a "$ARCHIVE/full" "$FIGWORK/full"
PYTHONPATH="$S" "$FASTNSF_PYTHON" "$B/scripts/plot_predictions.py" "$FIGWORK" "$FIGWORK/full"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$S" "$FASTNSF_PYTHON" \
  "$B/scripts/diagnose_failures.py" "$FIGWORK" "$FIGWORK/full"
```

`verify_results.py` 生成逐对表、速度桶表和聚合 JSON。实际运行的 `eval.py` 生成 `hydra/output.log`，其表格可用 `sed -n '/^Version 1 Metric/,/^Default Timings/p' "$ARCHIVE/full/hydra/output.log"` 提取。复算脚本检查时间戳和点顺序，并对照归档原始评价输出。首对和整轮的归档指标都已在独立临时副本中逐字节复算一致。固定 seed 后 FastGeodis GPU 距离图在相同输入下仍可波动，重新优化可能给出不同预测和分数。[CPU 复算验收](results/recompute-check.json) · [GPU 重复性记录](results/repro-verified.json)

重新生成预测时，在上述 AutoDL 路径使用隔离的项目代码副本，确认 `src/runner.py` 已应用 [导出补丁](prediction-export.patch)。把准备目录中的 manifest、data 子目录与以下脚本放一起，再运行首对。上游仓库和独立环境须位于 `run_autodl.sh` 所列的路径。

```bash
# S 为本次专用的干净 OpenSceneFlow checkout 时应用一次
git -C "$S" apply "$B/prediction-export.patch"
cp "$B/prediction-export.patch" "$B/scripts/fastnsf_export.py" "$PREP/"
cp "$B/scripts/run_autodl.sh" "$PREP/run_fastnsf.sh"
bash "$PREP/run_fastnsf.sh" single "$PREP/new-smoke"
PYTHONPATH="$S" "$FASTNSF_PYTHON" "$B/scripts/verify_results.py" "$PREP" "$PREP/new-smoke" single
# 全量时使用 full 与新的输出目录
```

## B2、R3 · 代码归属

复用 [OpenSceneFlow](https://github.com/KTH-RPL/OpenSceneFlow) 的 [固定提交](https://github.com/KTH-RPL/OpenSceneFlow/commit/72d2672a5dc74023a63849204c76c4d223734ff4)，其中 FastNSF 的原作者实现见 [Lilac-Lee/FastNSF](https://github.com/Lilac-Lee/FastNSF)。复用内容为模型、HDF5 加载器与 AV2 两套评价器。团队新增数据下载和检查、推理启动、归档复算、制图、诊断及表格脚本，见 [scripts/](scripts)。上游唯一补丁在 `src/runner.py`，增加预测导出、计时、错误记录和向 GPU 子进程传递配置原有 seed。报告数字均来自团队运行。

SeFlow 目前缺实际权重摘要、训练清单和运行时配置，以及输入、掩码、评价口径和计时对齐证据。因此结果表只列 FastNSF。[SeFlow 核对记录](seflow-comparison.md)


- [AV2 跨场景耐心值对照及误差拆解](results/cross-scene-validation/README.md) · [车辆 81 案例卡](results/failure-vehicle-81.md)
