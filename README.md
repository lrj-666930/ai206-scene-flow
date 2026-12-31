# DynamicNSF

**AI206 · 三维场景流估计**　车辆在运动，整帧的低误差却可能掩盖错误。DynamicNSF 在 FastNSF 上按需延长迭代，并为已对齐的局部区域保留早期预测。

[![DynamicNSF 一键复现 · 下载独立复现包](reproduction/DynamicNSF/download.svg)](https://github.com/lrj-666930/ai206-scene-flow/raw/refs/heads/main/reproduction/DynamicNSF.zip)

[直接下载 ZIP](reproduction/DynamicNSF.zip) · [代码归属](reproduction/DynamicNSF/OWNERSHIP.md) · [消融实验核验](reproduction/DynamicNSF/ABLATIONS.md) · [安装与数据说明](reproduction/DynamicNSF/README.md)

## 快速复现

**独立包 v3**　完整解压后进入 DynamicNSF 文件夹。Windows 双击 verify.cmd，或用 Python 3.12 运行 `python verify_all.py`。看到 `PASS DynamicNSF v3` 后打开 DynamicNSF_table7.csv（独立验证集）和 DynamicNSF_table8.csv（开发集）。同时保留旧文件名 table32a 和 table32。离线核验包含 520 条主实验记录、动态样例与消融检查，无需克隆仓库。

**包内 GPU 快速重跑**　在解压目录执行 `bash setup.sh`，再执行 `.gpu/bin/python quick_dynamic.py`。[完整命令与环境说明](reproduction/DynamicNSF/README.md)

**快速 GPU 验证，含动态点**　以下命令适用于完整仓库。需要 Linux、Python 3.12、CUDA 12.8、nvcc、g++、curl 和支持 BF16 的 NVIDIA GPU。首次安装和下载 AV2 数据需要联网。以下命令从仓库根目录执行。

```bash
cd reproduction/DynamicNSF/source
bash setup.sh
.gpu/bin/python ../quick_dynamic.py
```

[快速脚本](reproduction/DynamicNSF/quick_dynamic.py)选取开发集中动态点最多的帧对 `42f92807_315976323859894000`，共 4,505 个有效动态点。两种方法各用 42069、42070 两个种子。原 smoke 只检查流程，首对没有动态点。新命令核对动态点数并输出实测 EPE，不要求改善才能通过。归档双种子均值为 FastNSF 0.406839 m、DynamicNSF 0.161607 m。单例仅用于检查流程。

新结果写入 source 下独立的 `runtime/dynamic-*/runtime/pairs/summary.csv`。继续在 source 目录执行 `.gpu/bin/python reproduce.py val` 重跑表 7，或 `.gpu/bin/python reproduce.py dev` 重跑表 8。两者均使用冻结权重。请保留原输出，重复运行前另存已有结果目录。

## 第 1–2 章　引言与相关工作

表 1 比较已有方法，属于文献整理。[FastNSF 基线记录](docs/fastnsf/README.md) · [SeFlow 对照](docs/seflow/README.md)

## 第 3–4 章　基线复现与失败诊断

|终稿|内容与证据|
|---|---|
|图 1、表 2–3|[距离场实现](reproduction/DynamicNSF/source/gpu/upstream/fastnsf.py) · [AV2 配置](docs/fastnsf/configs/full.yaml) · [第一代 Argoverse 的 212 个样本](docs/fastnsf/paper-table2/README.md)|
|图 2–5|[车辆 81 和 52](docs/fastnsf/results/failure-analysis/) · [逐车耐心值](docs/fastnsf/results/failure-analysis/vehicle-patience-replay/) · [31 对早停扫描](docs/fastnsf/results/failure-analysis/patience-sweep/)|
|图 6–9|[车身重叠、可控平移与近邻匹配](docs/fastnsf/results/failure-analysis/overlap-study-20261206/)|
|图 10、表 4|[车辆 81 的千步轨迹](docs/fastnsf/results/failure-analysis/vehicle81-full-trajectory/)|

## 第 5 章　DynamicNSF 方法

图 11 展示[完整推理流程](reproduction/DynamicNSF/source/run_gpu_pair.py)。图 12 对应[控制器训练](reproduction/DynamicNSF/source/train_mlp.py)和[追加决策](reproduction/DynamicNSF/source/gpu/core.py)。预测追加 160 轮能降低超过 0.05 m 的动态误差时继续，总上限 500 轮。

[局部损失与加速](reproduction/DynamicNSF/source/gpu/accelerated.py)使用 L6、CUDA Graph 和 BF16。表 5、图 13 对应 [ALL2 的 freeze 函数](reproduction/DynamicNSF/source/run_gpu_pair.py)，第 40 轮判断是否保留第 20 轮结果，最终平均位移超过 0.15 m 时撤销保留。主网络为 96×6。

## 第 6 章　实验结果

### 6.1–6.2　数据与主要对照

表 6 划分见[控制器数据](reproduction/DynamicNSF/source/training.csv)、[开发集](reproduction/DynamicNSF/source/pairs.csv)和[独立验证集](reproduction/DynamicNSF/source/validation10.csv)。两批复测均先将激光雷达点转回各帧车身坐标，再补偿自车运动。[坐标处理](reproduction/DynamicNSF/source/coordinates.py) · [评分](reproduction/DynamicNSF/source/score.py)

**[表 7 · 10 个独立场景，100 对](reproduction/DynamicNSF/source/reference/validation10.csv)**　动态 EPE 降低 37.13%，整体 EPE 降低 10.05%，静态 EPE 上升 9.38%，平均耗时减少 33.77%。

|方法|动态 EPE (m)|静态 EPE (m)|整体 EPE (m)|动态 BNEPE|平均 (s)|P95 (s)|
|---|---:|---:|---:|---:|---:|---:|
|FastNSF|0.46089|0.04123|0.05734|0.65773|0.770|1.268|
|DynamicNSF|0.28976|0.04510|0.05158|0.58305|0.510|0.741|

**[表 8 · 3 个开发场景，30 对](reproduction/DynamicNSF/source/reference/pairs.csv)**　其中 18 对含动态点。这批数据参与过网络选型，动态 EPE 降低 50.93%。

|方法|动态 EPE (m)|静态 EPE (m)|整体 EPE (m)|平均 (s)|P95 (s)|
|---|---:|---:|---:|---:|---:|
|FastNSF|0.48395|0.04484|0.05488|0.4752|0.8211|
|DynamicNSF|0.23748|0.05211|0.05547|0.4869|0.7428|

图 14 见[逐场景结果](reproduction/DynamicNSF/source/reference/scenes.csv)。图 15 为车辆预测示例，归档汇总表不能直接还原点云图。

### 6.3–6.6　消融、效率与局限

[表 9–14、图 16–20 的配置、结果和核验命令](reproduction/DynamicNSF/ABLATIONS.md)按终稿小节排列。历史消融保留各自的坐标与计时口径，仅在同批次内比较。图 21 按[图 14 的数据](reproduction/DynamicNSF/source/reference/scenes.csv)选取动态误差降幅最大、最小的各两个场景。

## 第 7 章　结论与局限

新场景中动态误差总体下降，静态误差上升。具体变化见表 7。表 15 为论文团队分工，文件来源与实现边界见[代码归属表](reproduction/DynamicNSF/OWNERSHIP.md)。

[历史实验索引](HISTORY_EXPERIMENTS.md)沿用各阶段编号，保留原始记录、下载和旧版复现入口。
