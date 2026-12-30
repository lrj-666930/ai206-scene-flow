[下载独立复现包](https://github.com/lrj-666930/ai206-scene-flow/raw/refs/heads/main/reproduction/DynamicNSF.zip) · 解压后在 DynamicNSF 文件夹内执行命令。

SHA-256 `d04096085460e543cdb48ff5bd0ee2903e55f6a056f17bbf9b27cd98ae8d4f0c`

# DynamicNSF v2 · 车身坐标修正版

## 1. 先核对 520 次实测记录

完整解压到新目录，使用 Python 3.12。Windows 双击 verify.cmd，或在本目录执行 `python reproduce.py verify`。不需要显卡或联网。看到两行 PASS 后打开 DynamicNSF_table32.csv 和 DynamicNSF_table32a.csv。方法 A 是 FastNSF，96x6 是 DynamicNSF。误差单位为米，耗时单位为秒，BNEPE 无单位。

|数据|FastNSF 动态 EPE|DynamicNSF 动态 EPE|降幅|
|---|---:|---:|---:|
|开发集 30 对|0.48395|0.23748|50.93%|
|独立验证集 100 对|0.46089|0.28976|37.13%|

离线入口校验文件并从逐次记录计算均值及 P95。动态 BNEPE 使用逐点评分得到的两个种子结果取均值。重新推理与逐点评分请执行下方 all。原始点云和逐点预测未随包分发，首次下载须能访问 AV2 公共存储并遵守数据条款。

## 2. 从原始点云开始

在 Linux 的 NVIDIA GPU 机器上运行。推荐与原实验一致的 RTX 4090 D、Python 3.12、CUDA 12.8 工具包与匹配驱动。需要 BF16、nvcc、g++、curl、Python venv 和网络。建议预留 40 GB 磁盘。首次安装会编译 FastGeodis。若使用多卡，可先设置 CUDA_VISIBLE_DEVICES 选择显卡。

```bash
bash setup.sh
.gpu/bin/python reproduce.py smoke
.gpu/bin/python reproduce.py all
```

setup.sh 在当前目录创建 .gpu 和 .data 两个独立环境，分别用于训练推理和 AV2 数据处理、评分。smoke 用开发集首对扫描运行两个方法、两个种子，结果在 runtime/smoke/pairs。all 下载两组数据并使用原实验权重完成推理和评分。若要另行从头训练，将 all 改为 scratch，它会执行以下四步。

1. 从 AV2 下载原训练和选参用的 32 对扫描。训练场景 2 个，验证场景 1 个，各使用 42069、42070 两个初始化种子。训练数据没有验证集评分掩码，使用有效点。
2. 每条轨迹跑 500 步。用可导出的历史最佳预测构造追加 20、80、160 步的收益标签，重新训练 19 维输入、32/16 隐藏层的 MLP。训练结果在 runtime/raw_training。控制器使用 160 步收益、固定阈值 0.05 m 和上限 500 步。
3. 用刚训练的控制器在开发集和独立验证集运行原始 FastNSF 与 DynamicNSF。每帧对重新初始化场景流网络。96×6 使用 CUDA Graph、L6、BF16 和 ALL2。控制器训练使用真值，部署决策不读真值。
4. 逐份核验新预测的哈希、点索引、自车运动补偿和 EPE，再计算 FD、FS、BS、Three-way EPE 和动态 BNEPE。只有生成新结果目录内的 summary.csv 才表示该组评分完成。

## 3. 只复现实验中的一部分

以下是可单独选择的入口。all 与 scratch 共用输出目录，请选其中一种。重跑前先移走对应输出目录，避免覆盖。下载中断后可重试，已有数据可复用。

|命令|作用|
|---|---|
|`.gpu/bin/python reproduce.py all`|直接用原始控制器权重跑两批数据，推荐对照报告|
|`.gpu/bin/python reproduce.py dev`|仅跑表 32 开发集|
|`.gpu/bin/python reproduce.py val`|仅跑十场景验证集|
|`.gpu/bin/python reproduce.py score-dev` 或 `score-val`|从本地新预测和 H5 重新评分|
|`.gpu/bin/python reproduce.py refit`|从包内 64 条历史轨迹重建标签、训练并核对控制器，输出 runtime/refit|

如需从当前目录一条命令完成安装和全流程，可执行 `bash setup.sh && .gpu/bin/python reproduce.py all`。

只有 CPU 时，refit 可在独立 Python 3.12 环境中执行 `python -m pip install -r requirements.txt` 后运行 `python reproduce.py refit`。历史样本共 779 条，582 条训练、197 条验证。用 metrics.json 查看预测差异及决策一致数。此模式不需要 AV2 下载。

## 4. 数据与统计

- pairs.csv 和 validation10.csv 为实测清单。每对分别用 42069 和 42070 初始化。开发集参与了结构选择，18 对含动态点。验证集 100 对均含动态点。动态 EPE 跳过无动态点记录。其他指标保留全部帧对。
- prepare.py 对提取器返回的雷达坐标使用 up_lidar 外参转回车身坐标，再做裁剪、补偿与评分。真值已经在车身坐标下，不做二次变换。旧 H5 缺少标记会被拒绝。请使用新解压目录，勿复制旧 runtime 或距离场。
- 两种方法使用同一帧对、掩码和距离场。开发集首对预热、打乱方法顺序，P95 合并两个种子计算。验证集先跑 A，再跑 96×6，包含首次运行，P95 和动态 BNEPE 先分种子计算再平均。计时为 RTX 4090 D 的 total_seconds，不含下载和离线评分。不同硬件、距离场和软件版本会影响结果。
- GPU 新结果见 runtime/pairs 或 runtime/validation10 下的 predictions、records、runs.csv、rescored.csv、summary.csv 和 scenes.csv。score-dev、score-val 需要同一轮的 H5 和预测。
- 本次实测沿用 source/E_mlp.pkl。refit 复核旧训练轨迹，scratch 使用修正坐标重建轨迹并重新训练，数值可能不同。historical 仅留存旧坐标实验。此次没有重新选择网络或控制器。
- 代码基于 FastNSF 和 OpenSceneFlow 72d2672，保留上游署名及 LICENSE。独立包已测试离线核验，尚未在全新 GPU 环境从下载到评分完整跑通。
