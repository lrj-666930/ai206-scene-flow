[下载独立复现包](https://github.com/lrj-666930/ai206-scene-flow/raw/refs/heads/main/reproduction/DynamicNSF.zip) · 下列命令在解压后的 DynamicNSF 文件夹运行。直接使用仓库时，请先解压 reproduction/DynamicNSF.zip 到一个空目录。

SHA-256 `ed105f5a177c61d1be3af5e07e8216033d8f2f1fc55d1276cb70f32aedbd1cef`

# DynamicNSF · 从 AV2 数据重跑 FastNSF 与 96×6

解压整个文件夹，在本目录执行命令。拿到 ZIP 后不需要原服务器、GitHub 登录或其他项目目录。原始 AV2 数据不随包分发。运行 GPU 实验时请遵守 AV2 使用条款，程序会从官方公开存储下载选定扫描、地图、标定、标注和评分掩码。只运行自己信任的代码和模型文件。

## 1. 普通电脑先核对表 32

安装 Python 3.12。Windows 双击 verify.cmd，或执行 `python reproduce.py verify`。无需联网或显卡。程序检查 SHA-256、数据划分、1,260 条历史记录及对应决策，输出 DynamicNSF_table32.csv。这里的 PASS 仅说明归档校验通过。动态 EPE 应为 0.4917 m 和 0.1298 m。历史速度来自 RTX 4090 D。

## 2. 从原始点云开始

在 Linux 的 NVIDIA GPU 机器上运行。推荐与原实验一致的 RTX 4090 D、Python 3.12、CUDA 12.8 工具包与匹配驱动。需要 BF16、nvcc、g++、curl、Python venv 和网络。建议预留 40 GB 磁盘。首次安装会编译 FastGeodis。若使用多卡，可先设置 CUDA_VISIBLE_DEVICES 选择显卡。

```bash
bash setup.sh
.gpu/bin/python reproduce.py smoke
.gpu/bin/python reproduce.py scratch
```

setup.sh 在当前目录创建 .gpu 和 .data 两个独立环境，分别用于训练推理和 AV2 数据处理、评分。smoke 用开发集首对扫描运行两个方法、两个种子，结果在 runtime/smoke/pairs。scratch 会执行以下步骤。

1. 从 AV2 下载原训练和选参用的 32 对扫描。训练场景 2 个，验证场景 1 个，各使用 42069、42070 两个初始化种子。训练数据没有验证集评分掩码，使用有效点。
2. 每条轨迹跑 500 步。用可导出的历史最佳预测构造追加 20、80、160 步的收益标签，重新训练 19 维输入、32/16 隐藏层的 MLP。训练结果在 runtime/raw_training。控制器使用 160 步收益、固定阈值 0.05 m 和上限 500 步。
3. 用刚训练的控制器在开发集和重建验证集运行原始 FastNSF 与 DynamicNSF。每帧对重新初始化场景流网络。96×6 使用 CUDA Graph、L6、BF16 和 ALL2。控制器训练使用真值，部署决策不读真值。
4. 逐份核验新预测的哈希、点索引、自车运动补偿和 EPE，再计算 FD、FS、BS、Three-way EPE 和动态 BNEPE。只有生成新结果目录内的 summary.csv 才表示该组评分完成。

## 3. 只复现实验中的一部分

以下是可单独选择的入口。all 与 scratch 共用输出目录，请选其中一种。重跑前先移走对应输出目录，避免覆盖。下载中断后可重试，已有数据可复用。

|命令|作用|
|---|---|
|`.gpu/bin/python reproduce.py all`|直接用原始控制器权重跑两批数据，推荐对照报告|
|`.gpu/bin/python reproduce.py dev`|仅跑表 32 开发集|
|`.gpu/bin/python reproduce.py val`|仅跑重建的十场景验证集|
|`.gpu/bin/python reproduce.py score-dev` 或 `score-val`|从本地新预测和 H5 重新评分|
|`.gpu/bin/python reproduce.py refit`|从包内 64 条历史轨迹重建标签、训练并核对控制器，输出 runtime/refit|

如需从当前目录一条命令完成安装和全流程，可执行 `bash setup.sh && .gpu/bin/python reproduce.py scratch`。

只有 CPU 时，refit 可在独立 Python 3.12 环境中执行 `python -m pip install -r requirements.txt` 后运行 `python reproduce.py refit`。历史样本共 779 条，582 条训练、197 条验证。用 metrics.json 查看预测差异及决策一致数。此模式不需要 AV2 下载。

## 4. 数据和结果

- pairs.csv 是开发集原清单，3 场景、30 帧对、2 种子，两种方法共 120 次。原实验中 22 对有动态点。动态 EPE 跳过没有动态点的记录。
- validation10.csv 是重建清单。原十场景只保留了报告汇总及场景编号，见 validation10/。用相同场景，在有官方掩码的相邻帧对中按时间均匀取 10 对，索引为 floor(j × (N−1) / 9)，j 为 0 到 9。共 100 帧对、400 次运行。原始逐帧时间戳和预测缺失，无法确认与当时完全相同。请将新结果作为重建实验，不能把历史降幅当作验收条件。
- 新结果位于 runtime/pairs 和 runtime/validation10。freeze.json 记录显卡、参数和哈希。predictions/ 保存逐点预测，records/ 保存决策，runs.csv 保存逐次计时与误差，rescored.csv 为逐点复算结果，scenes.csv 和 summary.csv 为逐场景和整体汇总。若需单独保留结果，请一并保存 runtime/data。
- 两种方法共享帧对、种子、输入和距离场。第一帧预热不计入统计。计时包括场景流优化、建图及适用的控制和局部选择，排除下载、数据准备、评分和写盘。P95 线性插值。误差单位为米，时间单位为秒，动态 BNEPE 无量纲。评分限官方有效掩码内、去地面、裁剪范围内且水平半径不超过 35 m 的点。动态阈值为补偿后位移 0.05 m。动态 EPE、FD 与 BNEPE 定义不同。分桶评分合并两种子后归约。稀疏帧可能缺少某类点，对应指标可能为空或 NaN。
- 新建距离场、重新训练、显卡及软件差异会影响数值。最接近原配置的入口为 all。历史逐点预测未包含在内。

本版已在 CPU 上检查表 32、归档轨迹训练、部分原始扫描预处理及历史预测评分。新包的 CUDA 流程尚未在 GPU 上完整运行。

代码基于 AI206 仓库 d1e77b8、FastNSF 和 OpenSceneFlow 72d2672。第三方文件保留原始署名，LICENSE 为 OpenSceneFlow 许可。可从 gpu/accelerated.py 查看混合精度和局部损失，从 run_gpu_pair.py 查看 96×6 配置和 ALL2，从 score.py 查看评价口径。
