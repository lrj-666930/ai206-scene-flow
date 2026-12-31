# DynamicNSF v3 · 终稿独立复现包

[下载独立复现包](https://github.com/lrj-666930/ai206-scene-flow/raw/refs/heads/main/reproduction/DynamicNSF.zip) · SHA-256 `957c03f66ddbe465d6699d7186f22f643db582fb46fd577422732e2834527acd`

以下命令适用于 ZIP。仓库用户也可以在仓库根目录运行 `python reproduction/DynamicNSF/one_click.py`。

先完整解压到一个新目录，在包含本文件和 `reproduce.py` 的 DynamicNSF 文件夹中执行命令。无需克隆仓库。离线核验只需 Python 3.12 标准库。GPU 重跑需要联网获取 AV2 原始数据。

## 1. 先核验论文数据

Windows 双击 **verify.cmd**。其他系统或终端运行以下命令。

```bash
python verify_all.py
```

出现 **PASS DynamicNSF v3** 表示文件校验、520 条主实验记录、动态样例和消融核验全部通过。两张汇总表保存在当前目录，按终稿编号命名。每个帧对使用种子 42069 和 42070，A 表示 FastNSF，96x6 表示 DynamicNSF。

|终稿与输出|数据|FastNSF 动态 EPE (m)|DynamicNSF 动态 EPE (m)|降幅|
|---|---|---:|---:|---:|
|表 7 · DynamicNSF_table7.csv|独立验证集，10 场景、100 对、400 次|0.46089|0.28976|37.13%|
|表 8 · DynamicNSF_table8.csv|开发集，3 场景、30 对、120 次|0.48395|0.23748|50.93%|

底层命令 `python reproduce.py verify` 仍生成旧文件名 table32a（表 7）和 table32（表 8）。一键核验另存终稿编号副本。离线核验从归档计算误差均值和耗时统计，动态 BNEPE 汇总已评分的两种子结果。它不会重新生成逐点预测或测量本机速度。

- [代码归属](OWNERSHIP.md)列出上游实现、团队改动、控制器与评价器来源。
- [消融索引](ABLATIONS.md)对应表 9–14 和图 16–20。单独核验用 `python verify_ablations.py`。包内保留核验需要的配置、记录与脚本，部分历史对照仅检查汇总值。
- [逐场景结果](source/reference/scenes.csv)对应图 14 和图 21。图 15 是车辆可视化，包内不含原始点云或整套逐点预测。

## 2. 快速 GPU 验证

需要 Linux、支持 BF16 的 NVIDIA GPU、Python 3.12 与 venv、CUDA 12.8 工具包、匹配驱动、nvcc、g++、curl 和网络。完整实验建议预留 40 GB。请遵守 AV2 数据使用条款。首次安装会编译 FastGeodis，在当前目录创建 .gpu 和 .data 两个环境。

```bash
bash setup.sh
.gpu/bin/python quick_dynamic.py
```

脚本选择开发集中动态点最多的帧对 `42f92807_315976323859894000`，检查 4,505 个动态评分点，两种方法各运行两个种子。归档动态 EPE 均值为 0.406839 m 和 0.161607 m。单例用于验证流程，不能代替表 7。每次新建 `runtime/dynamic-*/runtime/pairs/`，查看其中的 summary.csv。原 smoke 首对没有动态点，只适合检查流程。

## 3. 完整复测与从头训练

完成 setup.sh 后按需要选择一项。全量重跑与从头训练共用结果目录，二次运行前另存原结果。请勿复制旧版 H5 或距离场。

|命令|作用|
|---|---|
| `.gpu/bin/python reproduce.py all` |用[冻结控制器](source/source/E_mlp.pkl)重跑表 8 和表 7，建议用于对照论文|
| `.gpu/bin/python reproduce.py val` |只跑表 7，结果在 runtime/validation10/summary.csv|
| `.gpu/bin/python reproduce.py dev` |只跑表 8，结果在 runtime/pairs/summary.csv|
| `.gpu/bin/python reproduce.py scratch` |下载训练和选参数据，生成轨迹、重训控制器，再跑两批主实验|
| `.gpu/bin/python reproduce.py refit` |从包内 64 条历史轨迹重建标签并训练，输出 runtime/refit|
| `.gpu/bin/python reproduce.py score-val` 或 `.gpu/bin/python reproduce.py score-dev` |使用本轮新预测与 H5 再次评分|

scratch 使用 2 个训练场景和 1 个选参场景，共 32 对，每对两个种子。每条轨迹优化 500 步，构造追加 20、80、160 步的收益标签。控制器使用 19 维输入与 32/16 隐藏层。推理只读取 160 步预测收益，阈值为 0.05 m，总上限为 500 步。重训结果可能不同于冻结权重的结果。

## 4. 评分与适用范围

两帧点云先通过 up_lidar 外参转到各自的车身坐标系，再补偿自车运动。真值已经在车身坐标下。两种方法使用相同帧对、掩码和距离场。开发集参与过网络选型，其中 18 对含动态点。独立验证集 100 对均含动态点。动态 EPE 跳过没有动态点的记录。

耗时单位为秒，EPE 单位为米，动态 BNEPE 无单位。归档计时为 RTX 4090 D 的 total_seconds，不含下载和离线评分。开发集首对预热，P95 合并两个种子计算。独立验证集包含首次运行，P95 和动态 BNEPE 先分种子计算再平均。实际速度依硬件而异。

主实验使用修正后的坐标。historical 目录保留旧记录，历史消融沿用各自批次的口径。完整 GPU 重跑后可在各结果目录查看 runs.csv、rescored.csv、summary.csv、scenes.csv 和 predictions。核验只覆盖附带材料，未包含全部历史模型或历史 GPU 环境。
