# DynamicNSF v4 · 终稿独立复现包

[下载独立复现包](https://github.com/lrj-666930/ai206-scene-flow/raw/refs/heads/main/reproduction/DynamicNSF.zip) · SHA-256 `827d9532d50a25c5a710b40146920da95290cbf1be6832fea16c5163f95584f6`

以下命令适用于 ZIP。仓库用户也可以在仓库根目录运行 `python reproduction/DynamicNSF/one_click.py`。

先完整解压到一个新目录，在包含本文件和 `reproduce.py` 的 DynamicNSF 文件夹中执行命令。无需克隆仓库。离线核验只需 Python 3.12 标准库。GPU 重跑需要联网获取 AV2 原始数据。

## 1. 先核验论文数据

Windows 双击 **verify.cmd**。其他系统或终端运行以下命令。

```bash
python verify_all.py
```

出现 **PASS DynamicNSF v4** 表示文件校验、520 条主实验记录、动态样例、图表与消融核验全部通过。两张汇总表保存在当前目录，按终稿编号命名。每个帧对使用种子 42069 和 42070，A 表示 FastNSF，96x6 表示 DynamicNSF。

|终稿与输出|数据|FastNSF 动态 EPE (m)|DynamicNSF 动态 EPE (m)|降幅|
|---|---|---:|---:|---:|
|表 7 · DynamicNSF_table7.csv|独立验证集，10 场景、100 对、400 次|0.46089|0.28976|37.13%|
|表 8 · DynamicNSF_table8.csv|开发集，3 场景、30 对、120 次|0.48395|0.23748|50.93%|

底层命令 `python reproduce.py verify` 仍生成旧文件名 table32a（表 7）和 table32（表 8）。一键核验另存终稿编号副本。离线核验从归档计算误差均值和耗时统计，动态 BNEPE 汇总已评分的两种子结果。它不会重新生成逐点预测或测量本机速度。

- [代码归属](OWNERSHIP.md)列出上游实现、团队改动、控制器与评价器来源。
- [消融索引](ABLATIONS.md)对应表 9–14 和图 16–20。单独核验用 `python verify_ablations.py`。包内保留核验需要的配置、记录与脚本，部分历史对照仅检查汇总值。
- [逐场景结果](source/reference/scenes.csv)对应图 14 和图 21。图 15 的 12 组对照可从包内逐点材料重绘。打开 paper_results/F15.svg 查看图，F15.csv 查看数值。

## 2. 快速 GPU 验证

需要 Linux、支持 BF16 的 NVIDIA GPU、Python 3.12 与 venv、CUDA 12.8 工具包、匹配驱动、nvcc、g++、curl 和网络。完整实验建议预留 80 GB（含持久缓存）。请遵守 AV2 数据使用条款。首次安装会编译 FastGeodis，在当前目录创建 .gpu 和 .data 两个环境。

```bash
bash setup.sh
.gpu/bin/python quick_dynamic.py
```

脚本选择开发集中动态点最多的帧对 `42f92807_315976323859894000`，检查 4,505 个动态评分点，两种方法各运行两个种子。归档动态 EPE 均值为 0.406839 m 和 0.161607 m。单例用于验证流程，不能代替表 7。每次新建 `runtime/dynamic-*/runtime/pairs/`，查看其中的 summary.csv。原 smoke 首对没有动态点，只适合检查流程。

### 固定并复用距离场

首次运行按帧对生成参考距离场并保存在 `runtime/dt_cache/`。快速样例、smoke、正式评测和从头训练共用此目录。重跑时只移走相应结果目录（如 `runtime/pairs/` 或 `runtime/validation10/`），保留缓存。若要跨解压目录复用或数据盘空间不足，在运行前将 `DYNAMICNSF_DT_CACHE` 设置为同一块可写、支持硬链接的磁盘上的绝对目录。

```bash
export DYNAMICNSF_DT_CACHE=/path/to/shared/dynamicnsf-dt
```

日志中的 `DT created` 表示新建，`DT reused` 表示复用。结果目录下的 `dt_manifest/` 记录每对的输入、缓存文件名、状态和距离场 SHA-256。需要在另一台机器复用时，复制本版生成的缓存并核对清单。输入场景、时间戳、目标点、网格边界或距离场实现版本变化时会使用新的缓存键。校验失败会停止运行，请另存损坏文件后恢复备份或选择新目录。旧版无校验信息的距离场不会被加载。

两种方法与两个种子共用同一份参考距离场。每轮仍按原计时口径计入新建距离场的耗时，优化时使用固定值。缓存能消除重复生成参考场引入的差异，不能恢复未留存的历史距离场，也不保证跨设备逐位一致。缓存会持续占用磁盘，每对约 0.2–0.3 GB，具体取决于网格大小。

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

## 终稿 21 张图和 15 张表的复现命令

环境为 Python 3.12 标准库。只需完整解压 ZIP 或克隆仓库，保留原来的目录结构。以下命令不下载 AV2，也不调用 GPU。输出在当前目录的 `paper_results/`，可用 `--out 新目录` 另存。CSV 中的时间沿用归档设备的实测结果。

- 一次处理全部图表：`python paper/replay.py`
- 只复算逐车位移并重绘图 15：`python paper/replay.py F15`
- 同时核对图 10、表 4：`python paper/replay.py F10 T4`

SVG 从数据重绘，可用浏览器打开。PNG 是终稿原图或原表的归档副本。CSV 按下表说明重新统计或从归档提取。文献、示意图与团队分工只导出已校验的原稿。主实验重新推理、历史消融核验分别见复现说明和消融索引。

|终稿|运行命令|输入与产物|
|---|---|---|
|图 1、6、11、12、13|`python paper/replay.py F1 F6 F11 F12 F13`|距离场、重叠与方法示意图，导出 PNG|
|图 2、3|`python paper/replay.py F2 F3`|按 figure-evidence.json 核对首次归档的实例、点数、预测、真值与 EPE，导出 PNG 和 CSV。未用后续耐心值实验代替首次结果|
|图 4|`python paper/replay.py F4`|车辆 81、52 的七档耐心值，检查 vehicles.csv 的 14 个组合，导出逐车耗时和误差|
|图 5|`python paper/replay.py F5`|按耐心值汇总 per-frame.csv 的 155 条记录，对照五档均时和 FD|
|图 7|`python paper/replay.py F7`|将 753 个点的四列最近邻距离分别排序，生成累计分布|
|图 8|`python paper/replay.py F8`|检查 24 组可控平移的真值对齐结果及 2 m 示例|
|图 9|`python paper/replay.py F9`|合并两车共 142 个损失采样点，检查真实位移处的 EPE|
|图 10、表 4|`python paper/replay.py F10 T4`|在 trajectory.csv 的前 200 步及全部 1,000 步中分别找 loss、车辆 EPE 最低点，核对 130、131、334、992 步|
|图 14|`python paper/replay.py F14`|从 400 条记录复算 10 个场景的动态 EPE，核对 scenes.csv，生成 SVG、CSV|
|图 15|`python paper/replay.py F15`|从两种方法和真值的逐点向量生成 F15.svg 与 F15.csv，见下文|
|图 16|`python paper/replay.py F16`|提取同批 A_CG、G3、B500_CG 的误差与均时|
|图 17|`python paper/replay.py F17`|提取 P1、P2、P2+、ALL2 的静态覆盖率与动态误选率|
|图 18|`python paper/replay.py F18`|分别提取 M1/G3 与 L6/S2 两批的平均秒数|
|图 19|`python paper/replay.py F19`|提取坐标修正前十种结构的开发集记录，误差单位 mm|
|图 20|`python paper/replay.py F20`|提取回归集的原输出、ALL2、整帧与动静分组上限，单位 mm|
|图 21|`python paper/replay.py F21`|将图 14 的场景按基线减本方法的动态 EPE 排序，取两端各两个，生成 SVG、CSV。负值表示退化|
|表 1、2、5、6、15|`python paper/replay.py T1 T2 T5 T6 T15`|导出文献对比、基线配置、局部阈值、数据划分和贡献声明的原表 PNG|
|表 3|`python paper/replay.py T3`|从第一代 Argoverse 的 212 条 per-sample.csv 复算四项均值并核对 summary.json|
|表 7、8|`python paper/replay.py T7 T8`|核对两组动态、静态、整体 EPE 和平均时间，导出归档指标。完整统计核验见一键入口|
|表 9|`python paper/replay.py T9`|按 854,444 个评分点重算三类占比、误差与贡献|
|表 10、11|`python paper/replay.py T10 T11`|提取冻结 G3 对照和原控制器下的 G3、L4、L6|
|表 12、13|`python paper/replay.py T12 T13`|表 12 统一换算为 m，表 13 从 mm 汇总值计算 ALL2 相对变化|
|表 14|`python paper/replay.py T14`|提取两组数据的 A–E 选步误差，单位 mm|

### 图 15 的 12 组车辆图

[面板清单](paper/data/vehicles15.csv)逐行记录完整 AV2 场景 UUID、两帧时间戳、实例号、随机种子、视角、点数和对照值。时间戳按文本读取，避免电子表格截断精度。L、R 表示左、右两列案例，数字从上往下数。每组左图为 FastNSF，右图为 DynamicNSF。

**12 组共对应 9 个不同的车辆帧次。** L1–L4 为同一场景同一帧对的实例 19。L2 换为种子 42070，L3、L4 沿用 L1 的种子 42069，分别改为斜视和俯视。其余为侧视。案例用于展示低估和恢复现象，不用来计算独立验证集的平均改善。

L1 的场景为 `bbd19ca1-805a-3c22-8df3-cd7501aa06f3`，时间戳为 `315970664259693000` 和 `315970664359889000`。种子 42069，664 个有效点。真值、FastNSF、DynamicNSF 的平均位移依次为 1.71、0.02、1.76 m。R2 为 1.11、0.02、1.11 m。L5 为 2.08、0.03、2.28 m。

[逐点材料](paper/data/points.csv.gz)来自车身坐标复测，按有效评分掩码、普通车辆类别 19 和源帧 flow_instance_id 筛选。仅选取至少 40 个有效点且平均真实运动不低于 0.15 m 的车辆帧次。实例号是该次预处理的整数编号，不是跨场景通用的跟踪 ID。source_index 为源帧点下标，u、v 为中心化并按车辆真实运动方向旋转后的二维投影。g、a、d 各有 x、y、z 三列，分别是补偿自车运动后的真值、基线、本方法位移向量，单位 m。未打包原始道路点云或全部预测。

[绘图实现](paper/vehicles.py)对每个点的三维位移先求长度再取平均。EPE 则先将预测向量减去真值向量，再对差向量求长度并取平均。输出数值用未取整向量计算，逐组与清单对照，允许 0.000002 m 浮点差异。两幅图使用同一比例，灰色点和虚线表示真实终点与凸包，彩色点表示预测终点。重绘新增面板编号，字体、边距与原稿可有差异。
