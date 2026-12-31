## 终稿 21 张图和 15 张表的复现命令

环境为 Python 3.12 标准库。在仓库根目录执行，保留同级的 reproduction/DynamicNSF.zip。独立包请按包内 README 运行。以下命令不下载 AV2，也不调用 GPU。输出在当前目录的 `paper_results/`，可用 `--out 新目录` 另存。CSV 中的时间沿用归档设备的实测结果。

- 一次处理全部图表：`python reproduction/DynamicNSF/paper/replay.py`
- 只复算逐车位移并重绘图 15：`python reproduction/DynamicNSF/paper/replay.py F15`
- 同时核对图 10、表 4：`python reproduction/DynamicNSF/paper/replay.py F10 T4`

SVG 从数据重绘，可用浏览器打开。PNG 是终稿原图或原表的归档副本。CSV 按下表说明重新统计或从归档提取。文献、示意图与团队分工只导出已校验的原稿。主实验重新推理、历史消融核验分别见复现说明和消融索引。

|终稿|运行命令|输入与产物|
|---|---|---|
|图 1、6、11、12、13|`python reproduction/DynamicNSF/paper/replay.py F1 F6 F11 F12 F13`|距离场、重叠与方法示意图，导出 PNG|
|图 2、3|`python reproduction/DynamicNSF/paper/replay.py F2 F3`|按 figure-evidence.json 核对首次归档的实例、点数、预测、真值与 EPE，导出 PNG 和 CSV。未用后续耐心值实验代替首次结果|
|图 4|`python reproduction/DynamicNSF/paper/replay.py F4`|车辆 81、52 的七档耐心值，检查 vehicles.csv 的 14 个组合，导出逐车耗时和误差|
|图 5|`python reproduction/DynamicNSF/paper/replay.py F5`|按耐心值汇总 per-frame.csv 的 155 条记录，对照五档均时和 FD|
|图 7|`python reproduction/DynamicNSF/paper/replay.py F7`|将 753 个点的四列最近邻距离分别排序，生成累计分布|
|图 8|`python reproduction/DynamicNSF/paper/replay.py F8`|检查 24 组可控平移的真值对齐结果及 2 m 示例|
|图 9|`python reproduction/DynamicNSF/paper/replay.py F9`|合并两车共 142 个损失采样点，检查真实位移处的 EPE|
|图 10、表 4|`python reproduction/DynamicNSF/paper/replay.py F10 T4`|在 trajectory.csv 的前 200 步及全部 1,000 步中分别找 loss、车辆 EPE 最低点，核对 130、131、334、992 步|
|图 14|`python reproduction/DynamicNSF/paper/replay.py F14`|从 400 条记录复算 10 个场景的动态 EPE，核对 scenes.csv，生成 SVG、CSV|
|图 15|`python reproduction/DynamicNSF/paper/replay.py F15`|从两种方法和真值的逐点向量生成 F15.svg 与 F15.csv，见下文|
|图 16|`python reproduction/DynamicNSF/paper/replay.py F16`|提取同批 A_CG、G3、B500_CG 的误差与均时|
|图 17|`python reproduction/DynamicNSF/paper/replay.py F17`|提取 P1、P2、P2+、ALL2 的静态覆盖率与动态误选率|
|图 18|`python reproduction/DynamicNSF/paper/replay.py F18`|分别提取 M1/G3 与 L6/S2 两批的平均秒数|
|图 19|`python reproduction/DynamicNSF/paper/replay.py F19`|提取坐标修正前十种结构的开发集记录，误差单位 mm|
|图 20|`python reproduction/DynamicNSF/paper/replay.py F20`|提取回归集的原输出、ALL2、整帧与动静分组上限，单位 mm|
|图 21|`python reproduction/DynamicNSF/paper/replay.py F21`|将图 14 的场景按基线减本方法的动态 EPE 排序，取两端各两个，生成 SVG、CSV。负值表示退化|
|表 1、2、5、6、15|`python reproduction/DynamicNSF/paper/replay.py T1 T2 T5 T6 T15`|导出文献对比、基线配置、局部阈值、数据划分和贡献声明的原表 PNG|
|表 3|`python reproduction/DynamicNSF/paper/replay.py T3`|从第一代 Argoverse 的 212 条 per-sample.csv 复算四项均值并核对 summary.json|
|表 7、8|`python reproduction/DynamicNSF/paper/replay.py T7 T8`|核对两组动态、静态、整体 EPE 和平均时间，导出归档指标。完整统计核验见一键入口|
|表 9|`python reproduction/DynamicNSF/paper/replay.py T9`|按 854,444 个评分点重算三类占比、误差与贡献|
|表 10、11|`python reproduction/DynamicNSF/paper/replay.py T10 T11`|提取冻结 G3 对照和原控制器下的 G3、L4、L6|
|表 12、13|`python reproduction/DynamicNSF/paper/replay.py T12 T13`|表 12 统一换算为 m，表 13 从 mm 汇总值计算 ALL2 相对变化|
|表 14|`python reproduction/DynamicNSF/paper/replay.py T14`|提取两组数据的 A–E 选步误差，单位 mm|

### 图 15 的 12 组车辆图

[面板清单](data/vehicles15.csv)逐行记录完整 AV2 场景 UUID、两帧时间戳、实例号、随机种子、视角、点数和对照值。时间戳按文本读取，避免电子表格截断精度。L、R 表示左、右两列案例，数字从上往下数。每组左图为 FastNSF，右图为 DynamicNSF。

**12 组共对应 9 个不同的车辆帧次。** L1–L4 为同一场景同一帧对的实例 19。L2 换为种子 42070，L3、L4 沿用 L1 的种子 42069，分别改为斜视和俯视。其余为侧视。案例用于展示低估和恢复现象，不用来计算独立验证集的平均改善。

L1 的场景为 `bbd19ca1-805a-3c22-8df3-cd7501aa06f3`，时间戳为 `315970664259693000` 和 `315970664359889000`。种子 42069，664 个有效点。真值、FastNSF、DynamicNSF 的平均位移依次为 1.71、0.02、1.76 m。R2 为 1.11、0.02、1.11 m。L5 为 2.08、0.03、2.28 m。

[逐点材料](data/points.csv.gz)来自车身坐标复测，按有效评分掩码、普通车辆类别 19 和源帧 flow_instance_id 筛选。仅选取至少 40 个有效点且平均真实运动不低于 0.15 m 的车辆帧次。实例号是该次预处理的整数编号，不是跨场景通用的跟踪 ID。source_index 为源帧点下标，u、v 为中心化并按车辆真实运动方向旋转后的二维投影。g、a、d 各有 x、y、z 三列，分别是补偿自车运动后的真值、基线、本方法位移向量，单位 m。未打包原始道路点云或全部预测。

[绘图实现](vehicles.py)对每个点的三维位移先求长度再取平均。EPE 则先将预测向量减去真值向量，再对差向量求长度并取平均。输出数值用未取整向量计算，逐组与清单对照，允许 0.000002 m 浮点差异。两幅图使用同一比例，灰色点和虚线表示真实终点与凸包，彩色点表示预测终点。重绘新增面板编号，字体、边距与原稿可有差异。
