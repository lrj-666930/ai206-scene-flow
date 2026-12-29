# DynamicNSF

[G3 多场景 Oracle 实验](docs/g3/experiments/local-stopping-oracle/README.md) · [G3 总览](docs/g3/README.md)。从 FastNSF 早停失败、G3 自适应停止、D1 扩充数据、收益标签、损失变体和 MLP 重训，到局部选时诊断。新增 20 场景中，使用真值逐实例选输出比整帧最优平均少 8.13 mm，其中动静分开贡献 6.79 mm。这是离线上限。
**[96×6 主网络轻量化实验](experiments/fastnsf-96x6/)** · [中文报告](experiments/fastnsf-96x6/FastNSF_96x6.pdf) · [结构汇总](experiments/fastnsf-96x6/summary.csv)
**AI206 · 三维场景流估计**　基于 FastNSF 的基线复现、失败诊断与自适应计算改进

[![DynamicNSF 一键复现 · 下载独立复现包](reproduction/DynamicNSF/download.svg)](https://github.com/lrj-666930/ai206-scene-flow/raw/refs/heads/main/reproduction/DynamicNSF.zip)

[直接下载 ZIP](https://github.com/lrj-666930/ai206-scene-flow/raw/refs/heads/main/reproduction/DynamicNSF.zip) · [复现说明](reproduction/DynamicNSF/README.md) · [GPU 重跑](experiments/fastnsf-96x6/README.md#gpu-重跑) · [四组原始数据](experiments/fastnsf-96x6/four_models.csv) · [96×6 实验报告](experiments/fastnsf-96x6/FastNSF_96x6.pdf)

两帧点云中，一辆车已经移动约 2 米，FastNSF 却可能预测它几乎没动。静态背景点占大多数，整帧的低误差容易掩盖这类失败。我们提出 **DynamicNSF**，让模型按需追加迭代，并允许车辆和背景选用不同轮次的预测。

## 新验证集 · 报告表 32a、32b

固定 96×6 后，在 10 个未用于选型的场景上验证，共 100 个帧对、两个种子。动态 EPE 降低 38.56%，动态 BNEPE 降低 23.61%，平均耗时减少 33.10%。静态误差有所上升。

|方法|整体 EPE (m)|动态 EPE (m)|静态 EPE (m)|动态 BNEPE|均时 (s)|P95 (s)|
|---|---:|---:|---:|---:|---:|---:|
|原始 FastNSF|0.06168|0.44118|0.04760|0.78622|0.847|1.418|
|DynamicNSF|0.05489|0.27106|0.04939|0.60061|0.566|0.835|

[补跑汇总及逐场景数据](experiments/dynamicnsf-validation10/)来自实验截图。原十场景逐帧时间戳未归档，独立包按原场景和均匀选帧规则重建清单，重跑结果单独保存。

## 开发集选型 · 报告表 32

在本轮 AV2 对照中，DynamicNSF 将动态 EPE 从 **0.4917 m 降至 0.1298 m，降低 73.60%**。平均每帧对多用约 0.069 s，P95 耗时降低 8.43%。静态误差上升，整体 EPE 增加约 0.9 mm。

| 方法 | 动态 EPE (m) ↓ | 静态 EPE (m) ↓ | 整体 EPE (m) ↓ | 平均耗时 (s) ↓ | P95 (s) ↓ | 平均迭代次数 |
|:---|---:|---:|---:|---:|---:|---:|
| 原始 FastNSF | 0.4917 | **0.0398** | **0.0549** | **0.4484** | 0.7819 | 81.0 |
| **DynamicNSF** | **0.1298** | 0.0538 | 0.0558 | 0.5169 | **0.7160** | 371.4 |

[评测清单](experiments/fastnsf-96x6/pairs.csv)覆盖 3 个场景、30 个帧对、2 个种子，每种方法 60 条记录。22 个帧对含动态点，动态 EPE 取对应 44 条记录的均值。计时设备为 RTX 4090 D。三个场景参与了网络选型，结果不能直接代表未见场景的表现。四组 CSV 中的 G3 来自另一批计时。

## 如何复现

**独立 ZIP · 从原始数据运行**　下载并解压后，无需克隆仓库。在 Linux、Python 3.12、CUDA 12.8 和支持 BF16 的 NVIDIA GPU 上，进入解压后的 DynamicNSF 目录，执行以下命令。

```bash
bash setup.sh
.gpu/bin/python reproduce.py smoke
.gpu/bin/python reproduce.py scratch
```

scratch 下载 AV2 选定扫描、重建训练轨迹、训练 MLP，再比较 FastNSF 和 DynamicNSF 并从逐点预测评分。若要沿用报告权重，把 scratch 换为 all。二选一即可。已验证 CPU 归档复核、控制器重训、部分 AV2 预处理和评分，独立包 GPU 全流程待实测。详见[复现说明](reproduction/DynamicNSF/README.md)。

**普通电脑 · 复核表 32**　登录有读取权限的 GitHub 账号，点击上方按钮并完整解压。安装 Python 3.12，Windows 双击 `verify.cmd`，macOS 或 Linux 在解压目录执行 `python3 one_click.py`。看到 `PASS` 后打开 `DynamicNSF_table32.csv`。无需 GPU、联网下载点云或安装第三方包。

已有完整仓库时，在仓库根目录执行：

```bash
python reproduction/DynamicNSF/one_click.py
```

脚本核对 1,260 条运行记录和决策文件中的预测哈希，从逐次指标重新汇总表 32。误差来自已保存的逐帧评分，耗时沿用原始记录。该步骤不从点云重新推理。

**可选 · 完整仓库重跑所有网络结构**　按[环境说明](experiments/l6-speed6-20261220/README.md)与[数据清单](experiments/fastnsf-96x6/pairs.csv)准备 Linux、支持 BF16 的 GPU 和三个场景的 AV2 H5 文件。保留完整仓库中的 L6 权重和 ALL2 代码。在仓库根目录执行以下命令，将两个路径分别替换为数据目录和一个尚不存在的输出目录。

```bash
python experiments/fastnsf-96x6/rerun.py /path/to/h5 /path/to/new_output
```

此命令运行整组结构对照，输出见 `final3/architectures` 和 `final3/profile.csv`。原始点云与逐点预测不在表格复现包内。更换 GPU 或重建距离场可能改变精度和耗时。原实验脚本已运行，路径适配入口的验证范围见[实验说明](experiments/fastnsf-96x6/README.md)。

## DynamicNSF 如何工作

最终配置为 **L6 + BF16 + ALL2（96×6）**。G3 是其中负责自适应迭代与 GPU 加速的阶段性方案。FastNSF 主网络对每个帧对单独优化，MLP 控制器用真值构造的收益标签离线训练，推理时不读取真值。

| 组成 | 在流程中的作用 | 代码与结果 |
|---|---|---|
| MLP 自适应迭代 | 原早停触发时，用 19 维特征估计追加收益。160 轮预测收益超过 0.05 m 时追加最多 160 轮，总上限 500 轮。M1 跳过追加期间的重复决策。 | [初版控制器](experiments/fastnsf-adaptive-20261209/) · [M1](experiments/fastnsf-mlp-opt-20261210/) |
| CUDA Graph | 记录并重放重复的 GPU 操作，减少每轮 CPU 调度与同步开销。 | [G1—G3](experiments/fastnsf-mlp-gpu-20261213/) |
| L6 | 在原距离场损失上加入局部运动一致性约束和疑似静态点运动惩罚，权重为 0.05 和 0.005。导出仍按原距离场损失选取。 | [权重扫描](experiments/l6-speed6-20261220/sweep/summary.csv) · [控制器复训](experiments/l6-speed6-20261220/refit/summary.csv) |
| BF16（S2） | 在主网络前向传播中启用混合精度，降低每轮计算成本。 | [六组实测](experiments/l6-speed6-20261220/summary.csv) |
| ALL2 | 第 40 轮按网格判断是否保留第 20 轮可导出的结果。最终位移较大时撤销早期选择。只改变输出选取，不减少实际迭代。 | [Oracle 上限](experiments/s2-all2-20261220/Oracle_S2/summary.csv) · [P1 至 P2+](experiments/s2-all2-20261220/LocalP12/summary.csv) · [ALL2](experiments/s2-all2-20261220/LocalRelax/summary.csv) |
| 96×6 主网络 | 将主网络从 8 层、每层 128 个神经元改为 6 层、每层 96 个神经元，保留原 32/16 控制器。该结构在本轮对照中动态 EPE 最低，112×8 的整体 EPE 最低。 | [表 31 结构对照，单位 mm](experiments/fastnsf-96x6/summary.csv) · [分段计时](experiments/fastnsf-96x6/profile.csv) |

## 报告导航

| 章节 | 复核入口 |
|---|---|
| 第 3—4 章 · 基线与失败诊断 | [原论文 212 个样本](docs/fastnsf/paper-table2/README.md) · [车辆 81 与 52](docs/fastnsf/results/failure-analysis/) |
| 第 6.1—6.5 节 · 早停、控制器与 G3 | [五组对照](experiments/fastnsf-graph-controls-20261213/) · [主场景 CPU 复评](reproduction/table10_cpu/) · [G3 独立留出验证](experiments/g3-heldout-av2-20261216/) |
| 第 6.6 节 · 训练数据与收益标签 | [D1 训练场景](docs/g3/experiments/data-generalization/d1) · [收益标签对照](docs/g3/experiments/reward-label-ablation) |
| 第 6.7 节 · 表 13—20 | [L6 与 S1—S3](experiments/l6-speed6-20261220/) · [中文报告](experiments/l6-speed6-20261220/FastNSF_L6_S2.pdf) |
| 第 6.8 节 · 表 21—29 | [S2 到 ALL2](experiments/s2-all2-20261220/) · [中文报告](experiments/s2-all2-20261220/S2_to_ALL2.pdf) |
| 第 6.9—6.10 节 · 表 30—32 | [主网络轻量化](experiments/fastnsf-96x6/) · [最终对照](experiments/fastnsf-96x6/four_models.csv) |

**解读范围**　G3 在三个独立留出场景中相对 A_CG 的动态前景误差降低了 38.2%，整体 EPE 从 0.0600 m 升至 0.0718 m。该验证只针对冻结的 G3。ALL2 在后续 15 对回归数据上主要改善了静态误差，动态 EPE 略有上升。不同批次的计时和评分范围存在差异，请在各自对照组内比较。

[39 份历史控制器的 SHA-256 清单](docs/g3/models.sha256)供核对外部权重，仓库未包含这 39 份文件。最终方案的[控制器权重](experiments/l6-speed6-20261220/E_mlp.pkl)已随代码提供。

## 历史实验与复现材料

<details>
<summary>展开 G3 一键复现、CUDA Graph、MLP 和早期方案</summary>

### G3 阶段复现

[全新 GPU 独立验证、运行命令与证据](reproduction/fresh_gpu_verification_20261217/README.md) · [报告表图复现索引](reproduction/fresh_gpu_verification_20261217/report_index.csv)

[G3 实验总览](docs/g3/README.md) · [第二阶段 R0–R5 收益标签对照](docs/g3/experiments/reward-label-ablation/README.md)

从 FastNSF 的早停失败案例出发，G3 尝试判断继续优化是否值得。D1 扩充场景后，追加更频繁，整体误差也上升。第二阶段固定 FastNSF 和控制器结构，比较动态收益、三类等权收益和静态退化惩罚。第三阶段 DT Loss 改动仍属研究计划。

**[D1 训练场景扩展实验](docs/g3/experiments/data-generalization/d1/README.md)**　从 2 场景 24 对扩至 10 场景 120 对。同一张 RTX 4090 D、3 个独立场景 15 对上，整体 EPE 从 0.05831 升至 0.06451 m，FD 从 0.19868 升至 0.21402 m，平均每对多用 0.060 s。D1 为三个训练种子的均值。[对照图](docs/g3/experiments/data-generalization/d1/results/comparison.png) · [复算](docs/g3/experiments/data-generalization/d1/REPRODUCE.md)

**独立场景验证（3 个新场景）**　[CPU 一键复核](experiments/g3-heldout-av2-20261216/CPU.md) · [预测与决策下载](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/g3-heldout-av2-20261216) · [实测结果](experiments/g3-heldout-av2-20261216/results/summary.csv) · [GPU 重跑](experiments/g3-heldout-av2-20261216/README.md)

**[① 下载 G3 一体包](https://github.com/lrj-666930/ai206-scene-flow/releases/download/fastnsf-reproduce-20261213/FastNSF_G3.zip) · [② 中文复现教程](reproduction/README.md) · [③ 五组结果表](reproduction/G3_summary.csv)**

在 31 个帧对的同批 GPU 对照中，G3 相对 A_CG 将动态 EPE 从 0.4211 m 降至 0.2335 m，相对 B500_CG 将平均耗时从 1.295 s 降至 0.933 s。G3 一体包只覆盖这一阶段。

- **普通电脑复核精度**　登录有仓库权限的账号，下载并解压 FastNSF_G3.zip。安装 Python 3.12，进入 G3 文件夹，双击 verify.cmd 或执行 `python one_click.py`。首次会下载约 1.36 GB 示例数据。看到 PASS 后打开 `runtime/G3_summary.csv`，第一行即 G3。时间列沿用原 RTX 4090 D 记录。
- **GPU 重跑并测速**　按教程配置 Linux 与 CUDA 环境后执行 `python one_click.py --gpu`，同时运行 G3 和四个对照。无需旧服务器或重新训练模型。

---

### FastNSF 一键复现

**[中文教程与一键入口](reproduction/README.md) · [下载复现包](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-reproduce-20261213) · [查看 CPU 复算结果](reproduction/checked_metrics.csv)**

下载 FastNSF_reproduce.zip 放到源码的 reproduction 目录。安装 Python 3.12，进入该目录双击 verify.cmd 或执行 python one_click.py。首次需联网获取示例点云。普通电脑可复核六批 3,844 条运行记录，另可选复算粗算精修的 2,068 份预测。GPU 测速请按教程单独运行。

|历史实验|代码与说明|直接查看|
|---|---|---|
|少点粗算到全点精修|[实验目录](experiments/fastnsf-coarse-fine-20261211/README.md)|[结果](experiments/fastnsf-coarse-fine-20261211/artifacts/report/少点到全点实验报告.pdf)|
|MLP 64/32|[实验目录](experiments/fastnsf-mlp-width-20261212/README.md)|[结果](experiments/fastnsf-mlp-width-20261212/artifacts/64_32对照表.csv)|
|MLP 24/12|[实验目录](experiments/fastnsf-mlp-width24-20261212/README.md)|[结果](experiments/fastnsf-mlp-width24-20261212/artifacts/24_12对照表.csv)|
|首次 160 后续 80 等追加窗口|[实验目录](experiments/fastnsf-mlp-budget-20261212/README.md)|[结果](experiments/fastnsf-mlp-budget-20261212/artifacts/追加轮数对照表.csv)|
|提高追加门槛|[实验目录](experiments/fastnsf-mlp-threshold-20261213/README.md)|[结果](experiments/fastnsf-mlp-threshold-20261213/artifacts/追加门槛对照表.csv)|

---

<!-- fastnsf-graph-controls-20261213 -->
### FastNSF 五组 CUDA Graph 对照实验

[实验目录与复现](experiments/fastnsf-graph-controls-20261213/README.md) · [中文五组对照表](experiments/fastnsf-graph-controls-20261213/CUDA图五组对照.csv) · [逐帧配对结果](experiments/fastnsf-graph-controls-20261213/配对结果.csv) · [新增对照代码](experiments/fastnsf-graph-controls-20261213/code/controls.py)

同一场景、同一块 RTX 4090 D，均使用 CUDA Graph。原始早停 A_CG、学习式自适应 G3、固定 500 轮 B500_CG 的平均耗时分别为 0.340、0.933、1.295 秒，动态 EPE 分别为 0.4211、0.2335、0.2037 米。

<!-- fastnsf-mlp-gpu-20261213 -->
### FastNSF M1 GPU 加速实验（G1～G3）

[实验说明与复现](experiments/fastnsf-mlp-gpu-20261213/README.md) · [中文对照表](experiments/fastnsf-mlp-gpu-20261213/artifacts/GPU加速对照表.csv) · [分步加速与分组结果](experiments/fastnsf-mlp-gpu-20261213/artifacts/逐步加速与分组.csv) · [G3 代码](experiments/fastnsf-mlp-gpu-20261213/accelerated.py)

本轮 RTX 4090 D 单场景实测，G3 将同批 M1 的平均耗时从 2.441 秒降至 0.929 秒，节省 61.93%。预测逐点一致，动态 EPE 均为 0.2335 米，均救回 13/19 个可恢复组合。建图时间已计入。

<!-- fastnsf-mlp-opt-20261210 -->
### FastNSF MLP 优化实验（M0～M4）

[实验目录与中文报告](experiments/fastnsf-mlp-opt-20261210/README.md) · [PDF](experiments/fastnsf-mlp-opt-20261210/artifacts__report__MLP优化实验报告.pdf) · [汇总 CSV](experiments/fastnsf-mlp-opt-20261210/artifacts__report__summary.csv) · [完整交付包与452份预测](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-mlp-opt-20261210)

报告16页、11张图，逐步解释M1～M4的改动、实测收益与代价。M1保持M0逐点预测一致，平均耗时由2.119秒降至1.749秒；当前结论仅针对本轮已研究的测试场景。


**新增实测：[FastNSF 学习式自适应迭代实验](experiments/fastnsf-adaptive-20261209/README.md)** · 4场景、126条完整轨迹、780次实际对照；包含小模型、12页图文报告、图表和CSV。树模型/MLP相对固定500次省时约32.3%/15.9%，同时动态误差增加，尚未保持统一延长的精度。

[直接看PDF报告](experiments/fastnsf-adaptive-20261209/artifacts__report__实验报告.pdf) · [迭代次数分布图](experiments/fastnsf-adaptive-20261209/artifacts__report__02_iterations.png) · [汇总CSV](experiments/fastnsf-adaptive-20261209/artifacts__report__summary.csv)

</details>

<details>
<summary>展开 FastNSF、SeFlow、MUSA 适配及双车失败诊断</summary>

3D 场景流估计为源点云的每个点预测到下一帧的三维位移。本项目先复现基线，再用 AV2 点云观察车辆运动漏估、诊断早停和输出选择，最后在新场景检验精度与耗时。两位组员分别负责 **FastNSF 的复现与诊断**、**SeFlow 的权重评估、数据审计与适配**。

| 实验 | 回答的问题 | 关键发现 | 报告与证据 |
|---|---|---|---|
| FastNSF · ICCV 2023 表 2 | 第一代 Argoverse 的全点云结果能复现到什么程度？ | 212/212，样本等权 EPE 0.069780 m，论文为 0.071 m | [论文对照与重跑](docs/fastnsf/paper-table2/README.md) · [逐样本表](docs/fastnsf/paper-table2/per-sample.csv) |
| FastNSF 与 SeFlow · AV2 demo val | 两套基线在同一评分输入下表现如何？ | 单场景 31 对均完成；用同一真值复评归档预测后，点加权 EPE 为 0.092495 / 0.030830 m | [FastNSF 总览](docs/fastnsf/README.md) · [SeFlow 总览](docs/seflow/README.md) · [统一评分表](docs/seflow/results/SUMMARY.md) |
| SeFlow · MUSA 适配 | 官方权重能否在 MTT S4000 上评估？ | 已有单场景 40 帧先导和四场景 134 帧阶段结果，全量验证尚未确认 | [阶段报告与对照](experiments/seflow-musa/2026-11-24/README.md) |
| 双车失败诊断 | 近零预测能否复算？延迟早停是否有帮助？ | 两例旧预测均可复算；固定快照七档重跑共 14 次，改善幅度随车辆而异 | [失败分析](docs/fastnsf/results/failure-analysis/README.md) · [七档图表](docs/fastnsf/results/failure-analysis/vehicle-patience-replay/README.md) |
| 车身重叠与最近邻 | 匹配歧义是否足以解释旧失败？ | 观察到同车错误位置近邻；沿真值方向的损失切片未显示零流局部最低点 | [几何诊断与完整证据](docs/fastnsf/results/failure-analysis/overlap-study-20261206/README.md) |
| 五档扫描与新场景验证 | 放宽早停的精度收益和时间代价能否迁移？ | 三个新场景的平均 FD 均下降，整体点加权 EPE 上升 | [旧 31 对五档](docs/fastnsf/results/failure-analysis/patience-sweep/README.md) · [新 15 对](docs/fastnsf/results/cross-scene-validation/README.md) · [误差拆解](docs/fastnsf/results/cross-scene-validation/decomposition.md) |
| 车辆 81 · 原快照 1000 步 | 更准的车辆预测何时出现，原规则会选哪一步？ | 第 131 步在旧停止前已改善；1000 步按原规则选第 992 步，EPE 0.125176 m | [轨迹、配置与复算](docs/fastnsf/results/failure-analysis/vehicle81-full-trajectory/README.md) |

### 方法调研与基线选择

FastNSF 逐对拟合神经运动场，通过目标点云的距离变换计算几何损失。无需预训练权重，适合做固定初态的优化过程分析。SeFlow 使用发布权重一次前向预测场景流，自监督训练利用动态场景结构，提供一条与逐对优化不同的基线路线。团队以作者代码复现 FastNSF 表 2，在 AV2 上复用 OpenSceneFlow 的数据与评分工具。方法背景、具体版本及代码改动见 [FastNSF 作者实现与评估说明](docs/fastnsf/paper-table2/README.md)、[FastNSF AV2 实现](docs/fastnsf/README.md)和 [SeFlow 代码与权重审计](docs/seflow/README.md)。

### 原论文复现与 AV2 基线

- **第一代 Argoverse。** 用作者发布的预处理全点云测试归档，逐文件核验 212 份样本，在 V100 32 GB 先验收 3 对再跑全量。作者评价器按样本等权，实测 EPE **0.069780 m**、Acc5 **81.0544%**、Acc10 **90.8606%**、角误差 **0.282129 rad**。论文对应值为 0.071 m、80.05%、90.71%、0.289 rad。 [版本、数据和重跑命令](docs/fastnsf/paper-table2/README.md)
- **AV2 demo val。** 两种方法在同一场景完成 31 对。统一评分采用 FastNSF H5 真值、类别与计分掩码，FastNSF / SeFlow 的 Three-way EPE 为 **0.197278 / 0.070167 m**，Mean Dynamic BNEPE 为 **0.656426 / 0.310174**（无单位）。SeFlow 原评估 Three-way 为 **0.072151 m**，单独留档。模型实际读取的 SeFlow 目标点云和权重训练帧级排除仍待核验，两种方法的原计时条件也不同。 [统一表与原指标](docs/seflow/results/SUMMARY.md) · [逐对对齐](docs/seflow/results/pair-alignment.json) · [训练重叠审计](docs/seflow/configs/training_overlap_audit.json)
- **SeFlow 论文设置相关适配。** 官方权重在 MTT S4000 的先导和部分验证属于不同批次。四场景结果的论文参考值及可比范围见[阶段对照](experiments/seflow-musa/2026-11-24/comparison.md)。

### AV2 失败案例与原因分析

两辆车的旧预测接近静止，真值位移约 2 m。归档复算把预测、点索引和车辆掩码对齐，车辆 81 和 52 的平均三维 EPE 分别约 **2.035 m**（753 点）和 **2.031 m**（630 点）。[车辆 81 案例卡](docs/fastnsf/results/failure-vehicle-81.md) · [车辆 52 复算](docs/fastnsf/results/failure-analysis/vehicle-52-metrics.json) · [两例原图和复算流程](docs/fastnsf/results/failure-analysis/README.md)

按原顺序到第 19 对的共享初态 A/B 重现了车辆 81 的近零预测，patience 10 → 50 使 EPE 从 **2.003946 降到 0.663165 m**。最新版双车图来自两份固定快照各独立跑七档。车辆 52 的 10 → 20 从 **2.037710 降到 0.069063 m**。下图只评价两辆车的固定车辆点。[同初态 A/B 与七档重跑证据](docs/fastnsf/results/failure-analysis/vehicle-patience-replay/README.md)

![车辆 81 和 52 的固定快照七档重跑](docs/fastnsf/results/failure-analysis/vehicle-patience-replay/vehicle-patience.png)

在独立的 RTX 4080 SUPER 实验中，**点云叠加与最近邻**检查源点会匹配到车身何处；**损失切片**比较沿真值方向的精确近邻和距离变换代价；**六条新初始化轨迹及早停回放**检查早停是否会截断恢复运动；**24 组可控平移**检验只复制和平移车身点时是否仍有歧义。观察到的车身重叠与同车错位匹配可能影响优化，其是否直接导致旧失败仍待验证。该实验的早停数字来自离线回放，新初始化与距离图也不同于旧 V100 快照。 [叠加图、损失切片、回放与平移证据](docs/fastnsf/results/failure-analysis/overlap-study-20261206/README.md)

### 改动、验证与代价

1. **旧场景选参。** 对 31 对逐对共享初态，测试五档 patience。按既定误差与耗时规则选出候选 50。相对 10，帧对等权 FD 从 **0.512995 降到 0.243264 m**，平均优化多 **2.120389 s/对**。 [配置、散点图和表](docs/fastnsf/results/failure-analysis/patience-sweep/README.md)
2. **新场景验证。** 预先冻结三个验证场景各五对，在 V100 32 GB 上完成 30 次运行。10 → 50 的帧对等权 FD 为 **0.338282 → 0.154729 m**（14 对改善、1 对退化）；整体点加权 EPE 为 **0.053009 → 0.062816 m**，GPU 优化循环平均多 **4.523531 s/对**。 [清单、配置和结果](docs/fastnsf/results/cross-scene-validation/README.md)
3. **解释整体误差。** 对同一批 **854,444** 个点分解。按点加权，FD 改善贡献 **−0.010322 m**，FS 退化贡献 **+0.001358 m**，占 **83.60%** 的 BS 退化贡献 **+0.018772 m**，合计净增 **+0.009807 m**。静态背景点的数量和误差涨幅解释了整体结果。 [逐点口径、场景及帧对贡献](docs/fastnsf/results/cross-scene-validation/decomposition.md)
4. **把停止与输出选择分开。** 车辆 81 从原第 19 对快照关闭早停跑 1000 步，前 200 步与原 70 档一致。旧规则导出第 130 步（**0.663165 m**）；第 131 步已更准（**0.499337 m**），但全场景 loss 更高。1000 步中，第 334 步的 **0.042745 m** 是事后用真值找到的最低车辆 EPE，按原全场景 loss 规则实际会选第 992 步（**0.125176 m**）。 [双轨迹图和逐步 CSV](docs/fastnsf/results/failure-analysis/vehicle81-full-trajectory/README.md)

### 复现与证据入口

| 步骤 | 入口 |
|---|---|
| 环境、版本、数据预处理 | [FastNSF 表 2](docs/fastnsf/paper-table2/README.md) · [FastNSF AV2 环境与数据](docs/fastnsf/README.md) · [SeFlow 配置及来源](docs/seflow/README.md) |
| 实际运行配置 | [FastNSF AV2 基线](docs/fastnsf/configs/full.yaml) · [SeFlow demo](docs/seflow/configs/effective_eval_config.yaml) · [跨场景](docs/fastnsf/results/cross-scene-validation/config.yaml) |
| 离线复算与制图 | [FastNSF 归档复算](docs/fastnsf/scripts/recompute_archive.sh) · [FastNSF 图表脚本](docs/fastnsf/scripts/plot_predictions.py) · [SeFlow 归档复算](docs/seflow/scripts/evaluate_saved.py) · [统一评分](docs/seflow/scripts/compare_predictions.py) |
| 原始预测、日志和快照 | [FastNSF 基线保管与交接](docs/fastnsf/README.md) · [车辆诊断证据索引](docs/fastnsf/results/failure-analysis/evidence-index.csv) · [跨场景归档索引](docs/fastnsf/results/cross-scene-validation/evidence.json) · [车辆 81 全轨迹索引](docs/fastnsf/results/failure-analysis/vehicle81-full-trajectory/README.md) · [SeFlow 私有 Release](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/seflow-evidence-20261117) |

标记为 Windows 或 AutoDL 的材料由对应实验负责人交付，领取后按索引校验 SHA-256。具备仓库权限的读者可直接下载 SeFlow Release 的证据包，助教可联系负责人开通访问。代码与权重来源、团队修改见两种方法的说明。新增实验沿用[记录模板](docs/experiment-template.md)，通过工作分支和 PR 审阅。


[双车互补基线对照](docs/seflow/results/vehicle-comparison/README.md) · 对同一批计分点复算归档预测，SeFlow 在车辆 81 和 52 上的 EPE 分别为 0.244 m 和 0.125 m。结论限于这两个 FastNSF 失败案例，两组结果均来自归档。


</details>
