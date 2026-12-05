# AI206 场景流估计

**[FastNSF 原论文表 2 复现](docs/fastnsf/paper-table2/README.md)** · ICCV 2023 Argoverse 全点云 Ours，212/212 样本完成。包含论文对照、逐样本证据和重跑命令。论文复现成功：我们的指标与论文原文的相差不大。

两人小组分别负责 FastNSF 和 SeFlow。两种方法都已完成 **AV2 Sensor demo val 单场景、31 对帧**，成功 31 对、失败 0 对。场景为 25e5c600-36fe-3245-9cc0-40ef91620c22，帧清单一致，纳秒时间戳保持精确字符串。归档预测已通过 CPU 复算，真值仅用于评价、绘图和事后诊断。

- [FastNSF 在 AV2 上的失败案例分析](docs/fastnsf/results/failure-analysis/README.md) — 从两辆车的失败案例出发，记录旧结果复算和车辆 81 的早停对照实验。
- [FastNSF 早停耐心值对照](docs/fastnsf/results/failure-analysis/patience-sweep/README.md) — 31 对的耗时与 FD 权衡。
- [双车七档快照重跑](docs/fastnsf/results/failure-analysis/vehicle-patience-replay/README.md) — 车辆 81、52 的七档 EPE 和耗时。

| 方法 | 已完成工作 | 当前限制 |
|---|---|---|
| FastNSF | 独立环境验证、首对验收、31 对逐对优化、预测导出、指标、3 张图与两例失败分析 | 重新 GPU 优化可能波动；预测尚需负责人交付 |
| SeFlow | 31 对推理与捕获、原指标复算、9 张图、两例失败分析、源码审计与同真值复评 | 权重训练帧级排除、预处理差异原因及目标点云证据待补 |

## 先查看成果

| 入口 | FastNSF | SeFlow |
|---|---|---|
| 数据清单与设置（A1） | [31 对清单](docs/fastnsf/manifest.csv) · [数据来源与校验](docs/fastnsf/configs/data-settings.json) | [31 对清单](docs/seflow/manifest.csv) · [数据及设置审计](docs/seflow/README.md) |
| 环境与运行（A2、B1） | [环境、准备和运行命令](docs/fastnsf/README.md) · [实际配置](docs/fastnsf/configs/full.yaml) | [环境、运行和复算说明](docs/seflow/README.md) · [实际配置](docs/seflow/configs/effective_eval_config.yaml) |
| 指标与开销（A3） | [原结果表](docs/fastnsf/results/SUMMARY.md) · [逐对结果](docs/fastnsf/results/per-pair.csv) | [统一评价表](docs/seflow/results/SUMMARY.md) · [原指标](docs/seflow/results/seflow-original-metrics.json) · [逐帧原记录](docs/seflow/results/per_frame_metrics.csv) |
| 可视化（A4） | [典型图](docs/fastnsf/figures/typical_315966105460328000_315966105559861000.png) · [全部图](docs/fastnsf/figures/) | [参考图](docs/seflow/figures-original/reference_sample_00.png) · [全部图](docs/seflow/figures-original/) |
| 失败分析（A4） | [两例及解释](docs/fastnsf/README.md) · [误差证据](docs/fastnsf/results/figure-evidence.json) | [两例及解释](docs/seflow/README.md) · [ROI 数字](docs/seflow/results/failure_cases.json) · [实例核验](docs/seflow/results/failure-audit.json) |
| 复算与制图（B1、R1） | [临时副本复算脚本](docs/fastnsf/scripts/recompute_archive.sh) · [复算验收](docs/fastnsf/results/recompute-check.json) · [制图](docs/fastnsf/scripts/plot_predictions.py) | [原分数复算](docs/seflow/scripts/evaluate_saved.py) · [逐点核验与同真值复评](docs/seflow/scripts/compare_predictions.py) · [原出图脚本](docs/seflow/scripts/audit_figures.py) |

## 结果摘要与可比范围

### 原始评估记录

以下分别来自两种方法的原归档。SeFlow 原真值与 FastNSF H5 有差异，保留来源数字供追溯，这两行不据此作直接精度结论。

| 方法与口径 | 点加权 EPE ↓ (m) | Three-way EPE ↓ (m) | FD ↓ (m) | FS ↓ (m) | BS ↓ (m) | Mean Dynamic BNEPE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| FastNSF · 原归档真值 | 0.092495 | 0.197278 | 0.520591 | 0.057877 | 0.013368 | 0.656426 |
| SeFlow · 原捕获真值 | 0.035102 | 0.072151 | 0.152733 | 0.055318 | 0.008401 | 0.310316 |

### 统一真值与掩码复评

两行采用同一套固定提交的评价器、同一源点、FastNSF H5 真值、类别、有效标记和实际计分掩码。SeFlow 使用保存的原预测重新评分。该表支持这批归档预测在相同评分输入下的直接精度比较。SeFlow NPZ 未保存模型实际读取的目标点云，因此统一模型输入后重新推理仍待核验。[完整复评数值](docs/seflow/results/comparison.json) · [逐对对齐证据](docs/seflow/results/pair-alignment.json)

| 方法与口径 | 点加权 EPE ↓ (m) | Three-way EPE ↓ (m) | FD ↓ (m) | FS ↓ (m) | BS ↓ (m) | Mean Dynamic BNEPE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| FastNSF | 0.092495 | 0.197278 | 0.520591 | 0.057877 | 0.013368 | 0.656426 |
| SeFlow · 同真值复评 | 0.030830 | 0.070167 | 0.152779 | 0.055514 | 0.002207 | 0.310174 |

- 点加权 EPE 是全部 1,033,405 个有效评价点的三维端点 L2 误差均值，单位米。
- Three-way EPE 先在帧间平均前景动态 FD、前景静态 FS、背景静态 BS 三个分项，再对三项等权平均，单位米。
- Mean Dynamic BNEPE 是无单位的动态归一化端点误差。按评价器对整个子集累计类别/运动幅度桶、归一化并平均观测到的桶和类别，未简单平均逐帧 BNEPE。
- 评价范围为源点 XY 半径 ≤35 m，叠加有效性、非 NaN 与去地面后的 eval_mask。WHEELED_VRU 动态分数为 N/A，BACKGROUND 仅累计静态桶。[FastNSF 桶计数](docs/fastnsf/results/speed-buckets.csv) · [各方法分类结果](docs/seflow/results/comparison.json)

FastNSF 在 V100 32 GB 上逐对优化均值 0.873 s/对，整轮墙钟 55.920 s。SeFlow 在共享 RTX 2080 Ti 上，排除前 5 对后的去地面处理、前向和拆包均值 49.733 ms/对，含加载、评价和导出的整轮墙钟 20.271 s。硬件、预热与计时边界不同，分别报告，不能据此计算同条件加速比。[FastNSF 开销](docs/fastnsf/results/metrics.json) · [SeFlow 计时](docs/seflow/configs/timing.json)

## 获取数据、预测和复算（B1、R1）

**公开数据与真值。** 使用固定修订的 OpenSceneFlow demo-data-v2.zip，提取目标场景与 val 索引。FastNSF 数据准备保留全场景 157 帧顺序，仅将清单源帧写入评价索引。获取、校验和执行命令见方法说明。[数据准备](docs/fastnsf/README.md) · [下载脚本](docs/fastnsf/scripts/fetch_scene.py) · [子集核验脚本](docs/fastnsf/scripts/prepare_subset.py)

**SeFlow 归档预测。** 有团队私有仓库访问权限的队友和助教可从 Release 的 Assets 下载 seflow-evidence-20261117.zip，其中含 31 份 NPZ 及原对应真值、mask、源码、日志和图。尚无权限的助教需由负责人授权。ZIP SHA-256 与领取步骤写在方法说明。[私有证据 Release](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/seflow-evidence-20261117) · [领取与复算说明](docs/seflow/README.md)

**FastNSF 归档预测。** 完整副本在 Windows 的 D:\3D\fastnsf-results-full-20261117 与 AutoDL 的 /root/autodl-tmp/ai206-scene-flow/runs/fastnsf。当前尚无助教可自行下载的地址，负责人需交付 smoke/ 与对应 data/single/val/，或 full/ 与 data/full/val/。仅知道绝对路径不能完成交接。双方统一真值复评也需要这份 FastNSF 归档。[交接要求与命令](docs/fastnsf/README.md)

**复算和重新运行。** 复算使用归档预测和对应真值，无需重新训练。FastNSF 首对与全量已在临时副本按原评价器复算一致；SeFlow 原分数已在 Windows CPU 复算，统一真值复评另行存档。重新做 FastNSF GPU 优化仍可能因 FastGeodis 非确定性产生不同预测。[重复性记录](docs/fastnsf/results/repro-verified.json) · [SeFlow 复算入口](docs/seflow/scripts/evaluate_saved.py)

在本项目根目录，以下命令读取原 JSON 核对首页摘要。Windows 使用已验证的 CPU 审计环境运行，方法说明中另有完整数据和环境准备命令。

~~~powershell
$PY='D:\3D\seflow-results\audit-env\Scripts\python.exe'
& $PY docs/fastnsf/scripts/make_summary.py docs/fastnsf/results/metrics.json docs/fastnsf/results/smoke-metrics.json
& $PY docs/seflow/scripts/make_table.py docs/seflow/results/comparison.json
~~~

每张案例图的来源、帧对、误差和生成命令见对应方法说明。FastNSF 3 张图已从归档重建并验证一致。SeFlow 9 张原图已归档，干净机一键重建旧图和统一真值重画图仍待完善。

## 开源来源、团队改动与分工（B2、R3）

双方使用 OpenSceneFlow commit 72d2672a5dc74023a63849204c76c4d223734ff4。SeFlow 原包的 147 个 Git blob 已核对，实际源码只修改两处 checkpoint CPU 加载并增加捕获/环境脚本。FastNSF 原作者为 Lilac-Lee/FastNSF，集成实现复用 OpenSceneFlow 模型、加载器和 AV2 评价器。开源实现及作者权重按来源归属，报告中的实测数值来自小组运行。[OpenSceneFlow](https://github.com/KTH-RPL/OpenSceneFlow) · [FastNSF 原作者](https://github.com/Lilac-Lee/FastNSF) · [许可证](docs/seflow/LICENSE.OpenSceneFlow)

负责人完成 FastNSF 环境、运行、归档和复现材料，队友完成 SeFlow 环境修复、运行、预测捕获、图与分析。团队新增了数据核验、归档复算、同真值复评和结果整理脚本。FastNSF 补丁增加导出、计时、异常记录及向 GPU 子进程传递原配置 seed，SeFlow 补丁记录 CPU 加载修改。[FastNSF 改动与来源](docs/fastnsf/README.md) · [FastNSF 补丁](docs/fastnsf/prediction-export.patch) · [SeFlow 审计与分工](docs/seflow/README.md) · [SeFlow 补丁](docs/seflow/source-changes.patch)

## 待核实事项与评分边界

- 双方计分点中 4,583 个真值流、4,328 个类别标签不同，预处理差异原因待排查。现有统一表是对保存预测的同真值复评，SeFlow 的实际目标点云未独立逐点核查。[差异汇总](docs/seflow/results/alignment-summary.json)
- SeFlow checkpoint 来源与摘要有捕获记录，独立取得本体核验待补。配置写 Sensor train、demo train/val 场景无交集，但没有该权重完整实际训练帧清单，训练帧级排除尚未证实。[训练重叠审计](docs/seflow/configs/training_overlap_audit.json) · [权重来源](docs/seflow/configs/provenance.json)
- 两种方法各有两个失败案例，方法相关解释中的早停、初始化、静态约束与最近邻歧义等仍是待验证假设。SeFlow 两例主要实例 ID 为 1、2，均来自同一场景。
- 待补相同评价范围的论文/仓库分数对照、正式留出场景与部分交付材料。今后若用本场景调参或改方法，应另选未参与这些决定的场景做正式留出评价。
- 当前按单场景基线归档。Part E 仍需明确研究问题、控制变量及解释深度；报告与答辩还需按评分要求整理相关工作、局限、引用与个人贡献。

## 协作与目录

Windows 项目副本为 D:\3D\project。开始工作前在干净工作区更新 main，创建工作分支提交，再经 PR 审阅合并。

~~~bash
git switch main
git pull --ff-only
git switch -c work/experiment-notes
# 修改并按文件暂存，提交后推送
git push -u origin HEAD
~~~

AutoDL 项目根目录为 /root/autodl-tmp/ai206-scene-flow，FastNSF 代码在 third_party/opensceneflow-fastnsf，独立环境在 envs/ai206-fastnsf，完整产物在 runs/fastnsf。实例地址以 AutoDL 控制台的当前 SSH 指令为准。GitHub 保存代码、说明、清单和小型结果，数据、完整预测、完整日志、环境本体和凭据使用仓库外存储。[实验记录模板](docs/experiment-template.md)
