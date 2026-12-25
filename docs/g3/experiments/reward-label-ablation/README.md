# G3 第二阶段 · 收益标签对照

[实验记录](experiment-report.md) · [复现与统计口径](reproduction.md) · [训练清单](../data-generalization/d1/results/manifest.csv) · [冻结划分](manifests/manifest.json) · [排除清单](scripts/exclude.txt)

第一阶段 [D1](../data-generalization/d1/README.md) 将训练场景从 2 个增加到 10 个。原批次 [追加记录](../data-generalization/d1/results/continuation.csv)中，原 G3 有 36/60 次追加，D1 三个训练种子分别有 48、44、44 次，共 136/180 次。每个模型的分母为 15 帧对 × 2 个初始化 × 2 次计时。该结果提示需要检查追加的收益，但不能据此确定退化原因。

## 本轮只改变监督目标

[公式](scripts/rewards.py) · [单元测试](scripts/test_rewards.py) · [模型训练](scripts/fit.py) · [校准](scripts/calibrate.py) · [制图](scripts/plot.py)

每个窗口的收益 Δ 为当前误差减未来误差，单位 m。P = max(0, −ΔFS) + max(0, −ΔBS)。每种方案均训练 20、80、160 步三个输出，决策只读最后一个。

|标签|目标|检验的问题|
|---|---|---|
|R0|ΔDynamic|原始控制器的动态收益|
|R1|(ΔFD + ΔFS + ΔBS)/3|直接对齐三类等权误差是否有效|
|R2|ΔFD|限前景是否改变原动态收益|
|R3|ΔFD − 0.5P|轻度惩罚静态退化|
|R4|ΔFD − P|中度惩罚|
|R5|ΔFD − 2P|强惩罚是否损害动态精度|

## 样本隔离与对照

原训练集 24 对，D1 包含这 24 对和新增 96 对。旧归档只保留终态预测及检查点 Dynamic、合并静态误差，无法精确恢复 FS、BS。因此同配置重建训练轨迹，同规模的六种标签共用本轮状态与特征。原冻结模型与新训练的 R0 分列。旧输入和权重相同也不保证轨迹逐位相同，新增场景的旧距离图已按 D1 流程释放。

从 AV2 Sensor Validation 官方掩码场景中排除项目已有记录涉及的场景，按 ID 排序后以 42069 打乱。清单式全量索引不算用过的场景。新取前 4 个合格场景补充原验证场景，其后取 10 个用于独立测试。按时间从三类有有效点的相邻对中等距选取。另保留原 3 个回归场景。历史排除范围限于仓库可追溯记录。

|用途|场景|帧对|两次初始化组合|
|---|---:|---:|---:|
|验证校准|5|40|80|
|旧场景回归|3|15|30|
|新场景独立测试|10|50|100|

[冻结脚本](scripts/freeze.py)输出清单 SHA-256 为 `d4daf470e5b55be145e96508acaa56d3858c2cc4548d9f0d6d2831a184510662`。比较 A 统一 0.05 m，B 在共同上限内按验证 Three-way 选择，C 对齐校准后 R0 的验证步数。验证预算相近仍需分别查看测试步数和真实耗时。

## 已完成 · 两组测试共 12,350 次在线运行

**[中文实验报告及对照表](experiment-report.md)** · [三种阈值比较及标准差](tables/summary.csv) · [每个种子的结果](tables/scores.csv) · [逐帧记录](tables/online.csv)

在新 10 场景上，按验证预算匹配的 Original-R5 的 Three-way 为 0.08496 m，冻结 G3 为 0.08517 m。相比重训 Original-R0，R5 测试步数增加约 15%，整体 EPE 更高。没有发现同时稳定改善精度和成本的替代方案。

![新场景真实耗时与三类误差](figures/07-cost.png)

## 图表

- 动态与三类收益 [PNG](figures/01-gain.png) · [PDF](figures/01-gain.pdf)
- 标签分布 [PNG](figures/02-distribution.png) · [PDF](figures/02-distribution.pdf)
- 三类误差 [PNG](figures/03-three.png) · [PDF](figures/03-three.pdf)
- FD、FS、BS [PNG](figures/04-classes.png) · [PDF](figures/04-classes.pdf)
- 整体误差 [PNG](figures/05-overall.png) · [PDF](figures/05-overall.pdf)
- 追加与步数 [PNG](figures/06-budget.png) · [PDF](figures/06-budget.pdf)
- 耗时对照 [PNG](figures/07-cost.png) · [PDF](figures/07-cost.pdf)
- 静态惩罚 [PNG](figures/08-penalty.png) · [PDF](figures/08-penalty.pdf)
- 两种训练规模 [PNG](figures/09-size.png) · [PDF](figures/09-size.pdf)
- 逐场景差值 [PNG](figures/10-scenes.png) · [PDF](figures/10-scenes.pdf)
