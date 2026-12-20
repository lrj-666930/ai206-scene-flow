# G3 实验总览

原始 FastNSF → 早停失败案例 → G3 自适应停止 → D1 扩充训练 → R0–R5 收益标签 → 损失函数实验 → MLP 重训 → [多场景局部停止上限](experiments/local-stopping-oracle/README.md)。损失与重训脚本保留在服务器 loss1220。本轮冻结原 G3，在 24 场景的 492 条轨迹上比较选时方式。[开发集结果](experiments/local-stopping-oracle/experiment-report.md)支持优先验证动静分开选输出，尚未验证在线加速。

[D1 多场景训练实验，已完成](experiments/data-generalization/d1/README.md) · [原 G3 独立场景验证](../../experiments/g3-heldout-av2-20261216/README.md) · [数据盘点](data_audit.md)

第一阶段已完成，将训练集由 2 场景、24 对扩大至 10 场景、120 对，比较三个 D1 训练种子和原始 G3。原网络、特征、收益标签及固定推理阈值沿用。D1 同时改变数据量与场景分布，目前不能分离两者贡献。

|指标|Original G3|G3-D1，三训练种子均值|
|---|---:|---:|
|整体 EPE，m|0.058306|0.064515|
|动态前景 FD，m|0.198677|0.214017|
|静态前景 FS，m|0.048409|0.051442|
|静态背景 BS，m|0.049820|0.054099|
|Three-way EPE，m|0.098968|0.106519|
|Dynamic BNEPE，无单位|0.398105|0.427859|
|平均每对耗时，s|1.041|1.100|
|P95，s|2.031|1.880|

均为同一 RTX 4090 D 上的三个独立 AV2 val 场景、15 对帧，精确值和聚合口径见 [原始对照表](experiments/data-generalization/d1/results/comparison.csv)及实验页。整体 EPE、FD、FS、BS、Three-way 分别恶化 10.65%、7.72%、6.27%、8.59%、7.63%。追加比例从 60% 升至 75.56%，说明数据变化同时改变了控制器决策。

本轮没有改善整体精度。退化可能涉及训练样本分布、类别比例、场景贡献不均及动态收益标签与整体精度、耗时目标不一致，因果关系仍待验证。不宜将结果概括为增加训练数据无效。

- [第二阶段 R0–R5 收益标签实验](experiments/reward-label-ablation/README.md)在两种训练规模下比较监督目标，分开检验固定阈值、独立校准与相近预算。原三个场景用于回归，新增十个场景用于独立测试。
- 第三阶段改进 FastNSF 原始 DT Loss，研究动态权重、Cluster Loss、Static Loss 和 Motion Loss。需分别固定变量、保留原基线，再按场景隔离验证。

D2–D4 尚未启动。历史 [stage-a.json](experiments/data-generalization/stage-a.json)保存最初审计状态，当前 D1 状态以[同步清单](experiments/data-generalization/d1/SYNC.md)为准。
