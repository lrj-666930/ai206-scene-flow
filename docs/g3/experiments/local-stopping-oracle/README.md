# 同一条 FastNSF 轨迹，各区域应该同时停吗？

完成 24 场景、246 对、492 条 500 步轨迹。**建议先验证动静分开选输出**。新增 20 个开发场景中，整帧最优到逐实例最优平均减少 8.13 mm，其中 6.79 mm 来自动静分开。这里使用真值事后选择，只度量固定候选内的潜力。

[中文报告](experiment-report.md) · [完整精度表](tables/accuracy.csv) · [逐场景](tables/scenes.csv) · [逐帧](tables/pairs.csv) · [逐种子](tables/runs.csv) · [运行核验和归档](validation-report.md) · [复现命令](reproduction.md)

![三组数据上的整体误差](figures/01-methods.png)

| 图 | PNG | PDF | 绘图数据 |
|---|---|---|---|
| 1 整体 EPE | [图](figures/01-methods.png) | [矢量](figures/01-methods.pdf) | [分组](tables/groups.csv) |
| 2 各开发场景 | [图](figures/02-local.png) | [矢量](figures/02-local.pdf) | [场景](tables/scenes.csv) |
| 3 动静最优预算 | [图](figures/03-motion.png) | [矢量](figures/03-motion.pdf) | [轨迹](tables/runs.csv) |
| 4 区域误差 | [图](figures/04-curves.png) | [矢量](figures/04-curves.pdf) | [曲线](tables/curves.csv) |
| 5 实例分布 | [图](figures/05-objects.png) | [矢量](figures/05-objects.pdf) | [实例](tables/objects.csv) |
| 6 场景特征 | [图](figures/06-features.png) | [矢量](figures/06-features.pdf) | [特征](tables/scenes.csv) |
| 7 预测位移 | [图](figures/07-cases.png) | [矢量](figures/07-cases.pdf) | [示例](tables/cases.csv) · [全部](tables/vectors.csv) |

[统计与制图脚本](scripts/report.py)使用同批结果。图 7 以灰、橙表示真值与预测的平均平面位移，分行移开起点，坐标单位米。EPE 按逐点三维误差计算。
