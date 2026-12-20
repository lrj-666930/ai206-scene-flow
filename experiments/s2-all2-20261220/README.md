# 从 S2 到 ALL2 · 局部输出选择

[7 页中文报告](S2_to_ALL2.pdf) · [P1 / P2 / P2+](LocalP12/summary.csv) · [放宽阈值与 ALL2](LocalRelax/summary.csv) · [四组历史对照](LocalRelax/four_methods.csv) · [Oracle 上限](Oracle_S2/summary.csv)

L6+S2 使用原 MLP、CUDA Graph、L6 约束和 BF16。局部规则保留第 20 轮的可导出预测或使用 S2 最终预测，不改变实际优化轮数。P1 按单点位移选择。P2 根据第 40 轮的网格位移、残差和位移变化选择。P2+ 在最终平均位移超过 0.15 米时撤销选择。ALL2 将前三项门槛放宽至 0.10、0.20、0.02 米。

|场景|方法|动态 EPE (mm)|静态 EPE (mm)|整体 EPE (mm)|
|---|---|---:|---:|---:|
|主场景 31 对|L6+S2|232.255|19.137|60.370|
|主场景 31 对|ALL2|232.505|18.469|59.785|
|新场景 15 对|L6+S2|210.392|47.327|59.414|
|新场景 15 对|ALL2|211.739|37.828|50.574|

两个种子 42069、42070 等权，帧对等权。新场景整体改善 14.88%，动态误差升高 0.64%，动态误冻结率 32.20%。这些场景已用于比较规则。Oracle 使用真值，只能作为参考。原始 FastNSF 与 G3 对照只用 42069，跨批次计时边界不同。

## 复核

在此目录用 Python 3.12 运行 `python verify.py`，仅依赖标准库。由 rows.csv（米）核算三组 summary.csv（毫米）的 EPE、冻结比例、共享基线以及代表性案例。日志和参数随各组保存。规则计时只测掩码，不含结果拼接。轨迹指标见 [trajectory.csv](Oracle_S2/trajectory.csv)。

## GPU 重跑

按[上一轮依赖与数据说明](../l6-speed6-20261220/README.md)准备同一目录下的四个 UUID.h5 文件，保留相邻实验目录中的 refit 代码与 E_mlp.pkl。仅加载可信权重。

```bash
python rerun.py /path/to/h5 /path/to/new_output
```

新目录须不存在。依次重建距离场、执行三个原始 GPU 脚本，将逐帧记录写入 oracle_s2、localp12、localrelax。使用支持 BF16 的 CUDA GPU。重建距离场、硬件与浮点运算可导致结果变化。本次发布核验了 CPU 表格，未再次运行 GPU 入口。