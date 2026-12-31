# 第 6 章 · 消融与效率实验

在完整仓库根目录用 Python 3.12 运行 `python reproduction/DynamicNSF/verify_ablations.py`。不需要 GPU。最后一行应为 `PASS archive checks`。脚本检查部分汇总值，再调用四个已有脚本。历史批次未统一重跑，不能用图 19 的精度替代表 7、8 的车身坐标复测结果。

|终稿位置|配置或实现|归档结果与检查内容|
|---|---|---|
|6.3.1 表 9|[跨场景设置](../../docs/fastnsf/results/cross-scene-validation/config.yaml)|[逐组贡献](../../docs/fastnsf/results/cross-scene-validation/decomposition.csv)，按点数重新汇总|
|6.3.1 图 16|[同批 GPU 对照](../../experiments/fastnsf-graph-controls-20261213/code/run_controls.py)|[主场景](../../experiments/fastnsf-graph-controls-20261213/results/comparison.csv)，核对 A_CG、G3、B500_CG 动态 EPE|
|6.3.1 表 10|[冻结配置](../../experiments/g3-heldout-av2-20261216/freeze.json)|[首次留出结果](../../experiments/g3-heldout-av2-20261216/results/summary.csv)，核对两种子汇总 FD。逐点复算另见 [CPU 说明](../../experiments/g3-heldout-av2-20261216/CPU.md)|
|6.3.2 控制器|[D1](../../docs/g3/experiments/data-generalization/d1/results/config.json) · [标签设置](../../docs/g3/experiments/reward-label-ablation/manifests/manifest.json)|[D1 三次均值](../../docs/g3/experiments/data-generalization/d1/results/summary.csv) · [收益标签](../../docs/g3/experiments/reward-label-ablation/tables/summary.csv)，核对 fresh、模式 C 的 R0 和 R5|
|6.3.3 表 11|[复训批次配置](../../experiments/l6-speed6-20261220/refit/setup.json)|[原控制器对照](../../experiments/l6-speed6-20261220/refit/summary.csv)，核对两组场景中 G3、L4_old、L6_old 的动态误差|
|6.3.4 表 12–13、图 17|[局部选步](../../experiments/s2-all2-20261220/LocalP12/localp12.py) · [放宽阈值](../../experiments/s2-all2-20261220/LocalRelax/params.json)|[P1、P2](../../experiments/s2-all2-20261220/LocalP12/summary.csv) · [ALL2](../../experiments/s2-all2-20261220/LocalRelax/summary.csv)，核对逐条记录与汇总，误差单位 mm|
|6.4.1 图 18|[CUDA Graph](../../experiments/fastnsf-mlp-gpu-20261213/protocol.json) · [混合精度](../../experiments/l6-speed6-20261220/speed6/config.json)|[M1 与 G3](../../experiments/fastnsf-mlp-gpu-20261213/artifacts/comparison.csv) 核对均时，[BF16](../../experiments/l6-speed6-20261220/summary.csv) 核验 552 条记录|
|6.4.2 图 19|[网络配置](../../experiments/fastnsf-96x6/freeze.json)|[主网络对照](../../experiments/fastnsf-96x6/summary.csv)，核验汇总与 1,260 条决策|
|6.5 表 14、图 20|[Oracle 选步](../../experiments/s2-all2-20261220/Oracle_S2/oracle_s2.py)|[上限](../../experiments/s2-all2-20261220/Oracle_S2/summary.csv) 与上述 ALL2 使用同批轨迹。B–E 用真值选步，仅供分析|

D1 的三次整体 EPE 直接取均值约为 0.06451469 m，保留五位小数为 0.06451 m。终稿写作 0.06452 m。核验使用归档原值，不改动历史数据。

## 单独运行已有脚本

```bash
python docs/fastnsf/results/cross-scene-validation/summarize-decomposition.py
python experiments/l6-speed6-20261220/verify.py
python experiments/s2-all2-20261220/verify.py
python experiments/fastnsf-96x6/verify.py
```

以上命令不训练模型，也不重新计时。[返回首页](../../README.md) · [其他历史记录](../../HISTORY_EXPERIMENTS.md)
