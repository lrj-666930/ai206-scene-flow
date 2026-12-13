# FastNSF 五组 CUDA Graph 对照实验

[中文五组对照表](CUDA图五组对照.csv) · [逐帧配对结果](配对结果.csv) · [时间差及区间](results/paired.csv) · [全部 620 次测量](results/per_run.csv)

在三种策略都用 CUDA Graph 时，原始早停 A_CG 最快，固定 500 轮的 B500_CG 动态误差最低。G3 相比 A_CG 平均多用 0.593 秒，动态 EPE 降低 44.55%。相比 B500_CG，G3 平均节省 27.96% 时间，少救回 6 个组合，P95 耗时更长。

| 策略 | 平均耗时（秒） | P95（秒） | 动态 EPE（米） | 平均轮数 | 救回数 |
|---|---:|---:|---:|---:|---:|
| A 原始早停 | 0.788 | 1.494 | 0.4211 | 102.4 | 0/19 |
| A_CG 原始早停加速 | 0.340 | 0.613 | 0.4211 | 102.4 | 0/19 |
| B500 固定 500 轮 | 3.885 | 4.046 | 0.2037 | 500 | 19/19 |
| B500_CG 固定 500 轮加速 | 1.295 | 1.335 | 0.2037 | 500 | 19/19 |
| G3 学习式自适应加速 | 0.933 | 1.507 | 0.2335 | 292.2 | 13/19 |

## 测量和验证

单一已研究 AV2 场景、31 个帧对、2 个初始化种子、2 次计时、5 组，每组 124 次。RTX 4090 D 上按帧对打乱运行顺序。计时包含初始化、距离场重建、预热、每帧对建图、优化、控制和完整预测返回 CPU，排除数据读取、GT 评分和落盘。使用相同缓存距离场。两种新对照均不使用判断模型。建图方式与 G3 相同，前三轮正常计算，再捕获前向、距离、损失及反向计算，Adam 在图外更新。

按帧对与种子去重。A 动态 EPE 超过 0.2 米，且 B500 降至 0.2 米及以内、改善至少 0.1 米，计为可恢复失败。候选满足同样的改善标准才算救回。B500 及逐点相同的 B500_CG 按定义救回全部。结果仅适用于本批数据和测量环境。

[验证集六项检查](results/validation.json) · [248 项逐点回归](results/equivalence.csv) · [预测独立复算](results/prediction_audit.json) · [完整性核验](verified.json) · [日志](pipeline.txt)

## 复现

[新增对照代码](code/controls.py) · [运行入口](code/run_controls.py) · [环境版本与代码哈希](results/environment.json) · [原始运行包](graph_controls.zip) · [测量记录与决策 ZIP](table_results.zip)

在本目录执行下列命令可重新核验归档与统计。核验脚本会解包到 results 并重建中文表格，建议用干净副本运行。ZIP 内的进度为打包前的 verified，运行结束后另存的 [最终进度](progress.json) 为 complete。

```bash
python verify_ctrl.py .
```

重新测量需原实验数据盘中的四个 H5 场景、冻结距离场和归档 E_mlp.pkl。下方命令使用新的输出目录。620 份预测 NPZ 保留在实验服务器，仓库提供[哈希清单](results/prediction_manifest.json)。ctrl_cross.py 另需上轮 GPU 实验的预测。

```bash
/root/autodl-tmp/fastnsf_coarse_fine_20261211/env/bin/python -B -u code/run_controls.py --out "$PWD/repro/results"
```
