# M1 追加门槛对照

[统一复现入口](../../reproduction/README.md) · 下文保留原实验记录。换机器请使用统一入口准备数据和重建距离场。

对原 M1 每次追加 160 轮和首次 160、后续 80 轮分别测试 0.05、0.08、0.10、0.15 米。首次和后续决策均要求预测的 160 轮收益严格超过门槛。模型、标准化参数、特征和 500 轮上限保持不变。另测原始早停和固定 500 轮。31 帧对 × 2 种子 × 10 组，每个组合计时一次。用固定的目标距离场保留配对一致性，计入新建距离场的耗时。

在原有独立环境和数据盘上运行，输出目录应为空。需要原实验的归档模型、训练样本、缓存距离场及四个场景的 H5。测试只使用一个已研究场景。

```bash
PY=/root/autodl-tmp/fastnsf_coarse_fine_20261211/env/bin/python
$PY -m unittest test_budget
$PY -u run_threshold.py --source /root/autodl-tmp/fastnsf_adaptive/results --data /root/autodl-tmp/fastnsf_adaptive/data --out /root/autodl-tmp/fastnsf_mlp_threshold_20261213/results
```

详见 protocol.json。各组按帧对与种子等权，救回按原始早停动态 EPE 超过 0.2 米、固定 500 轮降至 0.2 米以内且改善至少 0.1 米的组合计算。候选也必须满足同样的改善条件。按帧对配对重采样，仅描述本场景的变化。

## 数据表与验证

[追加门槛对照表](artifacts/追加门槛对照表.csv) · [相对各自基准的变化](artifacts/门槛变化与救回明细.csv) · [逐帧结果](artifacts/逐帧门槛结果.csv)

本次计时代码版本为 410be8beb856dd0cc3199b855a6e23e0760a6cc5。表中每种策略的耗时变化均相对自己的 0.05 米基准。paired_timing.csv 以帧对为单位重采样并保留两个种子。比较表中正式运行不含预热和冒烟测试。table_results.zip 包含完整计时代码、模型、决策和预测哈希，620 份 NPZ 保留在实验服务器。用 python verify_tables.py artifacts 可在本地解包、核验并重新导出三张中文表。cross_audit.py 在服务器实验根目录运行，另需上一轮预算实验的预测文件。
