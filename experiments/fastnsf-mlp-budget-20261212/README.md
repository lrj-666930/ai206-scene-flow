# M1追加轮数对照：仅交付表格

[统一复现入口](../../reproduction/README.md) · 下文保留原实验记录。换机器请使用统一入口准备数据和重建距离场。

已完成744次真实GPU对照，全部预测通过独立CPU复算。[中文对照表](artifacts/追加轮数对照表.csv) · [完整汇总](artifacts/comparison.csv) · [逐次记录](artifacts/per_run.csv) · [配对耗时区间](artifacts/paired_timing.csv)。496条控制器运行的追加序列、124组首次判断及124组归档M1预测一致性核验均通过。未生成图表或报告。

固定归档32/16 MLP、标准化参数、0.05米门槛、FastNSF网络与Adam设置。只改变每次承诺的追加轮数：160/160、120/120、80/80、首次160之后80。总上限500轮。模型仍预测未来160轮收益，较短窗口只意味着提前再次决策，不把长期收益冒充短期收益。

六组包括原始FastNSF及固定500轮参考。31帧对、2个FastNSF初始化、2轮计时，共744次正式运行。每次计入距离场重建、网络初始化、特征/平移探测/MLP、优化及完整预测返回CPU；GT评分和磁盘IO不计入。使用同一GPU、固定目标距离场、打乱配对运行顺序。原M1必须通过两个种子的逐点等价性检查；全部正式预测需独立CPU复算。

```bash
/root/autodl-tmp/fastnsf_coarse_fine_20261211/env/bin/python -u run_budget.py \
  --source /root/autodl-tmp/fastnsf_adaptive/results \
  --data /root/autodl-tmp/fastnsf_adaptive/data \
  --out /root/autodl-tmp/fastnsf_mlp_budget_20261212/results
```

救回定义沿用A动态EPE>0.2、B500<=0.2且改善>=0.1米；候选需达到同样改善标准。重复计时不视为独立物体。一个已研究的测试场景，不能证明跨场景泛化。原始决策、预测、检查开销、逐帧和逐物体数据完整保存。先不生成图片、HTML、PDF报告。
