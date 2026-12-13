# MLP 24/12宽度对照：先交付表格

[统一复现入口](../../reproduction/README.md) · 下文保留原实验记录。换机器请使用统一入口准备数据和重建距离场。

已完成620次正式运行，全部预测通过独立CPU复算。[中文对照表](artifacts/24_12对照表.csv) · [完整汇总](artifacts/comparison.csv) · [逐次运行](artifacts/per_run.csv) · [配对耗时区间](artifacts/paired_timing.csv)。未生成图片、HTML或PDF。


对比原始FastNSF、固定500轮、归档M1、重新训练32/16与重新训练24/12。两种新训练模型仅改变隐藏层宽度；训练样本顺序、19个特征、三个收益标签、StandardScaler、Adam训练配置、随机种子保持一致。所有判断模型采用M1相同的0.05米门槛和160轮追加承诺，不额外调阈值或预算。

使用此前已建的独立环境，不修改base。测试31个精确帧对、2个FastNSF初始化种子、2轮计时，五组共620次真实GPU运行。验证集只诊断，不根据测试结果选择网络。一个训练种子、一个已研究测试场景，不足以证明跨场景泛化。

`engine.py`、`core.py`、`baseline_adaptive.py`及upstream类复用已验证的测量引擎；原M1还需通过两个初始化种子的逐点等价性检查，才进入正式运行。每次计时包括重新构建距离场和最终完整预测返回CPU。模型纯推理、完整判断及FastNSF优化的时间分开保存。GT只用于已有离线训练标签和事后评分，不进入运行决策。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
/root/autodl-tmp/fastnsf_coarse_fine_20261211/env/bin/python -u run_width.py \
  --source /root/autodl-tmp/fastnsf_adaptive/results \
  --data /root/autodl-tmp/fastnsf_adaptive/data \
  --out /root/autodl-tmp/fastnsf_mlp_width24_20261212/results
```

产物：`comparison.csv`汇总、`per_run.csv`逐次记录、`outcomes.csv`救回/误追加、`paired_timing.csv`配对耗时、训练配置和权重、预测与决策、独立CPU复算审计。表格按帧对、初始化和计时重复等权平均，另存点数加权EPE。救回定义沿用原实验：原始A动态EPE>0.2米、B500能降至<=0.2米且至少改善0.1米；候选也需满足这两项改善条件。重复计时不视作独立物体。

先不生成图片、HTML或PDF，待数据表评估后再决定。
