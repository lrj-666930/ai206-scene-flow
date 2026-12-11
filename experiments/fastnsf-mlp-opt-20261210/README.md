# FastNSF：MLP逐步优化实测

完成208次验证、868次正式对照、20条诊断轨迹。4个场景按训练/验证/测试分开；测试31帧对、2个初始化种子、2轮计时。报告16页、11张图。

## 直接查看

- [中文PDF图文报告](artifacts__report__MLP优化实验报告.pdf) · [HTML](artifacts__report__MLP优化实验报告.html)
- [汇总CSV](artifacts__report__summary.csv) · [逐步收益CSV](artifacts__report__incremental.csv)
- [速度与动态误差图](artifacts__report__01_accuracy_time.png) · [实际迭代次数](artifacts__report__03_iterations.png)
- [全部代码、模型、报告与日志（保留原目录）](FastNSF_MLP_optimized_review.zip)
- [完整交付包与452份预测：Release下载](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-mlp-opt-20261210)
- [全量审计](artifacts__audit.json) · [模型与预处理参数](artifacts__models__preprocessing.json)

| 方法 | 改动 | 动态EPE/m | 平均耗时/s |
|---|---|---:|---:|
| A | 原始FastNSF早停 | 0.431 | 0.524 |
| B | 固定500次 | 0.214 | 2.506 |
| M0 | 原版MLP | 0.264 | 2.119 |
| M1 | 省去承诺窗口内的重复完整检查，保留位移历史 | 0.264 | 1.749 |
| M2 | M1加合并平移查询 | 0.264 | 1.754 |
| M3 | 按预测收益选择追加预算 | 0.313 | 1.233 |
| M4 | 16/8小网络与预算选择 | 0.229 | 2.608 |

推荐M1：原版MLP逐点预测、停止位置和决策保持一致，平均耗时减少17.4%，P95从3.627秒降至2.806秒。M2没有明确额外收益。M3未通过验证精度约束；M4更准但更慢，不能作为本轮加速方案。M1仍比原始A耗时更多，不宣称全面优于原始FastNSF。

报告第2页解释改了哪里，第3页给全部指标，第4页列每一步收益，后续图逐张用中文说明，并展示81/52及失败案例。当前仅一个测试场景，含已知案例，不能宣称跨场景最优。

## 如何复现

下载review ZIP并解压；原目录的README、run.sh、依赖、三个模型、预处理和冻结参数均包含在内。完整预测和原始日志下载Release中的完整ZIP。原H5与16GB冻结DT缓存保留在原服务器，数据版本、划分和DT身份清单已保存。

网页浏览副本将子目录分隔符写成双下划线`__`，映射和SHA-256见file-manifest.json；运行代码请使用ZIP中的原目录结构。

报告与原始SOURCE_README记录生成时的本地分支状态，发布后以此目录和GitHub合并记录为准。正式驱动原快照对应本地提交f91494a，上一轮完整交付提交37382ad；快照、代码文件SHA及审计均随包保存。
