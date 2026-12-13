# FastNSF 少点到全点实验交付

已实际完成：336次验证、186次未限时参照、1488次正式限时对照、36次诊断，2068份预测；19页中文PDF、16张图。当前采样版本未形成可替代M1的整体加速，0.8秒档有局部救回收益。

- [中文HTML图文报告](report/少点到全点实验报告.html)，图片已内嵌，可以离线打开。
- [中文PDF](report/少点到全点实验报告.pdf)，逐页渲染检查完成。
- [汇总CSV](report/summary.csv)、[逐帧CSV](report/per_frame.csv)、[逐物体CSV](report/per_object.csv)、[阈值敏感性](report/threshold_sensitivity.csv)。
- [代码与完整复现命令](../README.md)，模型为此前32/16 MLP，本轮没有重新训练。
- `measurements/`：实际运行的指标、决策、轨迹和日志。完整交付ZIP包含全部2068个`prediction.npz`；本地展开目录只保留画图所需预测，完整集合在ZIP中。
- `measurement_code/`：真正执行GPU测量时的不可变源码，提交为8dca5ec00882a735ba7db5cf13c97567a29de7ae。`code/`为含报告与便携复现入口的最终源码，优化引擎与测量版本逐字节相同。
- `delivery_audit.json`：全部2068份预测已独立CPU复算，与GPU评分最大差值约3.35e-7米。`measurements/replay_audit.json`记录20条案例重建终点逐点完全一致；图中的耗时来自原正式运行。
- `runtime/`：环境版本、GPU流水线日志、资源和进度记录。原进度文件记32条诊断，随后为展示正常/未修复案例补了4条，最终36条，以预测审计计数为准。

## 实验含义

A原始早停；M1保留已有学习式判断及160轮承诺，省去承诺内重复完整检查；FULL用全部源点持续计算到预算；CF先用8192个空间采样源点，后恢复全点。CF前25%剩余预算为少点阶段。CF本身不含M1可疑检测，以FULL区分采样收益与额外计算收益。所有目标点始终保留。

同一目标时间上限不等于每帧实际耗时相同。计入初始化、距离场构建、采样、判断、优化及CPU可用的最终预测；不计磁盘IO和GT评分。M1一次检查不能中断，最大超时约0.10秒，逐帧CSV完整披露；CF/FULL未观测到超时。报告不宣称逐帧严格等时。

数据4场景63个精确帧对；仅8个验证帧对用于参数选择，31个测试帧对来自一个此前研究过的场景，2个初始化、2轮正式计时。本轮不能证明跨场景泛化。救回分母38为19个可恢复帧对/初始化组合的重复测量，不是38辆车。

## 环境与复现

克隆服务器独立环境：`/root/autodl-tmp/fastnsf_coarse_fine_20261211/env`。原始数据：`/root/autodl-tmp/fastnsf_adaptive/data`，63份原冻结距离场在`/root/autodl-tmp/fastnsf_adaptive/results/dt_cache`。原数据、环境和16GB距离场不打进交付包；数据哈希见`measurements/data_inventory.json`，距离场哈希见`measurements/dt_cache_manifest.json`。

```bash
export PATH=/root/autodl-tmp/fastnsf_coarse_fine_20261211/env/bin:$PATH
export DT_CACHE_SOURCE=/root/autodl-tmp/fastnsf_adaptive/results/dt_cache
bash code/run.sh /root/autodl-tmp/fastnsf_adaptive/data /root/autodl-tmp/cf_reproduction/results
# 在有中文字体的分析机器生成报告：
python code/make_report.py --out /path/to/results --data /path/to/subset --font /path/to/chinese-font.ttc
# 独立复算交付ZIP中的全部预测（CPU、numpy与h5py即可）：
python code/audit_predictions.py --archive FastNSF_coarse_fine_complete.zip --data /path/to/subset --output fresh_audit.json
```

当前测量引擎/配置没有在测试后更改。`protocol.json`中的preregistered_not_measured是测量前冻结的状态字符串，实际完成情况以CSV和审计为准。新增报告、后处理及复现入口的版本见`final_version.json`，不得把它当成测量提交。

本轮未推送GitHub、未合并main；此前M0～M4报告已通过PR14合并main。服务器GPU任务已结束，未关闭服务器或购买其他资源。
