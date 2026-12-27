# FastNSF 主网络轻量化 · 96×6

[中文实验报告](FastNSF_96x6.pdf) · [四组对照（米）](four_models.csv) · [结构与逐场景汇总（毫米）](summary.csv) · [分段计时](profile.csv) · [逐帧记录](runs.csv)

只改变主网络宽度和隐藏层数，保留 L6、BF16、ALL2、原 MLP 权重及追加规则。相对 128×8，96×6 的动态 EPE 从 184.17 降至 129.80 mm，均时从 0.7382 降至 0.5169 s。112×8 的整体误差最低。三个场景已用于选型，迈阿密第一组的 96×6 动态误差有退化。

## 复核

在当前目录执行 `python verify.py`。Python 3.12 标准库即可核验 1260 次记录的汇总表及决策文件中的预测哈希。A 是原始 FastNSF，后缀 _500 为固定轮数。逐帧 EPE 单位为米。22/30 对有动态点。G3 来自 prior_runs.csv 的另一批计时，不能直接归因于网络结构变化。历史逐点预测和数据集不在本目录。新版 rerun.py 重跑会在 final3/architectures/predictions 保存 A 和 96x6 的预测。执行 `python rescore.py /path/to/h5 /path/to/new_folder/final3/architectures` 可核对预测哈希并复算逐帧误差。此入口针对表 32 的开发集分组。

## GPU 重跑

保留仓库相邻的 [L6 依赖与权重](../l6-speed6-20261220/) 和 [ALL2 基础代码](../s2-all2-20261220/)。使用 Linux、Python 3.12、支持 BF16 的 NVIDIA GPU 和上一轮依赖。按 [清单](pairs.csv) 准备三个场景的 AV2 预处理文件，各以完整 UUID.h5 命名，包含时间戳对应的 lidar、ego_motion、flow、ground_mask、flow_is_valid、eval_mask、flow_instance_id。仅使用可信的模型文件。

执行 `python rerun.py /path/to/h5 /path/to/new_folder`。输出目录须不存在，预留距离场缓存空间。运行结果写至 final3/architectures，性能采样写至 final3/profile.csv。重建距离场和设备差异可能改变结果。归档脚本已实跑，新建的路径适配入口仅检查语法。