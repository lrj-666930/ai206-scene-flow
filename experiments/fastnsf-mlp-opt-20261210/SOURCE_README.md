# FastNSF：MLP逐步优化（2026-12-10）

## 实测结果与报告入口

- [16页中文PDF图文报告](artifacts/report/MLP优化实验报告.pdf)
- [自包含HTML报告](artifacts/report/MLP优化实验报告.html)
- [汇总CSV](artifacts/report/summary.csv) · [逐步收益CSV](artifacts/report/incremental.csv)
- [图1：速度与动态误差](artifacts/report/01_accuracy_time.png)
- [模型与预处理](artifacts/models/) · [全量审计](artifacts/audit.json)

完成208次验证运行、868次正式对照（31个测试帧对、2个初始化种子、2轮计时重复），以及20条诊断轨迹。主要baseline为原版MLP（M0）。

| 方法 | 具体变化 | 动态EPE/m | 平均耗时/s |
|---|---|---:|---:|
| A | 原始FastNSF早停 | 0.431 | 0.524 |
| B | 固定500次 | 0.214 | 2.506 |
| M0 | 原版MLP | 0.264 | 2.119 |
| M1 | 省去承诺窗口内的重复检查 | 0.264 | 1.749 |
| M2 | M1加合并平移查询 | 0.264 | 1.754 |
| M3 | 原MLP选择追加预算 | 0.313 | 1.233 |
| M4 | 16/8小网络与预算选择 | 0.229 | 2.608 |

推荐M1：保持原版MLP逐点预测和决策，平均耗时减少17.4%，P95从3.627秒降到2.806秒。M2没有稳定额外收益；M3未通过验证精度约束；M4虽误差较低，但平均迭代增至464.5次、整体更慢，不作为加速方案。M1/M2仍保留原模型68.8%的正常案例追加比例，尚未解决过度追加。

248项工程对照及62项原归档baseline复算通过。只有一个测试场景，且包含已知81/52案例，不宣称跨场景最优。完整预测、日志和外部原始输入路径见交付说明。

本实验以原版学习式MLP控制器为主要baseline，逐步检查：跳过承诺窗口中的重复检查、合并平移探测、按收益选择追加预算，以及缩小MLP。源代码在独立分支 `work/mlp-optimization-20261210`，本轮不自动推送或合并main。

正式循环版本为本地提交 `f91494a460e116e9fc9a89e477a66c150cf12bae`，原始驱动快照保存在 `formal_engine_snapshot.py`。后续增加了单方法运行入口和车辆81第二个种子的诊断图，默认七组正式循环行为保持不变。

## 实验版本

| 版本 | 具体做了什么 | 与前一步的区别 |
|---|---|---|
| A | 原始FastNSF早停 | 没有追加判断模型，仅作参照 |
| B | 关闭早停，固定500次前向 | 所有帧对统一增加计算，仅作参照 |
| M0 | 原版32/16 MLP、原阈值、每次承诺追加160次 | 主要baseline；使用冻结的原模型，重新实测 |
| M1 | 承诺继续期间，省去不能影响当前动作的特征和探测 | 保留每20次位移历史，要求最终预测与M0一致 |
| M2 | 在M1基础上，将候选点群的平移查询合并 | 候选点、方向、尺度和聚合保持原定义 |
| M3 | 用原模型的20/80/160步收益输出选择预算 | 不重新训练大模型；策略改变，需重新检查精度 |
| M4 | 将隐藏层从32/16缩为16/8，重新训练并选择预算参数 | 网络参数1219→483；小不保证整帧更快 |

M1/M2保留FastNSF网络参数、Adam状态、最低距离场损失对应的历史最佳预测及早停历史定义。它们不是通过减少FastNSF迭代加速。M3/M4属于策略实验，允许改变迭代次数，必须同时评价误差、救回率和误触发。

## 数据与公平性

沿用 `../fastnsf-adaptive-20261209` 的4场景划分：2训练场景、1验证场景、1测试场景。训练24帧对；验证8帧对；测试31帧对。优化随机种子42069、42070；正式计时重复2次，各方法顺序按帧对、种子、重复打乱。

训练复用已实际生成的长轨迹：582个训练候选状态、197个验证候选状态。特征不含GT、GT实例、动态掩码或未来信息。GT仅用于收益标签和评分。标签使用各预算下实际可导出的历史最佳距离场损失预测，包含零或负收益。

M3/M4的参数只用验证场景的实际优化运行选择，然后冻结。候选为计算成本系数0.03/0.1/0.2、最短追加预算20/80次。目标与精度约束见 `protocol.json`。测试集不选模型、阈值或参数。

每一帧对与种子使用相同初态和冻结DT。正式总耗时计入重新构建DT、优化、局部分组、特征、探测与小模型预测，不含H5加载、外部GT评分和预测写盘；诊断轨迹标记profile=true，不作为速度结果。

只有一个测试场景，本实验不证明跨场景泛化。帧对等权平均为主，并输出按点数加权EPE及逐物体结果。

## 运行

环境与输入沿用已运行实验服务器：

```bash
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/fastnsf_mlp_opt
bash code/run.sh /root/autodl-tmp/fastnsf_adaptive/results results
python code/audit_results.py --results results \
  --source /root/autodl-tmp/fastnsf_adaptive/results
python code/make_report.py --results results \
  --source /root/autodl-tmp/fastnsf_adaptive/results \
  --out report --font /path/to/chinese-TrueType-font.ttf
```

本地目录可先复制整个实验文件夹到服务器，保留 `baseline_adaptive.py` 与 `upstream/`。PyTorch/CUDA先安装匹配版本，依赖见 `requirements.txt`。

`--source` 目录须含：原 `split.json`、`training_samples.json`、`feature_schema.json`、`models.json`、`E_mlp.pkl`、`dt_cache/*.pt` 和原 `runs/*_E_mlp/`。`split.json` 中各行的 `path` 指向原H5数据；迁移服务器时应更新为实际H5路径，不能在只保留抽样帧的H5上重新推断相邻帧。沿用原数据准备和下载脚本，见前一个实验目录。若需要逐点复算相同结果，必须使用同一DT缓存；重新生成DT可能受CUDA距离变换非确定性影响。

按阶段运行：

```bash
python code/mlp_opt.py --source SOURCE --out RESULTS --stage train
python code/mlp_opt.py --source SOURCE --out RESULTS --stage equivalence
python code/mlp_opt.py --source SOURCE --out RESULTS --stage validate
python code/mlp_opt.py --source SOURCE --out RESULTS --stage evaluate --repeats 2
python code/mlp_opt.py --source SOURCE --out RESULTS --stage diagnostics
```

正式测试阶段已完成的metrics可续跑跳过；重跑其他阶段建议使用新输出目录，保留原始记录。

只运行优化后的控制器，应使用新输出目录并复制冻结模型和配置：

```bash
mkdir -p M1_ONLY
cp RESULTS/M0.pkl RESULTS/configs_frozen.json M1_ONLY/
python code/mlp_opt.py --source SOURCE --out M1_ONLY --stage evaluate --repeats 1 --modes M1
```

单方法运行可导出预测与耗时；全套比较报告和审计应使用默认七组完整运行。本脚本是含GT评分的实验入口；控制器判断特征本身不使用GT。

## 输出与检查

- `results/M0.pkl`：冻结的原MLP；M3复用相同权重，M4为重新训练的小网络。
- `results/configs_frozen.json`、`validation_selection.json`：只用验证集选择的参数和全部候选结果。
- `results/repeat_0/runs/`：第一轮所有方法的预测、决策、逐物体评分、正式耗时。
- `results/repeat_1/runs/`：第二轮独立计时，保留决策与评分，不重复存相同预测。
- `results/diagnostics/`：带GT评分的诊断轨迹，不计入速度结果。
- `results/inference_microbenchmark.csv`：已准备好特征时的标准化和MLP预测开销。
- `results/audit.json`：全测试集工程一致性、原归档复算、重复精度、划分隔离审计。
- `report/`：中文HTML/PDF、可视PNG/SVG、汇总与逐帧/逐物体CSV。

预测中的 `residual_flow` 是自车补偿后的位移，`source_indices` 对应原H5点序。不能直接当作完整点云的绝对场景流。

## 报告怎么读

先读前四页：实验规模、每一步改变、主要测量表、逐步收益。图1同时看速度与动态误差；图2看开销来自哪里；图3看实际迭代；图4看困难案例救回与正常案例追加；图5展示只用验证集选参数；图6把MLP自身推理与整帧耗时区分；案例图同步解释优化损失、预测位移、EPE及停止/追加位置。

报告必须区分“工程优化保持预测”和“策略优化可能损失精度”；不把缩小网络或减少次数自动视为成功。

## 原始运行日志说明

`experiment.log` 保留首次试运行记录：验证阶段曾因禁用预算的负无穷效用不能写入JSON而中断。随后将该日志字段改为null，完整重跑全部验证，再运行正式对照；算法决策仍使用原来的禁用预算逻辑。成功的完整流水线记录在 `continue.log`，正式统计仅来自 `repeat_0/` 和 `repeat_1/`，不混入初始试运行计时。
