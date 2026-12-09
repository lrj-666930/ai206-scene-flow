# FastNSF AV2 验证集跨场景对照

在 3 个未用于耐心值调参的 AV2 Sensor Validation 场景上评估 15 对帧。固定比较原配置 10 和旧单场景调参选出的候选 50，两档各成功评分 15/15，全部帧对有有效 FD 点。第 1 对在同一次进程内先验收并计入正式结果。

50 相对 10 的总体 FD 变化 **-0.183552 m**，整体 EPE 变化 **+0.009807 m**，平均优化时间变化 **+4.523531 s/对**。

| 场景 | 耐心值 | 成功评分 | FD ↓（m） | 整体 EPE ↓（m） | 优化 ↓（s/对） |
| --- | --- | ---: | ---: | ---: | ---: |
| c865c156-0f26-411c-a16c-be985333f675 | 10 | 5 | 0.347868 | 0.074927 | 0.960990 |
| c865c156-0f26-411c-a16c-be985333f675 | 50 | 5 | 0.167677 | 0.066033 | 4.242725 |
| c865c156-0f26-411c-a16c-be985333f675 | 50-10 | — | -0.180192 | -0.008894 | +3.281735 |
| e0ea281b-6956-3605-b720-71b54ec87d25 | 10 | 5 | 0.261741 | 0.056425 | 1.153031 |
| e0ea281b-6956-3605-b720-71b54ec87d25 | 50 | 5 | 0.165233 | 0.088377 | 6.923550 |
| e0ea281b-6956-3605-b720-71b54ec87d25 | 50-10 | — | -0.096508 | +0.031952 | +5.770519 |
| e72ef05c-8b94-3885-a34f-fff3b2b954b4 | 10 | 5 | 0.405237 | 0.028036 | 1.364765 |
| e72ef05c-8b94-3885-a34f-fff3b2b954b4 | 50 | 5 | 0.131279 | 0.028790 | 5.883105 |
| e72ef05c-8b94-3885-a34f-fff3b2b954b4 | 50-10 | — | -0.273958 | +0.000755 | +4.518340 |
| ALL | 10 | 15 | 0.338282 | 0.053009 | 1.159596 |
| ALL | 50 | 15 | 0.154729 | 0.062816 | 5.683127 |
| ALL | 50-10 | — | -0.183552 | +0.009807 | +4.523531 |

逐场景判断使用 FD，报告展示精度为 0.000001 m，四舍五入到该精度为零时列为持平。整体 EPE 可有不同变化。

- `c865c156-0f26-411c-a16c-be985333f675` 的 FD 改善（-0.180192 m），整体 EPE -0.008894 m，优化时间 +3.281735 s/对。
- `e0ea281b-6956-3605-b720-71b54ec87d25` 的 FD 改善（-0.096508 m），整体 EPE +0.031952 m，优化时间 +5.770519 s/对。
- `e72ef05c-8b94-3885-a34f-fff3b2b954b4` 的 FD 改善（-0.273958 m），整体 EPE +0.000755 m，优化时间 +4.518340 s/对。

逐对 FD 改善 14 对、退化 1 对、按展示精度持平 0 对。查看 [逐对差值](paired-deltas.csv)定位退化样本。

FD 退化最多的是 `e0ea281b-6956-3605-b720-71b54ec87d25` 的 `315971659859732000 → 315971659959929000`。50 档导出步由 82 延后到 763，该帧对的 FD 由 0.206502 m 增至 0.244334 m。更晚选中的最低优化损失对应的预测，仍可能产生较大的动态前景误差。

实际运行 30 次，30 次按耐心值早停，失败 0 次。

## 数据和冻结规则

从 AV2 的公开 S3 Sensor Validation 获取 LiDAR、标注、标定、位姿和地图，并使用官方 `val-masks.zip` 的逐点评估掩码。固定 OpenSceneFlow 版本中的 `read_pose_pc_ground` 和 `compute_sceneflow` 生成 HDF5 输入与逐点真值。使用 AV2 发布的双 VLP-32C 合成点云（标称 10 Hz），每个输入包含源扫帧和完整时间线中紧邻的目标扫帧的 XYZ 和位姿。正式加载前再用固定版 HDF5Dataset 核对目标帧。[AV2 Sensor Dataset](https://www.argoverse.org/av2.html) · [场景流验证集掩码](https://argoverse.github.io/user-guide/tasks/3d_scene_flow.html)

在任何 GPU 新预测生成前，以固定种子 **42069** 打乱按字典序排列的官方候选场景，排除旧调参场景 `25e5c600-36fe-3245-9cc0-40ef91620c22`。候选首先须有至少 5 个发布掩码，按随机序取最先满足至少 5 对有效 FD 的 3 个场景。对每个场景排序合格源帧，在索引 `floor(j*(N-1)/4)`（j=0…4）处均匀抽 5 对。源点须满足发布掩码、去地面、真值有效且有限、XY 半径 ≤35 m、前景类别和去自车运动后真值位移 ≥0.05 m。清单经哈希冻结后才启动评估。

[清单](manifest.csv) · [逐对 FD 点核验](selection-audit.csv) · [选择记录](selection.json) · [官方划分](official-val-list.json) · [冻结校验值](frozen.sha256)

## 配置、计时与指标

OpenSceneFlow 固定为 `72d2672a5dc74023a63849204c76c4d223734ff4`，使用原 AutoDL 017 实例的 Tesla V100-PCIE-32GB 与原 AV2 环境。FastNSF 逐对优化，`checkpoint=null`，真值仅用于入选核验和评分。各帧对只构建一次输入和 FastGeodis 距离图，恢复同一份初始权重、Adam、Python/NumPy 和 PyTorch CPU/CUDA 随机状态，固定顺序跑 10 再跑 50。两档 `min_delta=5e-5`、最大 5000 次前向，导出历史最低损失的预测。共同损失前缀逐项一致。CUDA 同步计时仅覆盖优化循环，排除前处理、状态拷贝、评分与导出。[原环境与依赖](../../README.md)

FD 按固定 AV2 评价器计算每帧前景动态 EPE 后，对帧对等权取均值；整体 EPE 对所有计分点加权，耗时按帧对等权。逐帧表保留实际停止步、导出步和原因。该小规模验证只覆盖三个场景；旧单场景 31 对选参及车辆 81、52 的案例保持各自的评价口径。

归档复核时，`e72ef05c-8b94-3885-a34f-fff3b2b954b4` 的 `315972689259670000 → 315972689359866000` 有 3 个前景点因预选的 NumPy 位姿矩阵求解与上游 `cal_pose0to1` 的实现差异，跨过 0.05 m 动态阈值。预选计数 2,577，正式评分两档均为 2,580。该帧在两种计算下都满足入选条件，帧对清单保持冻结，正式结果按上游评价实现从归档复算。[归档评分核验](score-verification.txt)

[实际配置](config.yaml) · [命令](command.sh) · [首对试跑](trial-per-pair.csv) · [逐帧结果](per-pair.csv) · [逐场景及总体结果](summary.csv) · [共同前缀](prefix.jsonl) · [完整日志与预测索引](evidence.json)

复用 OpenSceneFlow 集成的 FastNSF、AV2 数据加载、场景流真值和评价实现。团队复用旧的预测导出和共享初态诊断，新增 [样本准备](prepare.py)、[首对验收补丁](patch_trial.py)、[归档评分与汇总](score.py) 和 [报告生成](report.py)。[OpenSceneFlow 固定版本](https://github.com/KTH-RPL/OpenSceneFlow/tree/72d2672a5dc74023a63849204c76c4d223734ff4) · [FastNSF 作者代码](https://github.com/Lilac-Lee/FastNSF)

在 AutoDL 上把此目录的 Python 与 Shell 脚本放入新的实验目录，使用原项目环境和代码。`run.sh` 从原 AV2 实验目录读取[预测导出补丁](../../prediction-export.patch)和[导出脚本](../../scripts/fastnsf_export.py)，在新目录建立诊断代码副本。先运行准备脚本冻结清单，再运行正式脚本；首对通过验收后直接计入正式结果。

```bash
P=/root/autodl-tmp/ai206-scene-flow
PY="$P/envs/ai206-fastnsf/bin/python"
export PYTHONPATH="$P/third_party/opensceneflow-fastnsf"
"$PY" -B prepare.py "$PWD"
bash run.sh
```

如果只校验归档预测，把证据包解压到 `R` 指向的目录，并保留生成 HDF5 数据时的 `R/data/val`。在 AutoDL 的 Linux 终端可用下列命令从已有预测重新核对分数。评分会在临时目录写表。

```bash
P=/root/autodl-tmp/ai206-scene-flow
R="$P/runs/av2-cross-scene.ifNzea"
T=$(mktemp -d)
for entry in p10 p50 prefix.jsonl; do ln -s "$R/full/$entry" "$T/$entry"; done
PYTHONPATH="$R:$P/third_party/opensceneflow-fastnsf" \
  "$P/envs/ai206-fastnsf/bin/python" -B "$R/score.py" "$R" "$T" 15
diff -u "$R/full/summary.csv" "$T/summary.csv"
```



延伸分析：[静态背景误差拆解](decomposition.md) · [逐帧逐类 CSV](decomposition.csv) · [离线复算脚本](decompose.py)。
