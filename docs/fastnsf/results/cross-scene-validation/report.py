"""Build the held-out validation report only from frozen records and measured tables."""
import csv
import json
from pathlib import Path
import sys


root=Path(sys.argv[1])
with (root/"summary.csv").open(newline="") as stream:
    rows=list(csv.DictReader(stream))
with (root/"per-pair.csv").open(newline="") as stream:
    pairs=list(csv.DictReader(stream))
selection=json.loads((root/"selection.json").read_text())
assert len(pairs)==30
scenes=sorted({r["scene_id"] for r in pairs})
assert len(scenes)==3 and not set(scenes)&set(selection["excluded"])
for scene in scenes:
    for patience in ("10","50"):
        assert len([r for r in pairs if r["scene_id"]==scene and r["patience"]==patience])==5
assert all(int(row["fd_points"])>0 for row in pairs)
totals={row["patience"]:row for row in rows if row["scope"]=="ALL"}
print("# FastNSF AV2 验证集跨场景对照\n")
print("在 3 个未用于耐心值调参的 AV2 Sensor Validation 场景上评估 15 对帧。"
      "固定比较原配置 10 和旧单场景调参选出的候选 50，"
      "两档各成功评分 15/15，全部帧对有有效 FD 点。第 1 对在同一次进程内先验收并计入正式结果。\n")
print(f"50 相对 10 的总体 FD 变化 **{float(totals['50-10']['fd_m']):+.6f} m**，"
      f"整体 EPE 变化 **{float(totals['50-10']['epe_m']):+.6f} m**，"
      f"平均优化时间变化 **{float(totals['50-10']['optimization_s']):+.6f} s/对**。\n")
print("| 场景 | 耐心值 | 成功评分 | FD ↓（m） | 整体 EPE ↓（m） | 优化 ↓（s/对） |")
print("| --- | --- | ---: | ---: | ---: | ---: |")
for row in rows:
    values=[float(row[key]) for key in ("fd_m","epe_m","optimization_s")]
    render=[f"{v:+.6f}" if row["patience"]=="50-10" else f"{v:.6f}" for v in values]
    print(f"| {row['scope']} | {row['patience']} | {row['scored_pairs'] or '—'} | "+" | ".join(render)+" |")
print("\n逐场景判断使用 FD，报告展示精度为 0.000001 m，四舍五入到该精度为零时列为持平。整体 EPE 可有不同变化。\n")
for row in rows:
    if row["patience"]=="50-10" and row["scope"]!="ALL":
        diff=float(row["fd_m"])
        status="基本持平" if round(diff,6)==0 else ("改善" if diff<0 else "退化")
        print(f"- `{row['scope']}` 的 FD {status}（{diff:+.6f} m），整体 EPE "
              f"{float(row['epe_m']):+.6f} m，优化时间 {float(row['optimization_s']):+.6f} s/对。")
with (root/"paired-deltas.csv").open(newline="") as stream:
    delta_rows=list(csv.DictReader(stream))
deltas=[round(float(row["delta_fd_m_50_minus_10"]),6) for row in delta_rows]
print(f"\n逐对 FD 改善 {sum(v<0 for v in deltas)} 对、退化 {sum(v>0 for v in deltas)} 对、"
      f"按展示精度持平 {sum(v==0 for v in deltas)} 对。查看 [逐对差值](paired-deltas.csv)定位退化样本。")
worst=max(delta_rows,key=lambda row: float(row["delta_fd_m_50_minus_10"]))
if float(worst["delta_fd_m_50_minus_10"])>0:
    key=("scene_id","timestamp0","timestamp1")
    pair10,pair50=(next(row for row in pairs if row["patience"]==p and all(row[k]==worst[k] for k in key))
                   for p in ("10","50"))
    print(f"\nFD 退化最多的是 `{worst['scene_id']}` 的 `{worst['timestamp0']} → {worst['timestamp1']}`。"
          f"50 档导出步由 {pair10['export_step']} 延后到 {pair50['export_step']}，"
          f"该帧对的 FD 由 {float(pair10['fd_m']):.6f} m 增至 {float(pair50['fd_m']):.6f} m。"
          "更晚选中的最低优化损失对应的预测，仍可能产生较大的动态前景误差。")
early=sum(row["stop_reason"]=="early_stopping" for row in pairs)
print(f"\n实际运行 {len(pairs)} 次，{early} 次按耐心值早停，失败 0 次。")
print("""
## 数据和冻结规则

从 AV2 的公开 S3 Sensor Validation 获取 LiDAR、标注、标定、位姿和地图，并使用官方 `val-masks.zip` 的逐点评估掩码。固定 OpenSceneFlow 版本中的 `read_pose_pc_ground` 和 `compute_sceneflow` 生成 HDF5 输入与逐点真值。使用 AV2 发布的双 VLP-32C 合成点云（标称 10 Hz），每个输入包含源扫帧和完整时间线中紧邻的目标扫帧的 XYZ 和位姿。正式加载前再用固定版 HDF5Dataset 核对目标帧。[AV2 Sensor Dataset](https://www.argoverse.org/av2.html) · [场景流验证集掩码](https://argoverse.github.io/user-guide/tasks/3d_scene_flow.html)

在任何 GPU 新预测生成前，以固定种子 **42069** 打乱按字典序排列的官方候选场景，排除旧调参场景 `25e5c600-36fe-3245-9cc0-40ef91620c22`。候选首先须有至少 5 个发布掩码，按随机序取最先满足至少 5 对有效 FD 的 3 个场景。对每个场景排序合格源帧，在索引 `floor(j*(N-1)/4)`（j=0…4）处均匀抽 5 对。源点须满足发布掩码、去地面、真值有效且有限、XY 半径 ≤35 m、前景类别和去自车运动后真值位移 ≥0.05 m。清单经哈希冻结后才启动评估。

[清单](manifest.csv) · [逐对 FD 点核验](selection-audit.csv) · [选择记录](selection.json) · [官方划分](official-val-list.json) · [冻结校验值](frozen.sha256)

## 配置、计时与指标

OpenSceneFlow 固定为 `72d2672a5dc74023a63849204c76c4d223734ff4`，使用原 AutoDL 017 实例的 Tesla V100-PCIE-32GB 与原 AV2 环境。FastNSF 逐对优化，`checkpoint=null`，真值仅用于入选核验和评分。各帧对只构建一次输入和 FastGeodis 距离图，恢复同一份初始权重、Adam、Python/NumPy 和 PyTorch CPU/CUDA 随机状态，固定顺序跑 10 再跑 50。两档 `min_delta=5e-5`、最大 5000 次前向，导出历史最低损失的预测。共同损失前缀逐项一致。CUDA 同步计时仅覆盖优化循环，排除前处理、状态拷贝、评分与导出。[原环境与依赖](../../README.md)

FD 按固定 AV2 评价器计算每帧前景动态 EPE 后，对帧对等权取均值；整体 EPE 对所有计分点加权，耗时按帧对等权。逐帧表保留实际停止步、导出步和原因。该小规模验证只覆盖三个场景；旧单场景 31 对选参及车辆 81、52 的案例保持各自的评价口径。

归档复核时，`e72ef05c-8b94-3885-a34f-fff3b2b954b4` 的 `315972689259670000 → 315972689359866000` 有 3 个前景点因预选的 NumPy 位姿矩阵求解与上游 `cal_pose0to1` 的实现差异，跨过 0.05 m 动态阈值。预选计数 2,577，正式评分两档均为 2,580。该帧在两种计算下都满足入选条件，帧对清单保持冻结，正式结果按上游评价实现从归档复算。[归档评分核验](score-verification.log)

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
PYTHONPATH="$R:$P/third_party/opensceneflow-fastnsf" \\
  "$P/envs/ai206-fastnsf/bin/python" -B "$R/score.py" "$R" "$T" 15
diff -u "$R/full/summary.csv" "$T/summary.csv"
```
""")
