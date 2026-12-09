# AV2 FastNSF 失败案例卡：车辆 81

**这辆车的运动幅度被明显低估。** 在 753 个有效动态点上，扣除自车刚体流后的平均预测位移为 **0.051008 m**，只是真值 **1.999117 m** 的 **2.55%**，逐点三维 EPE 为 **2.035479 m**。

后续单帧对与按原顺序的早停对照见[失败分析总览](failure-analysis/README.md)。本卡记录最早归档预测的核查。

## 案例身份

| 项目 | 核查结果 |
| --- | --- |
| 实验 | OpenSceneFlow FastNSF，AV2 Sensor demo val 单场景 31 对 |
| 场景 ID | `25e5c600-36fe-3245-9cc0-40ef91620c22` |
| 源 → 目标时间戳（ns） | `315966113460081000` → `315966113560278000`，间隔 100.197 ms |
| 清单位置 | 第 19 对，`index_eval.pkl` 下标 18，`index_total.pkl` 中相邻下标 92、93（均从 0 开始） |
| 对象 | `REGULAR_VEHICLE`（类别码 19），源帧 `flow_instance_id == 81` |
| 原运行目录 | AutoDL `/root/autodl-tmp/ai206-scene-flow/runs/fastnsf/full/`，Windows 归档 `D:\3D\fastnsf-results-full-20261117\full\` |

确认依据为 [AV2 实验 README](../README.md)、[31 对清单](../manifest.csv)、[加载器核查表](data-validation.csv)、[旧图](../figures/failure-1_315966113460081000_315966113560278000.png)、[原统计](figure-evidence.json)和[原出图脚本](../scripts/plot_predictions.py)。图标题直接采用 HDF5 的 `flow_instance_id`。OpenSceneFlow 的 AV2 预处理以原标注 `track_uuid` 为键，在每个场景建立整数映射，写入 `dclass[id] + 1`。81 是这套预处理的场景内编号。现有归档未提供对应的原始 `track_uuid` 或反查映射。 [固定版 AV2 预处理](https://github.com/KTH-RPL/OpenSceneFlow/blob/72d2672a5dc74023a63849204c76c4d223734ff4/dataprocess/extract_av2.py)

## 画图和复算所需文件

令 Windows 归档根目录为 `D:\3D\fastnsf-results-full-20261117\`，原 AutoDL 归档根目录为 `/root/autodl-tmp/ai206-scene-flow/runs/fastnsf/`。下表相对路径适用于这两处。

| 相对路径 | 读取位置与用途 |
| --- | --- |
| `data/source/25e5c600-36fe-3245-9cc0-40ef91620c22.h5` | 旧图直接读取。用上述两个完整时间戳作 HDF5 组键。两帧的 `lidar[:, :3]` 分别有 95,220、95,256 点，`pose` 为各自 4×4 采集车位姿。源帧还有 `ego_motion`、`flow`、`flow_is_valid`、`flow_instance_id`、`flow_category_indices`、`eval_mask`。两帧均有 `ground_mask`。 |
| `data/full/val/25e5c600-36fe-3245-9cc0-40ef91620c22.h5` | 本次模型加载的输入文件。此次逐数组确认上述两帧点云、位姿、掩码及源帧真值与 `data/source/` 一致。同目录的 `index_eval.pkl` 与 `index_total.pkl` 定义实际评估顺序和相邻目标帧。 |
| `full/predictions/25e5c600-36fe-3245-9cc0-40ef91620c22/315966113460081000_315966113560278000.npz` | 归档 `source_xyz`、`final_flow`、`pose_flow`、`official_point_mask`。用源帧相同的全点索引读取 H5 真值和 NPZ 预测。 |
| `full/figures/figure-evidence.json`、`full/per-pair.csv`、`full/manifest.csv` | 案例旧统计、对应预测路径和正式清单。 |

两套 HDF5 路径存放的是预处理发布的点云。模型优化时实际输入的张量未另存：旧 runner 先对两帧去地面，模型再分别在各帧坐标下裁剪到 `[-51.2, 51.2] × [-51.2, 51.2] × [-3, 3]` m，随后用源帧的 `ego_motion` 将裁剪后的源点转到目标 LiDAR 坐标，目标点保持原坐标。依此重建的输入点数为源 **42,790**、目标 **42,682**。画旧图应从 `data/source/` 和预测 NPZ 读取全点，再按旧图规则选点。若另画模型输入，应应用上述裁剪与变换。直接叠加目标点云时，可读取目标组的 `lidar[:, :3]`，按需要使用目标组的去地面掩码。 [固定版 runner](https://github.com/KTH-RPL/OpenSceneFlow/blob/72d2672a5dc74023a63849204c76c4d223734ff4/src/runner.py) · [固定版模型](https://github.com/KTH-RPL/OpenSceneFlow/blob/72d2672a5dc74023a63849204c76c4d223734ff4/src/models/fastnsf.py)

绘图坐标为**目标 LiDAR 系**。用 `anchor = source_xyz + pose_flow` 作箭头起点。预测箭头为 `final_flow - pose_flow`，真值箭头为 `H5[source]["flow"] - pose_flow`。将箭头加到 `anchor` 得到两种终点，各减一次刚体流即可。旧图的 XY 箭头为了可读性做了抽样，位移和 EPE 统计用全部 753 点的三维向量。背景灰点是变换后的源点。

上述复算输入和原运行日志已在 Windows 归档找到。两份 H5、两个索引、该 NPZ、旧图统计、控制台日志、命令和事件记录共 9 份文件通过既有 Windows 归档 SHA-256 清单核对。首次复算使用 Windows 归档；后续已恢复 AutoDL SSH，并核验独立诊断产物。 [证据与路径索引](failure-analysis/evidence-index.csv)

## 独立复算

先以 `index_total.pkl` 核对目标帧确为紧邻下一帧，再逐点核对 `NPZ.source_xyz` 与源帧 H5 XYZ 完全相同。由两帧位姿计算 `inv(pose1) @ pose0`，重建自车刚体流，和 NPZ 的 `pose_flow` 对齐到最大分量绝对差 **2.82×10⁻⁵ m**。

旧导出的 `official_point_mask` 与重建掩码逐元素相同。掩码同时要求发布 `eval_mask` 为真、去地面、`flow_is_valid` 为真、坐标/真值/预测/刚体流有限，以及源点 XY 半径不超过 35 m。全帧 **32,129** 个点通过此掩码。实例 81 的 **904** 个源点中 **753** 个通过；这 753 点的真值残余位移全部 ≥0.05 m，符合旧图动态阈值。它们全部在模型输入范围内。按点计算 `||pred_residual - gt_residual||₂` 后取均值，亦核验在未扣除刚体流的预测与真值上计算逐点 EPE 得到相同结果（浮点容差内）。

| 指标 | 旧图或旧统计 | 本次复算 |
| --- | ---: | ---: |
| 车辆有效动态点数 | 753 | 753 |
| 真值位移长度均值（m） | 1.999117136 | 1.999117136 |
| 预测位移长度均值（m） | 0.051007625 | 0.051007625 |
| 三维 EPE（m） | 2.035478592（图上 2.035） | 2.035478592 |

另以 32,129 个计分点复算全帧 EPE 为 **0.127346953 m**，与 [整轮逐对结果](per-pair.csv) 一致（取小数点后 9 位）。逐车误差远高于这个全帧均值。 [本次机器可读复算结果](vehicle-81-metrics.json)

## 配置、日志与待补材料

- 旧 OpenSceneFlow 为 `72d2672a5dc74023a63849204c76c4d223734ff4`，加[归档导出与计时补丁](../prediction-export.patch)。[解析配置](../configs/full.yaml)记录 `itr_num=5000`、`early_patience=10`、`min_delta=5e-5`、`lr=0.008`、`grid_factor=10`、`seed=42069`、两帧 val、无 checkpoint，GPU 为 V100 32 GB。运行命令见原归档 `full/command.sh`，程序日志见 `full/console.log` 和 `full/hydra/{output,eval}.log`。
- `full/pair-events.jsonl` 第 19 条确认此帧对成功，模型用时约 **0.607 s**。`console.log` 只报告 31 对总体的 3,221 次网络前向和 3,190 次 Optimizer Step。结合固定模型代码中唯一的提前退出分支，而且任意单对跑满都至少要 5,000 次前向，汇总支持此对**触发了早停**；日志没有此对的实际前向次数、优化器更新次数、停止迭代或损失轨迹，无法恢复这些值。
- 现阶段可以确认幅度低估。早停或初始化是否造成此误差仍待验证。若要记录新一次单样本优化的步数，可用下方隔离试跑命令。旧运行的逐步信息仍然缺失。

### 可选的单样本 GPU 诊断

以下命令供恢复可信 SSH 后在 **AutoDL Linux 终端**使用。本轮没有执行。使用原环境和已经打过导出补丁的 OpenSceneFlow 源码，另建单对索引和输出目录。开启模型详细计时可看到这次单样本前向和更新计数；如果需要明确的停止事件和损失轨迹，在独立源码副本的 `optimize` 循环中分别在早停 `break` 前和耗尽步数分支记录 `itr_ + 1`、loss 与原因。

```bash
set -euo pipefail
P=/root/autodl-tmp/ai206-scene-flow
R="$P/runs/fastnsf"
S="$P/third_party/opensceneflow-fastnsf"
PY="$P/envs/ai206-fastnsf/bin/python"
SCENE=25e5c600-36fe-3245-9cc0-40ef91620c22
T0=315966113460081000
T1=315966113560278000
W=$(mktemp -d "$P/vehicle81-rerun.XXXXXX")
mkdir -p "$W/data/val" "$W/run"
ln -s "$R/data/full/val/$SCENE.h5" "$W/data/val/"
cp "$R/data/full/val/index_total.pkl" "$W/data/val/"
"$PY" - "$R/data/full/val/index_eval.pkl" "$W/data/val/index_eval.pkl" "$SCENE" "$T0" <<'PYTHON'
import pickle
import sys
src, dst, scene, stamp = sys.argv[1:]
with open(src, "rb") as stream:
    rows = [row for row in pickle.load(stream) if (str(row[0]), str(row[1])) == (scene, stamp)]
assert len(rows) == 1
with open(dst, "xb") as stream:
    pickle.dump(rows, stream)
PYTHON
printf 'scene_id,timestamp0,timestamp1\n%s,%s,%s\n' "$SCENE" "$T0" "$T1" > "$W/run/manifest.csv"
cd "$S"
CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
PYTHONPATH="$R:$S" AI206_FASTNSF_EXPORT_DIR="$W/run" "$PY" -u eval.py model=fastnsf \
  "dataset_path=$W/data" data_mode=val num_frames=2 leaderboard_version=1 checkpoint=null \
  supervised_flag=false wandb_mode=disabled +num_workers=0 +model.target.verbose=true \
  "hydra.run.dir=$W/run/hydra" 2>&1 | tee "$W/run/console.log"
```

## CPU 复算命令

脚本在 [scripts/recompute_vehicle_81.py](../scripts/recompute_vehicle_81.py)，复用旧图选点和位移计算方式，额外检查归档帧序、点序和掩码。使用含 NumPy、h5py 的 Python，输入应为可信原归档（含 pickle 索引）；输出到新目录。CSV 的 `source_index` 为原始 HDF5/NPZ 源点下标，从 0 开始，向量均以米计、位于目标 LiDAR 系。

```powershell
$Repo = 'D:\3D\project'
$Archive = 'D:\3D\fastnsf-results-full-20261117'
$Python = 'D:\3D\seflow-results\audit-env\Scripts\python.exe'
$Out = Join-Path $PWD ('vehicle-81-' + [guid]::NewGuid().ToString('N'))
& $Python -B (Join-Path $Repo 'docs\fastnsf\scripts\recompute_vehicle_81.py') $Archive --out $Out
```


[车辆 81 的 1000 步全轨迹诊断](failure-analysis/vehicle81-full-trajectory/README.md)
