"""Generate the numerical sections of the experiment report from CSV."""
import csv
import json
from pathlib import Path
import sys


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


folder, old_file = map(Path, sys.argv[1:3])
summary = read(folder / "summary.csv")
vehicles = read(folder / "vehicles.csv")
frames = read(folder / "per-frame.csv")
target = json.loads((folder / "choice.json").read_text())
old = {str(item["instance_id"]): item for item in json.loads(old_file.read_text())["failures"]}
base = next(row for row in summary if row["patience"] == "10")
chosen = next(row for row in summary if int(row["patience"]) == target["choice"]["patience"])
delta = {key: float(chosen[key])-float(base[key]) for key in ("fd_m","epe_m","mean_optimization_s")}
print("## 31 对五档结果\n")
print("| 耐心值 | 成功 | FD 有效帧 | 平均优化时间（s/对） | FD（m） | 整体点加权 EPE（m） | Three-way EPE（m） |")
print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for row in summary:
    print(f"| {row['patience']} | {row['success']}/31 | {row['fd_valid_frames']} | "
          f"{float(row['mean_optimization_s']):.6f} | {float(row['fd_m']):.6f} | "
          f"{float(row['epe_m']):.6f} | {float(row['three_way_epe_m']):.6f} |")
print(f"\n**旧 31 对上的候选折中值为 {chosen['patience']}。** 五档最低 FD 的 1.05 倍为 "
      f"{target['fd_limit_m']:.6f} m。相对原配置 10，平均耗时变化 "
      f"{delta['mean_optimization_s']:+.6f} s/对，FD 变化 {delta['fd_m']:+.6f} m，"
      f"整体 EPE 变化 {delta['epe_m']:+.6f} m。样本来自同一场景。\n")
missing = [int(row["index"]) for row in frames if row["patience"]=="10" and row["fd_points"]=="0"]
print(f"无有效 FD 点的帧对（从 1 开始）为 {missing if missing else '无'}。\n")
print("## 两辆车的七档对照\n")
for vehicle in ("81","52"):
    cases = {int(row["patience"]): row for row in vehicles if row["vehicle"]==vehicle}
    baseline=cases[10]
    old_pred=old[vehicle]["mean_predicted_motion_m"]
    old_epe=old[vehicle]["mean_epe_m"]
    pred=float(baseline["mean_pred_motion_m"])
    truth=float(baseline["mean_true_motion_m"])
    conclusion="本轮复现了近零预测现象" if pred/truth <= .05 else "本轮没有复现近零预测现象"
    print(f"### 车辆 {vehicle}\n")
    print(f"帧对 `{baseline['timestamp0']}` → `{baseline['timestamp1']}`，固定 {baseline['vehicle_points']} 个计分点，"
          f"真值均值 {truth:.6f} m。旧预测均值 {old_pred:.6f} m，旧 EPE {old_epe:.6f} m。"
          f"本轮 10 档预测 {pred:.6f} m，EPE {float(baseline['vehicle_epe_m']):.6f} m，"
          f"{conclusion}（以预测幅度不超过真值 5% 描述该现象）。\n")
    print("| 耐心值 | 前向 / 更新 | 导出步 | 停止原因 | 优化时间（s） | 预测位移（m） | EPE（m） |")
    print("| ---: | --- | ---: | --- | ---: | ---: | ---: |")
    for patience,row in sorted(cases.items()):
        why={"early_stopping":"早停","max_iterations":"达到上限","nonfinite_loss":"损失非有限"}[row["stop_reason"]]
        print(f"| {patience} | {row['forward_steps']} / {row['optimizer_steps']} | {row['export_step']} | {why} | "
              f"{float(row['optimization_s']):.6f} | {float(row['mean_pred_motion_m']):.6f} | "
              f"{float(row['vehicle_epe_m']):.6f} |")
    print()
    for before,after in ((50,60),(60,70)):
        t=float(cases[after]["optimization_s"])-float(cases[before]["optimization_s"])
        e=float(cases[after]["vehicle_epe_m"])-float(cases[before]["vehicle_epe_m"])
        detail="，耗时增加且误差回升" if t>0 and e>0 else ""
        print(f"- {before} → {after} 的耗时变化 {t:+.6f} s，EPE 变化 {e:+.6f} m{detail}。")
    print()
