"""Generate the numerical sections of the experiment report from CSV."""
import csv
import json
from pathlib import Path
import sys


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


folder = Path(sys.argv[1])
summary = read(folder / "summary.csv")
frames = read(folder / "per-frame.csv")
target = json.loads((folder / "choice.json").read_text())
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
