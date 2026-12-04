"""Generate slide-ready figures from the measured CSV files."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    return float(row[key])


def save(fig, folder, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


folder = Path(sys.argv[1])
summary = table(folder / "summary.csv")
vehicles = table(folder / "vehicles.csv")
cutoff = min(number(row, "fd_m") for row in summary)*1.05
choice = min((row for row in summary if number(row,"fd_m")<=cutoff),key=lambda row:number(row,"mean_optimization_s"))
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(8.4, 4.9), layout="constrained")
for row in summary:
    baseline = row["patience"] == "10"
    candidate = row == choice
    x, y = (number(row,k) for k in ("mean_optimization_s","fd_m"))
    color = "#087b73" if candidate else ("#ba4520" if baseline else "#244666")
    ax.scatter(x, y, s=120 if candidate or baseline else 55, marker="D" if candidate else ("s" if baseline else "o"),
               color=color, zorder=3)
    label=row["patience"] + ("  baseline" if baseline else "") + ("  candidate" if candidate else "")
    ax.annotate(label,(x,y),xytext=(9,7),textcoords="offset points",color=color)
ax.axhline(cutoff, color="#6d7782", ls="--", lw=1.2, label="1.05 × minimum FD")
ax.margins(x=.18, y=.19)
ax.set(xlabel="Mean optimization time per pair (s)",ylabel="Foreground dynamic EPE (m)",
       title="FastNSF early stopping · 31 AV2 demo val pairs")
ax.grid(alpha=.2)
ax.legend(frameon=False, loc="best")
save(fig, folder, "patience-tradeoff")

fig, axes = plt.subplots(2, 2, figsize=(11.3, 5.6), sharey="row", layout="constrained",
                         gridspec_kw={"height_ratios": [4, 1]})
for vehicle, ax, footer in zip(("81","52"),axes[0],axes[1]):
    rows=sorted((row for row in vehicles if row["vehicle"]==vehicle),key=lambda row:int(row["patience"]))
    patience=[int(row["patience"]) for row in rows]
    ax.plot(patience,[number(row,"vehicle_epe_m") for row in rows],"-o",color="#087b73",lw=2)
    ax.set(title=f"Vehicle {vehicle} · {rows[0]['vehicle_points']} points", xlabel="Patience", xticks=patience)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
    footer.axis("off")
    grid=footer.table(cellText=[[f"{number(row,'optimization_s'):.3f}" for row in rows]],
                      colLabels=patience,rowLabels=["Time (s)"],loc="center",cellLoc="center")
    grid.auto_set_font_size(False)
    grid.set_fontsize(9)
    for cell in grid.get_celld().values():
        cell.set_edgecolor("#dce4eb")
axes[0,0].set_ylabel("Vehicle 3D EPE (m)")
fig.suptitle("FastNSF case studies · shared starting state within each pair", fontweight="bold")
save(fig, folder, "vehicle-patience")
