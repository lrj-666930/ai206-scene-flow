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
