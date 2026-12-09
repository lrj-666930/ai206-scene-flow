import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
with (root / "trajectory.csv").open() as stream:
    rows = list(csv.DictReader(stream))
steps = [int(row["step_1_based"]) for row in rows]
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
for ax, column, label in zip(axes, ("scene_loss", "vehicle_epe_m"), ("Scene loss", "Vehicle 81 EPE (m)")):
    values = [float(row[column]) for row in rows]
    ax.plot(steps, values, color="#245583", linewidth=1.3)
    ax.axvspan(1, 200, color="#eeeade", label="Original patience 70 budget")
    for step, color, name in ((130,"#aa4520","Original export"),(334,"#22825a","Lowest vehicle EPE"),
                              (992,"#824c91","Lowest scene loss")):
        ax.scatter(step, values[step-1], color=color, label=f"{name} ({step})", zorder=3)
    ax.set_ylabel(label)
    ax.grid(alpha=.22)
axes[0].legend(ncol=2, fontsize=8)
axes[-1].set_xlabel("Forward step (before optimizer update)")
fig.savefig(root / "trajectory.png", dpi=180)
fig.savefig(root / "trajectory.pdf")
print(min(rows[:200], key=lambda row: float(row["vehicle_epe_m"])))
