"""Plot matched instance EPE and residual motion from the archived scores."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


table = Path(sys.argv[1])
with table.open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True, layout="constrained")
for vehicle, ax in zip(("81", "52"), axes):
    fast, se = [r for r in rows if r["vehicle"] == vehicle]
    bars = ax.bar(["FastNSF", "SeFlow"], [float(r["epe_m"]) for r in (fast, se)],
                  color=["#576d8b", "#278167"])
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_title(f"Vehicle {vehicle} | {se['points']} matched points")
    ax.set_ylim(0, 2.4)
    ax.grid(axis="y", alpha=.2)
axes[0].set_ylabel("Mean 3D endpoint error (m)")
fig.suptitle("AV2 demo val | Archived predictions, shared FastNSF truth and mask")
for extension in ("png", "pdf"):
    fig.savefig(table.with_name(f"vehicle-comparison.{extension}"), dpi=180)
