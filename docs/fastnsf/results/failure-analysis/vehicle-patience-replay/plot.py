"""Render the seven actual snapshot replays per vehicle."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
with (root/"vehicles.csv").open(newline="") as stream:
    rows=list(csv.DictReader(stream))
plt.rcParams.update({"font.size":12,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(2,2,figsize=(11.5,5.5),sharey="row",layout="constrained",
                     gridspec_kw={"height_ratios":[4,1]})
for car,source,ax,footer in zip(("81","52"),
                               ("original A/B snapshot","sweep snapshot"),axes[0],axes[1]):
    case=sorted((row for row in rows if row["vehicle"]==car),key=lambda row:int(row["patience"]))
    x=[int(row["patience"]) for row in case]
    assert x==[5,10,20,30,50,60,70]
    ax.plot(x,[float(row["vehicle_epe_m"]) for row in case],"-o",color="#087b73" if car=="81" else "#285b91",lw=2)
    ax.set(title=f"Vehicle {car} · {case[0]['vehicle_points']} points\n{source}",
           xlabel="Patience",xticks=x,ylim=(0,2.22))
    ax.grid(alpha=.22)
    footer.axis("off")
    table=footer.table(cellText=[[f"{float(row['optimization_s']):.3f}" for row in case]],
                       colLabels=x,rowLabels=["Time (s)"],loc="center",cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#dce4eb")
axes[0,0].set_ylabel("Vehicle 3D EPE (m)")
fig.suptitle("FastNSF patience sweep from saved starting states",fontweight="bold")
for ext in ("png","pdf"):
    fig.savefig(root/f"vehicle-patience.{ext}",dpi=220,bbox_inches="tight",facecolor="white")
