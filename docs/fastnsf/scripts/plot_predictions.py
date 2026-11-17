"""Plot all panels in the target LiDAR coordinates and quantify high-error instances."""
import csv
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy.spatial import cKDTree

from src.utils.av2_eval import CATEGORY_TO_INDEX

records, run = (Path(v) for v in sys.argv[1:3])
with (run / "per-pair.csv").open(newline="") as stream:
    successful = [row for row in csv.DictReader(stream) if row["status"] == "ok"]
if not successful:
    raise SystemExit("No successful plots to generate")
names = {v: k for k, v in CATEGORY_TO_INDEX.items()}
scene = successful[0]["scene_id"]
src_h5 = records / "data" / "source" / f"{scene}.h5"
out = run / "figures"
out.mkdir(exist_ok=True)


def load(row, h5):
    a, b = row["timestamp0"], row["timestamp1"]
    with np.load(run / row["prediction"], allow_pickle=False) as f:
        origin = f["source_xyz"]
        ego = f["pose_flow"]
        pred = f["final_flow"] - ego
        mask = f["official_point_mask"]
    frame0, frame1 = h5[a], h5[b]
    gt = frame0["flow"][:] - ego
    instances = frame0["flow_instance_id"][:]
    categories = frame0["flow_category_indices"][:]
    target = frame1["lidar"][:, :3][~frame1["ground_mask"][:].reshape(-1)]
    anchor = origin + ego
    return origin, anchor, pred, gt, mask, instances, categories, target


def selection(row, h5):
    origin, anchor, pred, gt, mask, instances, cats, target = load(row, h5)
    dynamic = mask & (np.linalg.norm(gt, axis=1) >= 0.05)
    error = np.linalg.norm(pred - gt, axis=1)
    for instance in np.unique(instances[dynamic]):
        if instance < 0:
            continue
        group = dynamic & (instances == instance)
        count = int(group.sum())
        if count >= 30:
            cls = int(np.bincount(cats[group]).argmax())
            yield dict(row=row, instance=int(instance), category=names.get(cls, str(cls)),
                       count=count, epe=float(error[group].mean()))


def plot(ident, row, h5, focus=None, motion_max=2.5, error_max=2.5):
    origin, anchor, pred, gt, mask, instances, categories, target = load(row, h5)
    moving = mask & (np.linalg.norm(gt, axis=1) >= 0.05)
    error = np.linalg.norm(pred - gt, axis=1)
    if focus is None:
        shown = mask
        xlim, ylim = (-35, 35), (-35, 35)
    else:
        selected = moving & (instances == focus["instance"])
        center = np.median(anchor[selected, :2], axis=0)
        endpoints = np.concatenate([anchor[selected], anchor[selected] + gt[selected],
                                    anchor[selected] + pred[selected]])
        extent = max(3.0, np.max(np.abs(endpoints[:, :2] - center)) + 1.0)
        xlim = tuple(center[0] + np.array([-extent, extent]))
        ylim = tuple(center[1] + np.array([-extent, extent]))
        shown = (mask & (anchor[:, 0] >= xlim[0]) & (anchor[:, 0] <= xlim[1])
                 & (anchor[:, 1] >= ylim[0]) & (anchor[:, 1] <= ylim[1]))
    context = np.flatnonzero(shown)
    context = context[::max(1, len(context) // 11000)]
    arrows = np.flatnonzero(shown & moving)
    if focus is not None:
        arrows = np.flatnonzero(selected)
    arrows = arrows[::max(1, (len(arrows) + 349) // 350)]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.2), layout="constrained")
    motion_scale = Normalize(0, motion_max, clip=True)
    error_scale = Normalize(0, error_max, clip=True)
    for ax, label in zip(axes, ("FastNSF prediction", "Ground truth", "Endpoint error")):
        ax.set_title(label, fontweight="bold")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("Target LiDAR x (m)")
        ax.set_ylabel("Target LiDAR y (m)")
        ax.grid(alpha=.18)
        ax.scatter(anchor[context, 0], anchor[context, 1], s=2.5, color="#a1aab5", alpha=.48)
    for ax, flow in zip(axes[:2], (pred, gt)):
        colors = np.linalg.norm(flow[arrows], axis=1)
        ax.scatter(anchor[arrows, 0], anchor[arrows, 1], c=colors, s=6,
                   cmap="viridis", norm=motion_scale)
        ax.quiver(anchor[arrows, 0], anchor[arrows, 1], flow[arrows, 0], flow[arrows, 1],
                  colors, cmap="viridis", norm=motion_scale, angles="xy", scale_units="xy",
                  scale=1, width=.0035, headwidth=3.7, alpha=.9)
    axes[2].scatter(anchor[arrows, 0], anchor[arrows, 1], c=error[arrows], s=11,
                    cmap="magma_r", norm=error_scale)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=motion_scale, cmap="viridis"),
                 ax=list(axes[:2]), orientation="horizontal", fraction=.06, pad=.11,
                 label="Ego-compensated displacement (m per pair)", extend="max")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=error_scale, cmap="magma_r"),
                 ax=axes[2], orientation="horizontal", fraction=.06, pad=.11,
                 label="3D endpoint error (m)", extend="max")
    title = "AV2 demo val  |  FastNSF"
    if focus:
        title += f"  |  {focus['category']} instance {focus['instance']}  |  EPE {focus['epe']:.3f} m"
    fig.suptitle(title + f"\n{row['timestamp0']} → {row['timestamp1']}", fontsize=12)
    filename = f"{ident}_{row['timestamp0']}_{row['timestamp1']}.png"
    fig.savefig(out / filename, dpi=190)
    plt.close(fig)
    return filename


with h5py.File(src_h5, "r") as h5:
    candidates = sorted((case for row in successful for case in selection(row, h5)),
                        key=lambda item: item["epe"], reverse=True)
    cases = []
    for case in candidates:
        if any(c["row"]["timestamp0"] == case["row"]["timestamp0"] or
               (c["instance"], c["category"]) == (case["instance"], case["category"]) for c in cases):
            continue
        cases.append(case)
        if len(cases) == 2:
            break
    chosen = sorted(successful, key=lambda row: float(row["epe_m"]))
    typical_pool = [r for r in chosen if r["timestamp0"] not in {c["row"]["timestamp0"] for c in cases}]
    typical = typical_pool[len(typical_pool)//2] if typical_pool else chosen[len(chosen)//2]
    outcome = {"selection": "Typical pair: median point EPE after excluding failure examples. Failure cases: highest dynamic instance mean EPE, at least 30 points, distinct pairs and instance IDs.",
               "coordinates": "Target LiDAR frame, identical view and arrow scale per panel; arrows start at ego-warped source points. 3D values underpin colors, arrows are XY.",
               "motion_color_max_m_per_pair": 2.5, "error_color_max_m": 2.5,
               "typical": dict(filename=plot("typical", typical, h5), **typical), "failures": []}
    for index, case in enumerate(cases, 1):
        row = case["row"]
        origin, anchor, pred, gt, mask, instances, cats, target = load(row, h5)
        selected = mask & (np.linalg.norm(gt, axis=1) >= 0.05) & (instances == case["instance"])
        truth = gt[selected]
        estimated = pred[selected]
        gt_norm = np.linalg.norm(truth, axis=1)
        along_gt = np.einsum("ij,ij->i", estimated, truth) / gt_norm
        target_tree = cKDTree(target[np.isfinite(target).all(axis=1)])
        pred_nn, _ = target_tree.query(anchor[selected] + estimated)
        gt_nn, _ = target_tree.query(anchor[selected] + truth)
        lower, upper = np.array([-51.2, -51.2, -3]), np.array([51.2, 51.2, 3])
        outside = ((origin[selected] < lower) | (origin[selected] > upper)).any(axis=1)
        outcome["failures"].append({
            "figure": plot(f"failure-{index}", row, h5, focus=case),
            "scene_id": row["scene_id"], "timestamp0": row["timestamp0"], "timestamp1": row["timestamp1"],
            "instance_id": case["instance"], "category": case["category"], "dynamic_points": case["count"],
            "mean_epe_m": case["epe"], "mean_true_motion_m": float(gt_norm.mean()),
            "mean_predicted_motion_m": float(np.linalg.norm(estimated, axis=1).mean()),
            "mean_pred_projected_on_gt_m": float(along_gt.mean()),
            "mean_nearest_target_dist_pred_m": float(pred_nn.mean()),
            "mean_nearest_target_dist_gt_m": float(gt_nn.mean()),
            "outside_model_range_points": int(outside.sum()),
            "fraction_epe_above_0_1m": float(np.mean(np.linalg.norm(estimated-truth, axis=1) > .1)),
        })
(out / "figure-evidence.json").write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")
for item in outcome["failures"]:
    print(json.dumps(item))
