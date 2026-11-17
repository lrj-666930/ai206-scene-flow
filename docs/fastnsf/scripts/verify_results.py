"""Verify predictions against the actual loader and re-aggregate with OpenSceneFlow."""
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch
from src.dataset import HDF5Dataset
from src.utils.av2_eval import FOREGROUND_BACKGROUND_BREAKDOWN
from src.utils.eval_metric import OfficialMetrics, evaluate_leaderboard, evaluate_leaderboard_v2, evaluate_ssf

records, run = (Path(v).resolve() for v in sys.argv[1:3])
set_name = sys.argv[3]
assert (run / "exit-code.txt").read_text().strip() == "0"
with (run / "manifest.csv").open(newline="") as stream:
    manifest = list(csv.DictReader(stream))
ds = HDF5Dataset(str(records / "data" / set_name / "val"), n_frames=2, eval=True, leaderboard_version=1)
assert len(ds) == len(manifest) == (1 if set_name == "single" else 31)
events = {}
if (run / "pair-events.jsonl").is_file():
    for line in (run / "pair-events.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row["scene_id"], row["timestamp0"])
        assert key not in events, key
        events[key] = row
metrics = OfficialMetrics()
rows = []
total_error = 0.0
total_points = 0
categories = {k.value: v for k, v in FOREGROUND_BACKGROUND_BREAKDOWN.items()}
for i, pair in enumerate(manifest):
    scene, a, b = (pair[k] for k in ("scene_id", "timestamp0", "timestamp1"))
    event = events.pop((scene, a), {"status": "missing", "error": "No status recorded"})
    row = dict(pair, **{k: v for k, v in event.items() if k not in pair})
    rows.append(row)
    if event["status"] != "ok":
        continue
    assert event["timestamp1"] == b
    item = ds[i]
    assert item["scene_id"] == scene and str(item["timestamp"]) == a
    with np.load(run / "predictions" / scene / f"{a}_{b}.npz", allow_pickle=False) as artifact:
        for key, value in pair.items():
            assert artifact[key].item() == value
        np.testing.assert_array_equal(artifact["source_xyz"], item["pc0"])
        pred, rigid, saved_mask = (artifact[k] for k in ("final_flow", "pose_flow", "official_point_mask"))
    gt = item["flow"]
    assert pred.shape == gt.shape == rigid.shape == item["pc0"].shape
    assert np.isfinite(pred).all() and np.isfinite(rigid).all()
    as_tensor = torch.from_numpy
    pc, est, ego, truth, valid, cat, common = (
        as_tensor(x) for x in (item["pc0"], pred, rigid, gt, item["flow_is_valid"],
                               item["flow_category_indices"], item["eval_mask"]))
    common = common.bool()
    args = tuple(x[common] for x in (est, ego, pc, truth, valid, cat))
    v1 = evaluate_leaderboard(*args)
    for metric, value in v1.items():
        assert math.isclose(value, row[metric], rel_tol=2e-5, abs_tol=1e-7), (a, metric, value, row[metric])
    metrics.step(v1, evaluate_leaderboard_v2(*args), evaluate_ssf(*args))
    expected = (common & valid.bool() & ~pc.isnan().any(dim=1) & ~truth.isnan().any(dim=1)
                & (torch.linalg.vector_norm(pc[:, :2], dim=-1) <= 35.0)).numpy()
    np.testing.assert_array_equal(saved_mask, expected)
    res_error = np.linalg.norm(pred[saved_mask].astype(np.float64) - gt[saved_mask].astype(np.float64), axis=1)
    assert len(res_error) == event["points_eval"] > 0
    assert math.isclose(res_error.mean(), event["epe_m"], rel_tol=1e-6, abs_tol=1e-9)
    total_error += res_error.sum()
    total_points += len(res_error)
    speed = np.linalg.norm(gt - rigid, axis=1)
    dynamic = saved_mask & (speed >= 0.05)
    foreground = np.isin(item["flow_category_indices"], categories["Foreground"])
    fd = dynamic & foreground
    fs = saved_mask & ~dynamic & foreground
    bs = saved_mask & ~dynamic & np.isin(item["flow_category_indices"], categories["Background"])
    lower, upper = np.array([-51.2, -51.2, -3]), np.array([51.2, 51.2, 3])
    outside = dynamic & ((item["pc0"] < lower) | (item["pc0"] > upper)).any(axis=1)
    def dynamic_mean(values):
        return float(np.mean(values[dynamic])) if dynamic.any() else None
    row.update({
        "points_fd": int(fd.sum()), "points_fs": int(fs.sum()), "points_bs": int(bs.sum()),
        "points_dynamic": int(dynamic.sum()), "points_dynamic_outside_model_range": int(outside.sum()),
        "outside_range_epe_m": float(np.linalg.norm(pred[outside] - gt[outside], axis=1).mean()) if outside.any() else None,
        "dynamic_epe_m": dynamic_mean(np.linalg.norm(pred - gt, axis=1)),
        "dynamic_rigid_baseline_epe_m": dynamic_mean(speed),
        "dynamic_gt_motion_m": dynamic_mean(speed),
        "dynamic_est_motion_m": dynamic_mean(np.linalg.norm(pred - rigid, axis=1)),
        "prediction": f"predictions/{scene}/{a}_{b}.npz",
    })
assert not events, list(events)
success = [row for row in rows if row["status"] == "ok"]
fieldnames = list(dict.fromkeys(k for row in rows for k in row))
with (run / "per-pair.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
if not success:
    raise SystemExit("No validated predictions")

metrics.normalize()
def scalar(value):
    return float(value) if np.isfinite(value) else None
raw = (run / "hydra" / "output.log").read_text()
assert "Version 1 Metric on EPE Three-way" in raw and "Version 2 Metric on Normalized Category-based" in raw
for key, value in metrics.epe_3way.items():
    printed = re.search(rf"^\s*{re.escape(key)}\s+([-+.0-9eE]+)\s*$", raw, re.M)
    assert printed and math.isclose(float(printed.group(1)), value, rel_tol=5e-6, abs_tol=5e-8), (key, value)
bnepe = metrics.bucketed["Mean"]["Dynamic"]
printed = re.search(r"^\|\s*Mean\s*\|\s*[^|]+\|\s*([-+.0-9eE]+|nan)\s*\|", raw, re.M)
assert printed and ((np.isnan(bnepe) and printed.group(1) == "nan")
                    or math.isclose(float(printed.group(1)), bnepe, rel_tol=5e-6, abs_tol=5e-8)), bnepe
matrix = metrics.bucketedMatrix
with (run / "speed-buckets.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["class", "lower_motion_m_per_pair", "upper_motion_m_per_pair", "count",
                     "epe_m", "mean_gt_motion_m_per_pair", "normalized_epe", "status"])
    for cls in matrix.class_names:
        es, speeds, counts = matrix.get_class_entries(cls)
        for index, (low, high) in enumerate(matrix.range_buckets):
            count = int(counts[index])
            norm = float(es[index] / speeds[index]) if index and count else None
            writer.writerow([cls, low, high, count, scalar(es[index]), scalar(speeds[index]), norm,
                             "observed" if count else "unobserved"])

elapsed = [row["model_seconds"] for row in success]
wall = dict(s.split("=", 1) for s in (run / "wall-time.txt").read_text().splitlines() if "=" in s)
summary = {
    "scope": "AV2 demo val single scene, %d frame pairs" % len(manifest),
    "scheduled": len(manifest), "success": len(success), "failed": len(rows) - len(success),
    "epe_point_weighted_m": float(total_error / total_points), "eval_points": total_points,
    "three_way_epe_m": {k: scalar(v) for k, v in metrics.epe_3way.items() if k != "IoU"},
    "dynamic_iou": scalar(metrics.epe_3way["IoU"]),
    "mean_dynamic_bnepe": scalar(bnepe),
    "bucket_classes": {cls: {"static_epe_m": scalar(values["Static"]), "dynamic_bnepe": scalar(values["Dynamic"]),
                             "observed_dynamic_buckets": int(np.count_nonzero(matrix.get_class_entries(cls)[2][1:])),
                             "total_dynamic_buckets": len(matrix.range_buckets)-1}
                       for cls, values in metrics.bucketed.items() if cls != "Mean"},
    "three_way_frames_with_points": {k: sum(r["points_" + k.lower()] > 0 for r in success)
                                     for k in ("FD", "FS", "BS")},
    "method_seconds": {"sum": sum(elapsed), "mean": float(np.mean(elapsed)),
                       "median": float(np.median(elapsed)), "min": min(elapsed), "max": max(elapsed)},
    "execution_wall_seconds": float(wall["wall_seconds"]),
    "peak_cuda_allocated_mib": max(r["peak_allocated_bytes"] for r in success)/2**20,
    "peak_cuda_reserved_mib": max(r["peak_reserved_bytes"] for r in success)/2**20,
}
(run / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
print(json.dumps(summary, indent=2, allow_nan=False))
