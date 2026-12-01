"""Re-score the AV2 FastNSF failure using the original archive and plot rules."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import h5py
import numpy as np


def matching_row(path, pair):
    with path.open(newline="", encoding="utf-8") as stream:
        row, = (row for row in csv.DictReader(stream) if all(row[key] == value for key, value in pair.items()))
    return row


def load_index(path):
    with path.open("rb") as stream:
        return [(str(scene), str(timestamp)) for scene, timestamp in pickle.load(stream)]


def transform_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Trusted FastNSF archive (contains original pickle indexes)")
    parser.add_argument("--instance", type=int, choices=(81, 52), default=81)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    archive = args.archive
    run = archive / "full"
    old, = (case for case in json.loads((run / "figures/figure-evidence.json").read_text())["failures"]
            if case["instance_id"] == args.instance)
    pair = {key: old[key] for key in ("scene_id", "timestamp0", "timestamp1")}
    scene, first, second = pair.values()
    row = matching_row(run / "per-pair.csv", pair)
    matching_row(run / "manifest.csv", pair)
    assert row["status"] == "ok"
    val = archive / "data/full/val"
    eval_index = load_index(val / "index_eval.pkl").index((scene, first))
    timeline = load_index(val / "index_total.pkl")
    timeline_index = timeline.index((scene, first))
    assert timeline[timeline_index + 1] == (scene, second)
    prediction = run / row["prediction"]
    h5_path = val / f"{scene}.h5"
    with h5py.File(h5_path, "r") as data, h5py.File(archive / "data/source" / h5_path.name, "r") as original:
        frame0, frame1 = data[first], data[second]
        for stamp, frame, keys in (
            (first, frame0, ("lidar", "pose", "ground_mask", "ego_motion", "flow", "flow_is_valid",
                             "flow_category_indices", "flow_instance_id", "eval_mask")),
            (second, frame1, ("lidar", "pose", "ground_mask")),
        ):
            for key in keys:
                np.testing.assert_array_equal(frame[key][:], original[stamp][key][:])
        xyz, target = frame0["lidar"][:, :3], frame1["lidar"][:, :3]
        pose0, pose1 = frame0["pose"][:], frame1["pose"][:]
        ground0, ground1 = (frame["ground_mask"][:].reshape(-1).astype(bool) for frame in (frame0, frame1))
        truth_total = frame0["flow"][:]
        instance, category, valid, release = (
            frame0[key][:].reshape(-1) for key in
            ("flow_instance_id", "flow_category_indices", "flow_is_valid", "eval_mask")
        )
        ego_model = frame0["ego_motion"][:]
    with np.load(prediction, allow_pickle=False) as saved:
        for key, value in pair.items():
            assert str(saved[key].item()) == value, key
        np.testing.assert_array_equal(xyz, saved["source_xyz"])
        total_pred, rigid, official = (saved[key] for key in ("final_flow", "pose_flow", "official_point_mask"))
    assert xyz.shape == truth_total.shape == total_pred.shape == rigid.shape
    assert official.shape == (len(xyz),)
    pose_relative = np.linalg.solve(pose1.astype(np.float64), pose0.astype(np.float64))
    rebuilt_rigid = transform_points(xyz.astype(np.float64), pose_relative) - xyz
    np.testing.assert_allclose(rigid, rebuilt_rigid, rtol=0, atol=5e-5)
    np.testing.assert_allclose(ego_model, pose_relative, rtol=0, atol=5e-5)

    finite = np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in (xyz, truth_total, total_pred, rigid)])
    near = np.linalg.norm(xyz[:, :2], axis=1) <= 35
    expected = release.astype(bool) & ~ground0 & valid.astype(bool) & finite & near
    np.testing.assert_array_equal(expected, official)
    assert int(official.sum()) == int(row["points_eval"])
    truth, estimated = truth_total - rigid, total_pred - rigid
    truth_length = np.linalg.norm(truth, axis=1)
    estimation_length = np.linalg.norm(estimated, axis=1)
    error = np.linalg.norm(estimated - truth, axis=1)
    in_vehicle = instance == old["instance_id"]
    selected = official & (truth_length >= 0.05) & in_vehicle
    ids = np.flatnonzero(selected)
    np.testing.assert_array_equal(np.unique(category[selected]), [19])
    np.testing.assert_allclose(
        error[selected], np.linalg.norm(total_pred[selected] - truth_total[selected], axis=1),
        rtol=0, atol=2e-6,
    )
    lower = np.array([-51.2, -51.2, -3], dtype=np.float32)
    upper = np.array([51.2, 51.2, 3], dtype=np.float32)
    inputs0 = ~ground0 & ((xyz >= lower) & (xyz <= upper)).all(axis=1)
    inputs1 = ~ground1 & ((target >= lower) & (target <= upper)).all(axis=1)
    assert inputs0[selected].all()
    result = {
        **pair, "instance_id": int(old["instance_id"]), "category": old["category"],
        "category_id": int(category[ids[0]]), "eval_index_zero_based": eval_index,
        "source_timeline_index_zero_based": timeline_index, "target_timeline_index_zero_based": timeline_index + 1,
        "gap_ns": int(second) - int(first),
        "source_points": len(xyz), "target_points": len(target),
        "official_eval_points": int(official.sum()),
        "raw_instance_points": int(in_vehicle.sum()),
        "instance_points_after_official_mask": int((in_vehicle & official).sum()),
        "recomputed": {
            "dynamic_points": len(ids), "mean_true_motion_m": float(truth_length[ids].mean()),
            "mean_predicted_motion_m": float(estimation_length[ids].mean()),
            "mean_epe_m": float(error[ids].mean()),
        },
        "model_input_points_source": int(inputs0.sum()), "model_input_points_target": int(inputs1.sum()),
        "pose_flow_rebuild_max_component_error_m": float(np.max(np.abs(rigid - rebuilt_rigid))),
        "reconstructed_full_pair_epe_m": float(np.linalg.norm(
            total_pred[official].astype(np.float64) - truth_total[official].astype(np.float64), axis=1
        ).mean()),
        "full_pair_event_epe_m": float(row["epe_m"]),
        "model_seconds": float(row["model_seconds"]),
    }
    result["old_figure"] = {key: old[key] for key in result["recomputed"]}
    assert result["recomputed"]["dynamic_points"] == old["dynamic_points"]
    np.testing.assert_allclose(
        list(result["recomputed"].values()), list(result["old_figure"].values()), rtol=0, atol=2e-6
    )
    np.testing.assert_allclose(result["reconstructed_full_pair_epe_m"], result["full_pair_event_epe_m"],
                               rtol=1e-6, atol=1e-9)
    anchor = xyz + rigid
    args.out.mkdir(parents=True, exist_ok=False)
    summary = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.out / f"vehicle-{args.instance}-metrics.json").write_text(summary, encoding="utf-8")
    with (args.out / f"vehicle-{args.instance}-points.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_index", "anchor_x_m", "anchor_y_m", "anchor_z_m",
                         "gt_dx_m", "gt_dy_m", "gt_dz_m", "pred_dx_m", "pred_dy_m", "pred_dz_m",
                         "gt_motion_m", "pred_motion_m", "epe_m"])
        for index in ids:
            writer.writerow([index, *anchor[index], *truth[index], *estimated[index],
                             truth_length[index], estimation_length[index], error[index]])
    print(summary, end="")


if __name__ == "__main__":
    main()
