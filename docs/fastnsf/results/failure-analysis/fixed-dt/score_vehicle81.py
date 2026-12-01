"""Compare diagnostic runs against fixed AV2 source indices and archived predictions."""

import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np

SCENE = "25e5c600-36fe-3245-9cc0-40ef91620c22"
FIRST = "315966113460081000"
SECOND = "315966113560278000"
PAIR = dict(scene_id=SCENE, timestamp0=FIRST, timestamp1=SECOND)
ARTIFACT = Path("predictions") / SCENE / f"{FIRST}_{SECOND}.npz"


def load_prediction(path):
    with np.load(path, allow_pickle=False) as saved:
        for key, value in PAIR.items():
            assert saved[key].item() == value, key
        return [saved[key] for key in ("source_xyz", "final_flow", "pose_flow", "official_point_mask")]


def score(flow, pose, truth, points):
    observed, predicted = truth[points] - pose[points], flow[points] - pose[points]
    return {
        "vehicle_points": int(points.sum()),
        "true_motion_mean_m": float(np.linalg.norm(observed, axis=1).mean()),
        "predicted_motion_mean_m": float(np.linalg.norm(predicted, axis=1).mean()),
        "vehicle_epe_m": float(np.linalg.norm(predicted - observed, axis=1).mean()),
    }


def audit_run(run, xyz, truth, old_pose, old_mask, points):
    event, = [json.loads(line) for line in (run / "pair-events.jsonl").read_text().splitlines()]
    assert event["status"] == "ok" and all(event[key] == value for key, value in PAIR.items())
    assert event["points_eval"] == int(old_mask.sum())
    new_xyz, flow, pose, mask = load_prediction(run / ARTIFACT)
    np.testing.assert_array_equal(xyz, new_xyz)
    np.testing.assert_array_equal(old_mask, mask)
    np.testing.assert_allclose(old_pose, pose, atol=5e-5, rtol=0)
    assert np.isfinite(flow).all() and flow.shape == truth.shape
    meta = json.loads((run / "optimization.json").read_text())
    with (run / "loss.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    losses = np.array([float(row["loss"]) for row in records])
    assert meta["forward_steps"] == len(losses)
    assert [int(row["step_1_based"]) for row in records] == list(range(1, len(losses) + 1))
    assert [int(row["step_1_based"]) for row in records if int(row["exported"])] == [meta["export_step"]]
    assert np.flatnonzero(losses == np.nanmin(losses))[-1] + 1 == meta["export_step"]
    assert meta["seed"] == 42069 and meta["itr_num"] == 5000 and meta["min_delta"] == 5e-5
    if meta["stop_reason"] == "max_iterations":
        assert meta["forward_steps"] == meta["optimizer_steps"] == meta["itr_num"]
    else:
        assert meta["forward_steps"] == meta["optimizer_steps"] + 1
    metrics = score(flow, pose, truth, points)
    metrics.update(meta, model_seconds=event["model_seconds"],
                   process_wall_seconds=float((run / "wall-seconds.txt").read_text()))
    return metrics, losses, flow


def main():
    archive, work = map(Path, sys.argv[1:3])
    with h5py.File(archive / "data/full/val" / f"{SCENE}.h5", "r") as data:
        source = data[FIRST]
        xyz, truth = source["lidar"][:, :3], source["flow"][:]
        instance, category, release, ground, valid = (
            source[key][:].reshape(-1)
            for key in ("flow_instance_id", "flow_category_indices", "eval_mask", "ground_mask", "flow_is_valid")
        )
    old_xyz, old_flow, old_pose, old_mask = load_prediction(archive / "full" / ARTIFACT)
    np.testing.assert_array_equal(xyz, old_xyz)
    valid_all = release.astype(bool) & ~ground.astype(bool) & valid.astype(bool)
    for vectors in (xyz, truth, old_pose, old_flow):
        valid_all &= np.isfinite(vectors).all(axis=1)
    valid_all &= np.linalg.norm(xyz[:, :2], axis=1) <= 35
    np.testing.assert_array_equal(valid_all, old_mask)
    points = old_mask & (instance == 81) & (np.linalg.norm(truth - old_pose, axis=1) >= 0.05)
    assert int(points.sum()) == 753 and (category[points] == 19).all()
    old = score(old_flow, old_pose, truth, points)
    np.testing.assert_allclose(
        [old[k] for k in ("true_motion_mean_m", "predicted_motion_mean_m", "vehicle_epe_m")],
        [1.999117136001587, 0.051007624715566635, 2.0354785919189453], rtol=0, atol=2e-6,
    )
    result = {"pair": PAIR, "instance_id": 81, "archived": old}
    fresh = {}
    for label, patience in (("A", 10), ("B", 50)):
        run = work / label
        if not (run / "pair-events.jsonl").is_file():
            continue
        report, losses, flow = audit_run(run, xyz, truth, old_pose, old_mask, points)
        assert report["early_patience"] == patience
        result[label] = report
        fresh[label] = (losses, flow)
    assert "A" in fresh
    result["A_minus_archived_epe_m"] = result["A"]["vehicle_epe_m"] - old["vehicle_epe_m"]
    if "B" in fresh:
        first, second = result["A"], result["B"]
        a_loss, a_flow = fresh["A"]
        b_loss, b_flow = fresh["B"]
        common = min(len(a_loss), len(b_loss))
        result["B_minus_A"] = {
            "forward_steps": second["forward_steps"] - first["forward_steps"],
            "vehicle_epe_m": second["vehicle_epe_m"] - first["vehicle_epe_m"],
            "predicted_motion_mean_m": second["predicted_motion_mean_m"] - first["predicted_motion_mean_m"],
            "same_export_step": first["export_step"] == second["export_step"],
            "same_model_input": first["model_input_sha256"] == second["model_input_sha256"],
            "same_initial_weights": first["initial_weights_sha256"] == second["initial_weights_sha256"],
            "same_distance_map": first["distance_map_sha256"] == second["distance_map_sha256"],
            "common_prefix_loss_max_abs_delta": float(np.max(np.abs(a_loss[:common] - b_loss[:common]))),
            "selected_flow_max_abs_delta_m": float(np.max(np.abs(a_flow[points] - b_flow[points]))),
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
