"""Build and validate two local-index subsets with OpenSceneFlow's HDF5Dataset."""
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import h5py
import numpy as np

from src.dataset import HDF5Dataset


class IndexReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected non-primitive index type: {module}.{name}")


def load_index(path):
    with path.open("rb") as handle:
        return IndexReader(handle).load()


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


root = Path(sys.argv[1]).resolve()
source = root / "data" / "source"
with (root / "manifest.csv").open(newline="") as stream:
    manifest = list(csv.DictReader(stream))
assert len(manifest) == 31
scene, = {row["scene_id"] for row in manifest}
h5_path = source / (scene + ".h5")
total = [list(x) for x in load_index(source / "index_total.pkl") if x[0] == scene]
official = {(str(s), str(t)) for s, t in load_index(source / "index_eval.pkl")}
position = {str(t): i for i, (_, t) in enumerate(total)}
assert len(total) == len(position)
assert all(isinstance(t, (int, str)) for _, t in total)
assert [int(t) for _, t in total] == sorted(int(t) for _, t in total)
errors = []
eval_rows = []
for row in manifest:
    a, b = row["timestamp0"], row["timestamp1"]
    i = position.get(a)
    actual = str(total[i + 1][1]) if i is not None and i + 1 < len(total) else None
    if actual != b or (scene, a) not in official:
        errors.append({"source": a, "wanted_target": b, "actual_target": actual, "official_val": (scene, a) in official})
    else:
        eval_rows.append(total[i])
if errors:
    (root / "dataset-mismatches.json").write_text(json.dumps(errors, indent=2) + "\n")
    raise SystemExit(f"Pair mismatch: {errors}")
assert len({str(row[1]) for row in eval_rows}) == 31

for name, subset in (("single", eval_rows[:1]), ("full", eval_rows)):
    destination = root / "data" / name / "val"
    destination.mkdir(parents=True, exist_ok=True)
    if not (destination / h5_path.name).exists():
        os.link(h5_path, destination / h5_path.name)
    else:
        assert os.path.samefile(h5_path, destination / h5_path.name)
    for idx, rows in [("index_total.pkl", total), ("index_eval.pkl", subset)]:
        with (destination / idx).open("wb") as stream:
            pickle.dump(rows, stream, protocol=4)
    ds = HDF5Dataset(str(destination), n_frames=2, eval=True, leaderboard_version=1)
    assert len(ds) == len(subset)
    audit = []
    with h5py.File(h5_path, "r") as raw:
        assert set(str(t) for _, t in total) == set(raw.keys())
        for i, wanted in enumerate(manifest[:len(ds)]):
            a, b = wanted["timestamp0"], wanted["timestamp1"]
            _, j = ds.valid_index(i)
            item = ds[i]
            assert str(item["timestamp"]) == a and item["scene_id"] == scene
            assert str(ds.data_index[j + 1][1]) == b and ds.data_index[j + 1][0] == scene
            for name0, key, ts in (("pc0", "lidar", a), ("pc1", "lidar", b),
                                   ("gm0", "ground_mask", a), ("gm1", "ground_mask", b),
                                   ("pose0", "pose", a), ("pose1", "pose", b),
                                   ("flow", "flow", a), ("flow_is_valid", "flow_is_valid", a),
                                   ("flow_category_indices", "flow_category_indices", a)):
                expected = raw[ts][key][:]
                if key == "lidar":
                    expected = expected[:, :3]
                assert np.array_equal(item[name0], expected, equal_nan=True), (a, name0)
            n0, n1 = len(item["pc0"]), len(item["pc1"])
            assert item["pc0"].shape == item["flow"].shape == (n0, 3)
            assert item["pc1"].shape == (n1, 3)
            for key in ("gm0", "eval_mask", "flow_is_valid", "flow_category_indices"):
                assert item[key].shape == (n0,), (a, key, item[key].shape)
            assert item["gm1"].shape == (n1,)
            assert item["gm0"].dtype == item["gm1"].dtype == np.bool_
            expected_mask = ~item["gm0"]
            has_mask = "eval_mask" in raw[a]
            if has_mask:
                expected_mask = expected_mask & raw[a]["eval_mask"][:].reshape(-1).astype(bool)
            assert np.array_equal(item["eval_mask"], expected_mask)
            eligible = (expected_mask & item["flow_is_valid"].astype(bool)
                        & np.isfinite(item["pc0"]).all(axis=1)
                        & np.isfinite(item["flow"]).all(axis=1)
                        & (np.linalg.norm(item["pc0"][:, :2], axis=1) <= 35.0))
            assert eligible.any()
            audit.append(dict(wanted, source_points=n0, target_points=n1,
                              eval_mask_points=int(expected_mask.sum()),
                              eligible_points=int(eligible.sum()), original_mask=has_mask,
                              frame_gap_ns=int(b)-int(a), loader_index=j))
    with (root / f"data-validation-{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    print(f"{name}: loader validated {len(ds)} pairs; {len(total)} total frames")
source_settings = {
    "split": "AV2 Sensor demo val", "scene_id": scene, "num_frames": 2,
    "timestamp_encoding": "exact decimal nanoseconds", "measurements": "LiDAR XYZ in meters",
    "archive": json.loads((root / "data" / "archive-source.json").read_text()),
    "source_sha256": {p.name: digest(p) for p in source.iterdir() if p.is_file()},
    "all_scene_frames": len(total), "manifest_pairs": len(manifest),
    "original_val_source_count_for_scene": sum(s == scene for s, _ in official),
    "source_frame_gap_ns_min": min(r["frame_gap_ns"] for r in audit),
    "source_frame_gap_ns_max": max(r["frame_gap_ns"] for r in audit),
    "mask": "HDF5Dataset removes ground from the release mask. AV2 v1/v2 further retain valid, non-NaN points with XY radius <=35 m.",
}
(root / "data-settings.json").write_text(json.dumps(source_settings, indent=2) + "\n")
