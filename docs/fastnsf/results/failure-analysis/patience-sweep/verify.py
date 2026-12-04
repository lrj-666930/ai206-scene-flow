"""Cross-check downloaded result tables, early-stopping traces and saved prefixes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


run = Path(sys.argv[1])
rows = table(run / "per-frame.csv")
summaries = table(run / "summary.csv")
vehicles = table(run / "vehicles.csv")
assert len(rows) == 159 and len(vehicles) == 14 and len(summaries) == 5
states = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "states"
assert sorted(path.name for path in states.glob("*.pt.gz")) == [f"{index:02d}.pt.gz" for index in range(1, 32)]
traces, signatures = {}, {}
for row in rows:
    index, patience = int(row["index"]), int(row["patience"])
    folder = run / f"p{patience}" / "traces" / f"{index:02d}"
    meta = json.loads((folder/"optimization.json").read_text())
    loss = np.array([entry["loss"] for entry in table(folder/"loss.csv")], dtype=np.float32)
    assert len(loss) == int(row["forward_steps"]) and np.isfinite(loss).all()
    assert np.flatnonzero(loss == loss.min())[-1]+1 == int(row["export_step"])
    best, counter, stopped = loss[0], 0, False
    for step, current in enumerate(loss[1:], 2):
        if current < best-np.float32(meta["min_delta"]):
            best, counter = current, 0
        else:
            counter += 1
        if counter >= patience:
            assert step == len(loss)
            stopped = True
            break
    assert int(row["optimizer_steps"]) == len(loss)-int(stopped)
    assert row["stop_reason"] == ("early_stopping" if stopped else "max_iterations")
    assert stopped or len(loss)==5000
    signature = tuple(meta[key] for key in ("initial_weights_sha256","model_input_sha256","distance_map_sha256"))
    assert signatures.setdefault(index, signature) == signature
    traces[index,patience] = loss
for (index, patience), loss in traces.items():
    reference = traces[index,10]
    common = min(len(reference), len(loss))
    np.testing.assert_array_equal(reference[:common],loss[:common])
for summary in summaries:
    group = [row for row in rows if row["patience"]==summary["patience"]]
    assert len(group) == int(summary["success"]) == 31
    assert sum(int(row["fd_points"]) > 0 for row in group)==int(summary["fd_valid_frames"])
    for per_frame, aggregate in (("fd_m","fd_m"),("optimization_s","mean_optimization_s")):
        np.testing.assert_allclose(np.mean([float(row[per_frame]) for row in group]),float(summary[aggregate]),rtol=0,atol=1e-12)
    weights = [int(row["epe_points"]) for row in group]
    np.testing.assert_allclose(np.average([float(row["epe_m"]) for row in group],weights=weights),float(summary["epe_m"]),rtol=0,atol=1e-12)
assert {r["vehicle"] for r in vehicles}=={"81","52"}
assert all(int(row["vehicle_points"]) == (753 if row["vehicle"]=="81" else 630) for row in vehicles)
print("159 traces, 31 shared input/weight/DT signatures, all common loss prefixes, and five aggregates verified")
