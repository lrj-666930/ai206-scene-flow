import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from src.utils.av2_eval import FOREGROUND_BACKGROUND_BREAKDOWN
from src.utils.eval_metric import evaluate_leaderboard


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def csv_write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


archive, run = (Path(arg) for arg in sys.argv[1:3])
count = int(sys.argv[3])
with (run / "manifest.csv").open(newline="") as stream:
    pairs = list(csv.DictReader(stream))
assert len(pairs) == 31
old = read_jsonl(archive / "full/pair-events.jsonl")
actual = read_jsonl(run / "pair-events.jsonl")
assert len(actual) == count
for pair, event, prior in zip(pairs, actual, old):
    assert event["status"] == prior["status"] == "ok"
    assert all(event[key] == prior[key] == value for key, value in pair.items())
prefix = {(row["index"], row["group"]): row for row in read_jsonl(run / "prefix.jsonl")}
assert len(prefix) == count*5 + 2*sum(index <= count for index in (7, 19))
assert all(row["max_abs_delta"] == 0 for row in prefix.values()), "Loss prefix diverged"
foreground = next(value for key, value in FOREGROUND_BACKGROUND_BREAKDOWN.items() if key.value == "Foreground")
table, cars, summary = [], [], []
for patience in (5, 10, 20, 30, 50, 60, 70):
    expected_indices = list(range(1, count+1)) if patience <= 50 else [i for i in (7, 19) if i <= count]
    if not expected_indices:
        continue
    label = f"p{patience}"
    group = run / label
    events = read_jsonl(group / "pair-events.jsonl")
    assert len(events) == len(expected_indices)
    rows = []
    for index, event in zip(expected_indices, events):
        pair = pairs[index-1]
        assert all(event[key] == value for key, value in pair.items())
        scene, first, second = (pair[k] for k in ("scene_id", "timestamp0", "timestamp1"))
        prediction = Path("predictions") / scene / f"{first}_{second}.npz"
        with np.load(group / prediction, allow_pickle=False) as f, np.load(archive / "full" / prediction, allow_pickle=False) as baseline:
            assert all(f[k].item()==v for k,v in pair.items())
            xyz, flow, ego, mask = (f[k] for k in ("source_xyz", "final_flow", "pose_flow", "official_point_mask"))
            np.testing.assert_array_equal(xyz, baseline["source_xyz"])
            np.testing.assert_array_equal(mask, baseline["official_point_mask"])
            np.testing.assert_allclose(ego, baseline["pose_flow"], atol=5e-5, rtol=0)
        with h5py.File(archive/"data/full/val"/f"{scene}.h5", "r") as f:
            frame = f[first]
            np.testing.assert_array_equal(xyz, frame["lidar"][:, :3])
            truth, category, instance, ground, valid, release = (frame[k][:] for k in ("flow","flow_category_indices","flow_instance_id","ground_mask","flow_is_valid","eval_mask"))
        common = release.reshape(-1).astype(bool) & ~ground.reshape(-1).astype(bool)
        metrics = evaluate_leaderboard(*(torch.from_numpy(a[common]) for a in (flow, ego, xyz, truth, valid, category)))
        for key in ("EPE_FD","EPE_BS","EPE_FS"):
            np.testing.assert_allclose(metrics[key], event[key], atol=2e-6, rtol=1e-5)
        error = np.linalg.norm(flow[mask].astype(np.float64)-truth[mask].astype(np.float64),axis=1)
        assert len(error)==event["points_eval"]>0
        np.testing.assert_allclose(error.mean(),event["epe_m"],atol=1e-7,rtol=1e-6)
        movement = np.linalg.norm(truth-ego,axis=1)
        fd_count=int((mask & (movement>=0.05) & np.isin(category,foreground)).sum())
        meta=json.loads((group/"traces"/f"{index:02d}"/"optimization.json").read_text())
        assert meta["early_patience"]==patience and meta["seed"]==42069 and meta["itr_num"]==5000
        path=group/"traces"/f"{index:02d}"/"loss.csv"
        with path.open(newline="") as stream:
            trace=list(csv.DictReader(stream))
        losses=np.array([r["loss"] for r in trace],dtype=np.float32)
        assert len(losses)==meta["forward_steps"] and np.isfinite(losses).all()
        assert np.flatnonzero(losses==losses.min())[-1]+1==meta["export_step"]
        row=dict(pair,index=index,patience=patience,forward_steps=meta["forward_steps"],optimizer_steps=meta["optimizer_steps"],
                 stop_reason=meta["stop_reason"],export_step=meta["export_step"],optimization_s=event["model_seconds"],
                 fd_points=fd_count,fd_m=event["EPE_FD"],epe_m=event["epe_m"],epe_points=len(error),
                 bs_m=event["EPE_BS"],fs_m=event["EPE_FS"],prediction=f"{label}/{prediction.as_posix()}")
        rows.append(row)
        if index in (7,19):
            vehicle=52 if index==7 else 81
            chosen=mask & (movement>=0.05) & (instance==vehicle)
            assert chosen.sum()==(630 if vehicle==52 else 753)
            gt,pred=truth[chosen]-ego[chosen],flow[chosen]-ego[chosen]
            cars.append({**row,"vehicle":vehicle,"vehicle_points":int(chosen.sum()),
                         "vehicle_epe_m":float(np.linalg.norm(pred-gt,axis=1).mean()),
                         "mean_true_motion_m":float(np.linalg.norm(gt,axis=1).mean()),
                         "mean_pred_motion_m":float(np.linalg.norm(pred,axis=1).mean())})
    table.extend(rows)
    if patience<=50:
        summary.append(dict(patience=patience,success=len(rows),fd_valid_frames=sum(r["fd_points"]>0 for r in rows),
                            mean_optimization_s=float(np.mean([r["optimization_s"] for r in rows])),
                            fd_m=float(np.mean([r["fd_m"] for r in rows])),
                            epe_m=sum(r["epe_m"]*r["epe_points"] for r in rows)/sum(r["epe_points"] for r in rows),
                            three_way_epe_m=float(np.mean([r[key] for r in rows for key in ("fd_m","bs_m","fs_m")]))))
csv_write(run/"per-frame.csv",table)
csv_write(run/"summary.csv",summary)
if cars:
    csv_write(run/"vehicles.csv",cars)
limit=min(r["fd_m"] for r in summary)*1.05
candidate=min((r for r in summary if r["fd_m"]<=limit),key=lambda r:r["mean_optimization_s"])
(run/"choice.json").write_text(json.dumps(dict(fd_limit_m=limit,choice=candidate),indent=2)+"\n")
print(f"Verified {len(table)} predictions, {len(cars)} case rows; candidate patience {candidate['patience']}")
