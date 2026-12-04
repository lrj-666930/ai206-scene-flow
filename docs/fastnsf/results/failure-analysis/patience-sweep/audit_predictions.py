"""Re-score selected downloaded predictions against the pinned CPU evaluator."""
import csv
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from src.utils.eval_metric import evaluate_leaderboard


archive, run = (Path(arg) for arg in sys.argv[1:3])
with (run/"per-frame.csv").open(newline="") as stream:
    rows = [row for row in csv.DictReader(stream) if int(row["index"]) in (1, 7, 19, 31)]
with (run/"vehicles.csv").open(newline="") as stream:
    cases = {(row["index"],row["patience"]): row for row in csv.DictReader(stream)}
assert len(rows)==24
scene=rows[0]["scene_id"]
with h5py.File(archive/"data/full/val"/f"{scene}.h5", "r") as h5:
    for row in rows:
        assert row["scene_id"]==scene
        source=h5[row["timestamp0"]]
        with np.load(run/row["prediction"], allow_pickle=False) as pred:
            xyz, flow, ego, mask=(pred[key] for key in ("source_xyz","final_flow","pose_flow","official_point_mask"))
            assert pred["timestamp0"].item()==row["timestamp0"]
            assert pred["timestamp1"].item()==row["timestamp1"]
        np.testing.assert_array_equal(xyz,source["lidar"][:,:3])
        truth, valid, category = (source[k][:] for k in ("flow","flow_is_valid","flow_category_indices"))
        common=source["eval_mask"][:].reshape(-1).astype(bool)&~source["ground_mask"][:].reshape(-1).astype(bool)
        expected=common & valid.reshape(-1).astype(bool) & (np.linalg.norm(xyz[:,:2],axis=1)<=35)
        for values in (xyz,flow,ego,truth):
            expected &= np.isfinite(values).all(axis=1)
        np.testing.assert_array_equal(mask,expected)
        scores=evaluate_leaderboard(*(torch.from_numpy(a[common]) for a in (flow,ego,xyz,truth,valid,category)))
        error=np.linalg.norm(flow[mask].astype(np.float64)-truth[mask].astype(np.float64),axis=1)
        np.testing.assert_allclose([scores["EPE_FD"],error.mean()],[float(row["fd_m"]),float(row["epe_m"])],rtol=1e-5,atol=2e-6)
        case=cases.get((row["index"],row["patience"]))
        if case:
            instance=source["flow_instance_id"][:].reshape(-1)
            selected=mask & (instance==int(case["vehicle"])) & (np.linalg.norm(truth-ego,axis=1)>=.05)
            assert int(selected.sum())==int(case["vehicle_points"])
            residual, gt=flow[selected]-ego[selected], truth[selected]-ego[selected]
            actual=[np.linalg.norm(residual-gt,axis=1).mean(),np.linalg.norm(residual,axis=1).mean(),np.linalg.norm(gt,axis=1).mean()]
            expected=[float(case[key]) for key in ("vehicle_epe_m","mean_pred_motion_m","mean_true_motion_m")]
            np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=2e-6)
print("CPU verified FD/EPE for 24 predictions and vehicle metrics for each of the 14 case rows.")
