"""Measure the pinned FastNSF distance-transform term on the two observed failures."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from src.models.basic import cal_pose0to1
from src.models.fastnsf import DT

root, run = (Path(v) for v in sys.argv[1:3])
figures = run / "figures"
cases = json.loads((figures / "figure-evidence.json").read_text())["failures"]
device = torch.device("cuda:0")
lower = torch.tensor([-51.2, -51.2, -3], device=device)
upper = torch.tensor([51.2, 51.2, 3], device=device)
grid_factor = 10.0


def tensor(array):
    return torch.as_tensor(array, device=device)


result = []
with torch.no_grad():
    for case in cases:
        scene, a, b = (case[key] for key in ("scene_id", "timestamp0", "timestamp1"))
        with h5py.File(root / "data" / "source" / f"{scene}.h5", "r") as f:
            frame0, frame1 = f[a], f[b]
            x0, x1 = tensor(frame0["lidar"][:]), tensor(frame1["lidar"][:])
            gm0, gm1 = tensor(frame0["ground_mask"][:]), tensor(frame1["ground_mask"][:])
            gt = tensor(frame0["flow"][:])
            instance_id = tensor(frame0["flow_instance_id"][:])
            pose = (tensor(frame0["ego_motion"][:]) if "ego_motion" in frame0 else
                    cal_pose0to1(tensor(frame0["pose"][:]), tensor(frame1["pose"][:])))
        with np.load(run / "predictions" / scene / f"{a}_{b}.npz", allow_pickle=False) as f:
            est, rigid, evaluated = (tensor(f[key]) for key in ("final_flow", "pose_flow", "official_point_mask"))
        selected0 = (~gm0 & ((x0 >= lower) & (x0 <= upper)).all(dim=1))
        selected1 = (~gm1 & ((x1 >= lower) & (x1 <= upper)).all(dim=1))
        warped0 = x0[selected0] @ pose[:3, :3].T + pose[:3, 3]
        target = x1[selected1]
        grid_min = torch.floor(torch.minimum(warped0.min(0).values, target.min(0).values) * grid_factor - 1) / grid_factor
        grid_max = torch.ceil(torch.maximum(warped0.max(0).values, target.max(0).values) * grid_factor + 1) / grid_factor
        dt = DT(target, grid_min, grid_max, grid_factor, device)
        obj = (evaluated & (instance_id == case["instance_id"])
               & (torch.linalg.vector_norm(gt - rigid, dim=-1) >= 0.05))
        assert (obj & ~selected0).sum().item() == 0
        assert obj.sum().item() == case["dynamic_points"]
        anchor = x0[obj] @ pose[:3, :3].T + pose[:3, 3]
        d_pred = dt.torch_bilinear_distance(anchor + est[obj] - rigid[obj])
        d_truth = dt.torch_bilinear_distance(anchor + gt[obj] - rigid[obj])
        result.append({
            "timestamp0": a, "instance_id": case["instance_id"], "points": int(obj.sum().item()),
            "mean_dt_pred": d_pred.mean().item(), "mean_dt_gt": d_truth.mean().item(),
            "model_input_points": len(warped0),
            "mean_loss_reduction_if_only_object_used_gt": (d_pred-d_truth).sum().item()/len(warped0),
        })
(figures / "distance-transform-evidence.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
