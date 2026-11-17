"""Prediction export and measurements for the unmodified OpenSceneFlow evaluator."""
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch


def begin_step(device):
    torch.cuda.reset_peak_memory_stats(device)


def begin_model(device):
    torch.cuda.synchronize(device)
    return time.perf_counter()


def end_model(device, start):
    torch.cuda.synchronize(device)
    return time.perf_counter() - start


def append_row(directory, row):
    with (directory / "pair-events.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def timestamp(batch):
    value = batch["timestamp"]
    if isinstance(value, (list, tuple, torch.Tensor)):
        value = value[0] if not getattr(value, "ndim", 1) == 0 else value
    return str(int(value)) if isinstance(value, (int, torch.Tensor)) else str(value)


def save_pair(directory, batch, xyz, final_flow, pose_flow, v1, model_seconds, device):
    scene = batch["scene_id"]
    t0 = timestamp(batch)
    with (directory / "manifest.csv").open(newline="") as stream:
        pairs = {(row["scene_id"], row["timestamp0"]): row["timestamp1"]
                 for row in csv.DictReader(stream)}
    t1 = pairs[(scene, t0)]
    selected = (batch["eval_mask"].reshape(-1).bool()
                & batch["flow_is_valid"].reshape(-1).bool()
                & ~xyz.isnan().any(dim=1)
                & ~batch["flow"].isnan().any(dim=1)
                & ~final_flow.isnan().any(dim=1)
                & ~pose_flow.isnan().any(dim=1)
                & (torch.linalg.vector_norm(xyz[:, :2], dim=-1) <= 35.0))
    delta = torch.linalg.vector_norm(final_flow[selected] - batch["flow"][selected], dim=-1)
    def array(tensor):
        return tensor.detach().cpu().numpy()
    flow = array(final_flow)
    if not np.isfinite(flow).all() or not delta.numel() or not torch.isfinite(delta).all().item():
        raise ValueError("Prediction contains a nonfinite vector or has no finite evaluated points")
    output_dir = directory / "predictions" / scene
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{t0}_{t1}.npz"
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, scene_id=scene, timestamp0=t0, timestamp1=t1,
                            source_xyz=array(xyz), final_flow=flow, pose_flow=array(pose_flow),
                            official_point_mask=array(selected))
    os.replace(tmp, path)
    append_row(directory, {
        "scene_id": scene, "timestamp0": t0, "timestamp1": t1, "status": "ok",
        "points_total": len(xyz), "points_eval": int(delta.numel()), "epe_m": delta.double().mean().item(),
        "model_seconds": model_seconds, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        **{key: float(value) for key, value in v1.items()},
    })


def save_failure(directory, batch, err):
    append_row(directory, {"scene_id": batch["scene_id"][0], "timestamp0": timestamp(batch),
                           "status": "failed", "error": type(err).__name__ + ": " + str(err)})
