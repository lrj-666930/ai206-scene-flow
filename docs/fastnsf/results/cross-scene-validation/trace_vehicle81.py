"""Write GPU diagnostics after the original synchronized model timer stops."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        digest.update(f"{array.dtype}:{array.shape}\n".encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def use_locked_distance_map(distance_map):
    cache = os.environ.get("AI206_V81_LOCK_DT")
    if cache and Path(cache).is_file():
        array = np.load(cache, allow_pickle=False)
        if tuple(array.shape) != tuple(distance_map.shape):
            raise ValueError("Locked distance map shape differs from the current grid")
        return torch.from_numpy(array).to(device=distance_map.device, dtype=distance_map.dtype)
    return distance_map


def write_trace(directory, trace):
    directory = Path(directory)
    losses = torch.stack(trace["losses"]).cpu().tolist()
    metadata = {
        "forward_steps": len(losses),
        "optimizer_steps": len(losses) - int(trace["stopped"]),
        "export_step": trace["export_step"],
        "stop_reason": ("nonfinite_loss" if not np.isfinite(losses[-1]) else "early_stopping")
        if trace["stopped"] else "max_iterations",
        "initial_loss": losses[0],
        "export_loss": losses[trace["export_step"] - 1],
        "last_loss": losses[-1] if np.isfinite(losses[-1]) else None,
        "initial_weights_sha256": tensor_digest(trace["initial_weights"]),
        "distance_map_sha256": tensor_digest([trace["distance_map"]]),
        "model_input_sha256": tensor_digest(trace["inputs"]),
        "seed": trace["seed"],
        "early_patience": trace["patience"],
        "min_delta": trace["min_delta"],
        "itr_num": trace["itr_num"],
    }
    with (directory / "loss.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step_1_based", "loss", "exported"])
        writer.writerows((step, value, int(step == metadata["export_step"])) for step, value in enumerate(losses, 1))
    with (directory / "optimization.json").open("x") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")
    cache = os.environ.get("AI206_V81_LOCK_DT")
    if cache and not Path(cache).exists():
        with Path(cache).open("xb") as stream:
            np.save(stream, trace["distance_map"].detach().cpu().numpy(), allow_pickle=False)
