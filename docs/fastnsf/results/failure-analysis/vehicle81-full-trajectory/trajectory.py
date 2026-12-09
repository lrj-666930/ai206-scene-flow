import csv
import json
from pathlib import Path

import numpy as np
import torch


def measure(model, net, dt, points, optimizer, inside, chosen, ego, truth, out):
    assert int(chosen.sum()) == 753
    gpu_indices = np.flatnonzero(chosen[inside])
    model.trajectory_indices = torch.as_tensor(gpu_indices, device=points.device)
    model.trajectory_flows = points.new_empty((1000, len(gpu_indices), 3))
    best, losses, export, stopped = model.vehicle81_iterate(net, dt, points, optimizer, 10)
    loss = torch.stack(losses).cpu().numpy()
    assert not stopped and len(loss) == 1000 and np.isfinite(loss).all()
    assert export == np.flatnonzero(loss == loss.min())[-1] + 1
    flows = np.broadcast_to(ego[chosen], (1000, 753, 3)).copy()
    flows[:, inside[chosen]] += model.trajectory_flows.cpu().numpy()
    scores = np.linalg.norm((flows - ego[chosen]) - (truth[chosen] - ego[chosen]), axis=2).mean(axis=1)
    assert np.isfinite(scores).all()
    with (out / "p70-loss.csv").open() as stream:
        old = list(csv.DictReader(stream))
    assert len(old) == 200
    expected = np.array([row["loss"] for row in old], dtype=loss.dtype)
    differences = np.flatnonzero(expected != loss[:200])
    with (out / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step_1_based", "scene_loss", "vehicle_epe_m"])
        writer.writerows((i, float(l), float(e)) for i,(l,e) in enumerate(zip(loss,scores),1))
    np.savez_compressed(out / "vehicle-predictions.npz", final_flow=flows,
                        vehicle_indices=np.flatnonzero(chosen))
    better = np.flatnonzero(scores < scores[129])
    summary = dict(old_stop=200, first_loss_mismatch=int(differences[0])+1 if differences.size else None,
                   max_prefix_delta=float(np.max(np.abs(loss[:200]-expected))),
                   step130_epe_delta=float(scores[129])-0.6631649136543274,
                   first_better_step=int(better[0])+1 if better.size else None,
                   comparison=[dict(step=i, loss=float(loss[i-1]), vehicle_epe_m=float(scores[i-1]))
                               for i in (130,int(scores.argmin())+1,int(export))])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
