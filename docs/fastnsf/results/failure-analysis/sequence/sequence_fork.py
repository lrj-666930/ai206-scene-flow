import copy
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from trace_vehicle81 import write_trace


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())


def fork(model, net, dt, pc0, pc1, optimizer):
    root = Path(os.environ["AI206_SEQUENCE_DIR"])
    initial_weights = copy.deepcopy(net.state_dict())
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    states = rng_state()
    torch.save(dict(inputs=(pc0.detach().cpu(), pc1.detach().cpu()), distance_map=dt.D.detach().cpu(),
                    grid_axes=tuple(axis.detach().cpu() for axis in (dt.Vx, dt.Vy, dt.Vz)),
                    model=initial_weights, optimizer=initial_optimizer, rng=states), root / "fork-state.pt")
    assert not initial_optimizer["state"]
    records = {}
    for label, patience in (("A", model.early_patience), ("B", 50)):
        net.load_state_dict(initial_weights)
        optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        torch.cuda.set_rng_state_all(states[3])
        actual_rng = rng_state()
        assert actual_rng[0] == states[0]
        assert actual_rng[1][0] == states[1][0] and np.array_equal(actual_rng[1][1], states[1][1])
        assert actual_rng[1][2:] == states[1][2:]
        assert torch.equal(actual_rng[2], states[2])
        assert all(torch.equal(a, b) for a, b in zip(actual_rng[3], states[3]))
        assert not optimizer.state
        weights = [p.detach().clone() for p in net.parameters()]
        torch.cuda.synchronize()
        start = time.perf_counter()
        best, losses, export_step, stopped = model.vehicle81_iterate(net, dt, pc0, optimizer, patience)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        branch = root / label
        write_trace(branch, dict(losses=losses, export_step=export_step, stopped=stopped, initial_weights=weights,
                                 distance_map=dt.D, inputs=(pc0, pc1), seed=torch.initial_seed(),
                                 patience=patience, min_delta=model.min_delta, itr_num=model.iteration_num))
        (branch / "wall-seconds.txt").write_text(f"{elapsed:.9f}\n")
        records[label] = (best["flow"], elapsed)
    model.vehicle81_records = records
    return {"flow": records["A"][0]}
