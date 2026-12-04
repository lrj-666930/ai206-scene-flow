"""Replay each patience setting from the reference frame's pre-update state."""
import copy
import csv
import gzip
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from trace_vehicle81 import tensor_digest, write_trace


def select_pair(model, index, scene, stamp):
    root = Path(os.environ["AI206_SEQUENCE_DIR"])
    with (root / "manifest.csv").open(newline="") as stream:
        pair = list(csv.DictReader(stream))[index - 1]
    assert (scene, stamp) == (pair["scene_id"], pair["timestamp0"])
    model.sweep_index = index


def fork(model, net, dt, pc0, pc1, optimizer):
    root = Path(os.environ["AI206_SEQUENCE_DIR"])
    index = model.sweep_index
    weights = copy.deepcopy(net.state_dict())
    adam = copy.deepcopy(optimizer.state_dict())
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    assert model.early_patience == 10 and not adam["state"]
    with gzip.open(root / "states" / f"{index:02d}.pt.gz", "xb", compresslevel=1) as stream:
        torch.save(dict(inputs=(pc0.cpu(), pc1.cpu()), distance_map=dt.D.cpu(),
                        grid_axes=tuple(x.cpu() for x in (dt.Vx, dt.Vy, dt.Vz)),
                        model={key: value.cpu() for key, value in weights.items()}, optimizer=adam,
                        rng=(python_rng, numpy_rng, cpu_rng, cuda_rng)), stream)
    input_hash = tensor_digest([pc0, pc1])
    dt_hash = tensor_digest([dt.D])
    weight_hash = tensor_digest(list(net.parameters()))
    records, histories = {}, {}
    extra = (60, 70) if index in (7, 19) else ()
    for patience in (10, 5, 20, 30, 50) + extra:
        net.load_state_dict(weights)
        optimizer.load_state_dict(copy.deepcopy(adam))
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        assert tensor_digest(list(net.parameters())) == weight_hash and not optimizer.state
        torch.cuda.synchronize()
        start = time.perf_counter()
        best, losses, exported, stopped = model.vehicle81_iterate(net, dt, pc0, optimizer, patience)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        label = f"p{patience}"
        trace = root / label / "traces" / f"{index:02d}"
        trace.mkdir()
        write_trace(trace, dict(losses=losses, export_step=exported, stopped=stopped,
                               initial_weights=list(weights.values()), distance_map=dt.D, inputs=(pc0, pc1),
                               seed=torch.initial_seed(), patience=patience, min_delta=model.min_delta,
                               itr_num=model.iteration_num))
        meta = json.loads((trace / "optimization.json").read_text())
        assert meta["model_input_sha256"] == input_hash and meta["distance_map_sha256"] == dt_hash
        assert meta["initial_weights_sha256"] == weight_hash
        histories[label] = torch.stack(losses).cpu().numpy()
        records[label] = (best["flow"], elapsed)
    reference = histories["p10"]
    with (root / "prefix.jsonl").open("a") as stream:
        for label, losses in histories.items():
            common = min(len(reference), len(losses))
            json.dump(dict(index=index, group=label, common_steps=common,
                           max_abs_delta=float(np.max(np.abs(reference[:common]-losses[:common])))), stream)
            stream.write("\n")
    model.vehicle81_records = records
    return {"flow": records["p10"][0]}
