"""Run with Python 3.12, without -O. See README for inputs."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

if not __debug__:
    raise RuntimeError("Assertions are required")
root, src = map(Path, sys.argv[1:])
out=root/'results'
import hashlib,json
sys.path[:0] = [str(src.resolve()), str(root.resolve())]
from check_cpu import read, table, truth, sha
from src.utils.eval_metric import OfficialMetrics, evaluate_leaderboard, evaluate_leaderboard_v2

torch.set_num_threads(1)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for name, digest in [
    ("eval_metric", "24bf13dbf406695b700956f4df0b875c151e0c8c2fb385026c82a84f38395c0e"),
    ("av2_eval", "070e7ac15d67ebeb6f34453dd8e5705ba0d41b221b41b26839ed2032a47b6685"),
]:
    assert sha(src / "src/utils" / (name + ".py")) == digest
models = ("A_CG", "B500_CG", "G3")
split=read(root/'pairs.json')
runs=defaultdict(list)
index={}
for r in table(out/'per_run.csv'):
    runs[r['model'],r['seed'],r['key']].append(r)
    index[r['run_id']]=r['prediction_sha256']
assert len(runs)==90 and len(index)==180
seeds=['42069','42070']
for pair in runs.values():
    assert sorted(r["repeat"] for r in pair)==["0","1"]
    assert len({index[r["run_id"]] for r in pair})==1
    for r in pair:
        assert sha(out/'runs'/r['run_id']/'prediction.npz')==index[r['run_id']]
def timing(items):
    t=[float(r['total_seconds']) for r in items]
    return dict(timed=len(t),mean_s=np.mean(t),p95_s=np.percentile(t,95),
                capture_ms=np.mean([float(r['capture_seconds'])*1000 for r in items]),
                steps=np.mean([int(r['steps']) for r in items]))
def summarize(model, seed, batches):
    metric = OfficialMetrics()
    for epe, buckets, *_ in batches:
        metric.step(epe, buckets)
    metric.normalize()
    matrix = metric.bucketedMatrix.get_normalized_error_matrix()[:, 1:]
    counts = np.isfinite(matrix).sum(axis=1)
    m = metric.epe_3way
    return dict(EPE_m=np.mean([x[5] for x in batches]),**timing([r for x in batches for r in x[6]]),model=model, seed=seed, pairs=len(batches),
                FD_m=m["EPE_FD"], FS_m=m["EPE_FS"], BS_m=m["EPE_BS"],
                three_way_m=m["Three-way"], dynamic_BNEPE=metric.bucketed["Mean"]["Dynamic"],
                original_dynamic_m=np.nanmean([x[2] for x in batches]),
                scored=sum(x[3] for x in batches), eligible=sum(x[4] for x in batches),
                dynamic_bins="/".join(map(str, counts)))


details = []
groups = defaultdict(list)
scenes=sorted({x['scene'] for x in split})
for sid in scenes:
  scene=root/'data'/(sid+'.h5')
  with h5py.File(scene) as h:
    times = sorted(h)
    for row in sorted([r for r in split if r["scene"]==sid], key=lambda x: x["a"]):
        a, b = row["a"], row["b"]
        assert row["scene"] == scene.stem and times[times.index(a)+1] == b
        raw = h[a]
        idx, residual, masks = truth(root/"data", row)
        pc = raw["lidar"][:, :3].astype("float32")
        gt = raw["flow"][:]
        ego = raw["ego_motion"][:]
        relative = np.linalg.solve(h[b]["pose"][:].astype(float), raw["pose"][:])
        np.testing.assert_allclose(ego, relative, atol=0.001)
        rigid = pc[idx] @ ego[:3,:3].T + ego[:3,3] - pc[idx]
        valid = raw["flow_is_valid"][:].ravel().astype(bool)
        eligible = (raw["eval_mask"][:].ravel().astype(bool) & ~raw["ground_mask"][:].ravel().astype(bool)
                    & valid & np.isfinite(gt).all(1) & (np.linalg.norm(pc[:,:2], axis=1) <= 35))
        mask = masks[0]
        np.testing.assert_array_equal(mask, eligible[idx])
        ids = idx[mask]
        for model in models:
            for seed in seeds:
                pair = runs[model, seed, row["key"]]
                run = pair[0]["run_id"]
                with np.load(out/"runs"/run/"prediction.npz") as z:
                    np.testing.assert_array_equal(idx, z["source_indices"])
                    flow = z["residual_flow"]
                assert flow.shape == residual.shape and np.isfinite(flow).all()
                err = np.linalg.norm(flow-residual, axis=1)
                dyn = float(err[masks[1]].mean())
                for r in pair:
                    assert (abs(dyn-float(r["epe_dynamic"])) < 1e-5 if r["epe_dynamic"] else np.isnan(dyn)) and abs(err[mask].mean()-float(r["epe_all"]))<1e-5 and int(r["points"]) == len(ids)
                pred = flow[mask] + rigid[mask]
                args = tuple(map(torch.from_numpy, (pred, rigid[mask], pc[ids], gt[ids],
                                                    valid[ids], raw["flow_category_indices"][:][ids])))
                assert (torch.linalg.vector_norm(args[2][:,:2], dim=1) <= 35).all()
                batch = (evaluate_leaderboard(*args), evaluate_leaderboard_v2(*args),
                         dyn, len(ids), int(eligible.sum()),float(err[mask].mean()),pair)
                groups[model, seed].append(batch)
                groups[model,sid].append(batch)
                details.append(dict(scene=scene.stem, t0=a, t1=b, sha256=index[run],
                                    **summarize(model, seed, [batch])))


def save(name, rows):
    with (out/name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


save("frames.csv", details)
save("seeds.csv", [summarize(m, s, groups[m,s]) for m in models for s in seeds])
save("summary.csv", [summarize(m, "both", sum((groups[m,s] for s in seeds), [])) for m in models])
save("scenes.csv",[dict(scene=sid,**summarize(m,"both",groups[m,sid])) for m in models for sid in scenes])
print((out/'summary.csv').read_text())
