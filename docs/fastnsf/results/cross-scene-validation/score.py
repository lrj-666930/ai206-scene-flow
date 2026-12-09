"""Audit and aggregate new-scene predictions using the fixed AV2 evaluator."""
import csv
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from src.models.basic import cal_pose0to1
from src.utils.av2_eval import FOREGROUND_BACKGROUND_BREAKDOWN
from src.utils.eval_metric import evaluate_leaderboard


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


root,run=(Path(arg) for arg in sys.argv[1:3])
count=int(sys.argv[3])
with (root/"selection-audit.csv").open(newline="") as stream:
    selected=list(csv.DictReader(stream))[:count]
prefix=[json.loads(line) for line in (run/"prefix.jsonl").read_text().splitlines()]
assert len(prefix)==2*count and all(row["max_abs_delta"]==0 for row in prefix)
rows=[]
foreground=next(ids for key,ids in FOREGROUND_BACKGROUND_BREAKDOWN.items() if key.value=="Foreground")
for patience in (10,50):
    group=run/f"p{patience}"
    events=[json.loads(line) for line in (group/"pair-events.jsonl").read_text().splitlines()]
    assert len(events)==count
    for i,(row,event) in enumerate(zip(selected,events),1):
        pair={key:row[key] for key in ("scene_id","timestamp0","timestamp1")}
        scene,first,second=pair.values()
        assert event["status"]=="ok" and all(event[key]==value for key,value in pair.items())
        path=group/"predictions"/scene/f"{first}_{second}.npz"
        with np.load(path,allow_pickle=False) as saved:
            assert all(saved[key].item()==value for key,value in pair.items())
            xyz,flow,ego,mask=(saved[k] for k in ("source_xyz","final_flow","pose_flow","official_point_mask"))
        with h5py.File(root/"data/val"/f"{scene}.h5","r") as h5:
            source=h5[first]
            assert second in h5
            np.testing.assert_array_equal(xyz,source["lidar"][:,:3])
            truth,valid,category=(source[k][:] for k in ("flow","flow_is_valid","flow_category_indices"))
            common=source["eval_mask"][:].reshape(-1).astype(bool)&~source["ground_mask"][:].reshape(-1).astype(bool)
        expected=common & valid.reshape(-1).astype(bool) & (np.linalg.norm(xyz[:,:2],axis=1)<=35)
        for tensor in (xyz,flow,ego,truth):
            expected &= ~np.isnan(tensor).any(axis=1)
        np.testing.assert_array_equal(mask,expected)
        assert np.isfinite(flow).all() and mask.sum()==event["points_eval"]>0
        assert np.isfinite(flow).all() and np.isfinite(truth[mask]).all()
        fd_eligible=mask & np.isin(category,foreground)
        fd=int((fd_eligible & (np.linalg.norm(truth-ego,axis=1)>=.05)).sum())
        assert fd>0, (pair,fd)
        if fd!=int(row["fd_points"]):
            with h5py.File(root/"data/val"/f"{scene}.h5","r") as h5:
                pose0,pose1=(h5[stamp]["pose"][:] for stamp in (first,second))
            upstream=cal_pose0to1(torch.from_numpy(pose0),torch.from_numpy(pose1)).numpy()
            upstream_ego=(xyz @ upstream[:3,:3].T + upstream[:3,3])-xyz
            np.testing.assert_allclose(ego,upstream_ego,rtol=0,atol=5e-5)
            transform=np.linalg.solve(pose1.astype(np.float64),pose0.astype(np.float64)).astype(np.float32)
            prescreen_ego=(xyz @ transform[:3,:3].T + transform[:3,3])-xyz
            before=np.linalg.norm(truth-prescreen_ego,axis=1)
            after=np.linalg.norm(truth-ego,axis=1)
            changed=fd_eligible & ((before>=.05)!=(after>=.05))
            recounted=int((fd_eligible & (before>=.05)).sum())
            assert recounted==int(row["fd_points"]) and changed.any(), (pair,recounted,fd)
            crossing=list(zip(before[changed].tolist(),after[changed].tolist()))
            print(f"FD audit {scene} {first} {second} patience={patience} frozen={row['fd_points']} "
                  f"actual={fd} rescored_prescreen={recounted} "
                  f"changed={int(changed.sum())} distances={crossing[:10]}",flush=True)
        metrics=evaluate_leaderboard(*(torch.from_numpy(value[common]) for value in (flow,ego,xyz,truth,valid,category)))
        for key in ("EPE_FD","EPE_BS","EPE_FS"):
            assert math.isclose(metrics[key],event[key],abs_tol=2e-6,rel_tol=1e-5)
        error=np.linalg.norm(flow[mask].astype(np.float64)-truth[mask].astype(np.float64),axis=1)
        assert math.isclose(error.mean(),event["epe_m"],abs_tol=2e-7,rel_tol=1e-6)
        trace_dir=group/"traces"/f"{i:02d}"
        trace=json.loads((trace_dir/"optimization.json").read_text())
        assert trace["early_patience"]==patience and trace["min_delta"]==5e-5 and trace["itr_num"]==5000
        with (trace_dir/"loss.csv").open(newline="") as stream:
            loss=np.array([entry["loss"] for entry in csv.DictReader(stream)],dtype=float)
        assert len(loss)==trace["forward_steps"] and np.isfinite(loss).all()
        assert int(np.flatnonzero(loss==loss.min())[-1]+1)==trace["export_step"]
        if patience==50:
            reference=json.loads((run/"p10/traces"/f"{i:02d}"/"optimization.json").read_text())
            for key in ("initial_weights_sha256","model_input_sha256","distance_map_sha256","seed"):
                assert trace[key]==reference[key]
            with np.load(run/"p10"/path.relative_to(group),allow_pickle=False) as a:
                np.testing.assert_array_equal(mask,a["official_point_mask"])
                np.testing.assert_array_equal(ego,a["pose_flow"])
        rows.append(dict(**pair,patience=patience,fd_points=fd,fd_m=metrics["EPE_FD"],eval_points=len(error),
                         epe_m=float(error.mean()),optimization_s=event["model_seconds"],forward_steps=trace["forward_steps"],
                         export_step=trace["export_step"],stop_reason=trace["stop_reason"],prediction=str(path.relative_to(run))))
write(run/"per-pair.csv",rows)


def aggregate(subset):
    assert subset
    return dict(fd_m=float(np.mean([row["fd_m"] for row in subset])),
                epe_m=float(np.average([row["epe_m"] for row in subset],weights=[row["eval_points"] for row in subset])),
                optimization_s=float(np.mean([row["optimization_s"] for row in subset])))


summary=[]
for scene in sorted({row["scene_id"] for row in rows})+["ALL"]:
    results=[]
    for patience in (10,50):
        subset=[r for r in rows if r["patience"]==patience and (scene=="ALL" or r["scene_id"]==scene)]
        result=aggregate(subset)
        results.append(result)
        summary.append(dict(scope=scene,patience=str(patience),scored_pairs=len(subset),**result))
    summary.append(dict(scope=scene,patience="50-10",scored_pairs="",**{k:results[1][k]-results[0][k] for k in results[0]}))
write(run/"summary.csv",summary)
print(f"Validated {count} pairs × 2 settings, including official FD CPU recomputation and shared-prefix check.")
