"""Replay the original FastNSF optimization loop with a saved pre-update state."""
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import h5py
import numpy as np
import torch
from src.models.fastnsf import DT, FastNSF, Neural_Prior
from trace_vehicle81 import tensor_digest

BASE = Path("/root/autodl-tmp/ai206-scene-flow/runs")
SCENE = "25e5c600-36fe-3245-9cc0-40ef91620c22"
CASES = {
    81: ("315966113460081000", "315966113560278000", 753, 19, (10, 50),
         BASE/"vehicle81-diagnostics/sequence.KpYNxP/fork-state.pt",
         "cb213cff169953c88bf55f62057fb9669fad90de41512eee56faa0e2cf5faf3d"),
    52: ("315966107460266000", "315966107559799000", 630, 7, (10, 20),
         BASE/"patience-sweep.zrwjzg/full/states/07.pt.gz",
         "938d8afabf1bddee396c298735d012f884bfb768576e2bc16490ce790513e180"),
}


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
        return digest.hexdigest()


def reference(root, vehicle, patience, index):
    if vehicle == 81:
        label = {10: "A", 50: "B"}[patience]
        return root/label/"loss.csv", json.loads((root/"metrics.json").read_text())[label]["vehicle_epe_m"]
    with (root/"vehicles.csv").open(newline="") as stream:
        row, = (row for row in csv.DictReader(stream) if int(row["vehicle"])==vehicle and int(row["patience"])==patience)
    return root/f"p{patience}"/"traces"/f"{index:02d}"/"loss.csv", float(row["vehicle_epe_m"])


def replay(out, vehicle, case):
    first, second, count, index, checks, path, digest = case
    assert sha256(path) == digest
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        state = torch.load(stream, map_location="cpu")
    pair = f"{first}_{second}.npz"
    archive = BASE/"fastnsf"
    with (archive/"full/manifest.csv").open(newline="") as stream:
        ordered = list(csv.DictReader(stream))
    assert ordered[index-1] == dict(scene_id=SCENE, timestamp0=first, timestamp1=second)
    with h5py.File(archive/"data/full/val"/f"{SCENE}.h5", "r") as h5:
        a, b = h5[first], h5[second]
        xyz, target = a["lidar"][:,:3], b["lidar"][:,:3]
        ego_matrix = a["ego_motion"][:]
        truth = a["flow"][:]
        ground, target_ground = a["ground_mask"][:].ravel(), b["ground_mask"][:].ravel()
        ids = a["flow_instance_id"][:].ravel()
        release, valid = a["eval_mask"][:].ravel(), a["flow_is_valid"][:].ravel()
    with np.load(archive/"full/predictions"/SCENE/pair, allow_pickle=False) as old:
        np.testing.assert_array_equal(old["source_xyz"],xyz)
        ego, mask = old["pose_flow"],old["official_point_mask"]
    np.testing.assert_array_equal(mask, release & ~ground & valid & np.isfinite(truth).all(axis=1)
                                  & np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz[:,:2],axis=1)<=35))
    chosen = mask & (ids==vehicle) & (np.linalg.norm(truth-ego,axis=1)>=.05)
    assert chosen.sum() == count
    if vehicle == 81:
        assert hashlib.sha256(np.flatnonzero(chosen).astype("<i8").tobytes()).hexdigest()=="3bd04bf4df35f2b36ccc9f9fed064fd6c34a5bb672eb6b5d7c38e926e9b5b371"
    lower,upper=np.array([-51.2,-51.2,-3],dtype=np.float32),np.array([51.2,51.2,3],dtype=np.float32)
    inside=~ground & ((xyz>=lower)&(xyz<=upper)).all(axis=1)
    target_inside=~target_ground & ((target>=lower)&(target<=upper)).all(axis=1)
    source_input,target_input=(array.cuda() for array in state["inputs"])
    tx, tg=(torch.from_numpy(value).cuda() for value in (xyz[inside],ego_matrix))
    torch.testing.assert_close(source_input, tx @ tg[:3,:3].T + tg[:3,3], rtol=0, atol=5e-5)
    np.testing.assert_array_equal(target_input.cpu().numpy(), target[target_inside])
    model = FastNSF(filter_size=128, layer_size=8, act_fn="relu", lr=.008, itr_num=5000,
                    min_delta=5e-5,grid_factor=10,early_patience=10,init_weight=True)
    dt=DT.__new__(DT)
    dt.device,dt.grid_factor="cuda:0",10
    dt.Vx,dt.Vy,dt.Vz=(axis.cuda() for axis in state["grid_axes"])
    dt.D=state["distance_map"].cuda()
    directory=out/str(vehicle)
    directory.mkdir()
    np.save(directory/"scored-source-indices.npy",np.flatnonzero(chosen))
    provenance=dict(snapshot=str(path),sha256=digest,weights=tensor_digest(list(state["model"].values())),
                    distance_map=tensor_digest([dt.D]),inputs=tensor_digest([source_input,target_input]))
    (directory/"snapshot.json").write_text(json.dumps(provenance,indent=2)+"\n")
    rows,histories=[],{}
    for patience in checks+tuple(p for p in (5,10,20,30,50,60,70) if p not in checks):
        net=Neural_Prior(filter_size=128,act_fn="relu",layer_size=8).cuda().train()
        net.load_state_dict(state["model"])
        optimizer=torch.optim.Adam(net.parameters(),lr=.008,weight_decay=0)
        optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        assert not optimizer.state
        python_rng,numpy_rng,cpu_rng,cuda_rng=state["rng"]
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        torch.cuda.synchronize()
        begin=time.perf_counter()
        best,losses,exported,stopped=model.vehicle81_iterate(net,dt,source_input,optimizer,patience)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-begin
        losses=torch.stack(losses).cpu().numpy()
        histories[patience]=losses
        assert np.isfinite(losses).all() and np.flatnonzero(losses==losses.min())[-1]+1==exported
        case_dir=directory/f"p{patience}"
        case_dir.mkdir()
        with (case_dir/"loss.csv").open("w",newline="") as f:
            write=csv.writer(f,lineterminator="\n")
            write.writerow(["step_1_based","loss","exported"])
            write.writerows((i,float(loss),int(i==exported)) for i,loss in enumerate(losses,1))
        flow=ego.copy()
        flow[inside]+=best["flow"].detach().cpu().numpy().reshape(-1,3)
        np.savez_compressed(case_dir/pair,scene_id=SCENE,timestamp0=first,timestamp1=second,
                            source_xyz=xyz,final_flow=flow,pose_flow=ego,official_point_mask=mask)
        gt,pred=truth[chosen]-ego[chosen],flow[chosen]-ego[chosen]
        epe=float(np.linalg.norm(pred-gt,axis=1).mean())
        row=dict(vehicle=vehicle,scene_id=SCENE,timestamp0=first,timestamp1=second,patience=patience,
                 vehicle_points=count,forward_steps=len(losses),optimizer_steps=len(losses)-int(stopped),
                 export_step=exported,stop_reason="early_stopping" if stopped else "max_iterations",
                 optimization_s=elapsed,vehicle_epe_m=epe,mean_true_motion_m=float(np.linalg.norm(gt,axis=1).mean()),
                 mean_pred_motion_m=float(np.linalg.norm(pred,axis=1).mean()),
                 prediction=str((case_dir/pair).relative_to(out)),snapshot_sha256=digest)
        rows.append(row)
        print(json.dumps(row),flush=True)
        if patience in checks:
            source=path.parent if vehicle==81 else path.parent.parent
            loss_file,old_epe=reference(source,vehicle,patience,index)
            with loss_file.open(newline="") as f:
                prior=list(csv.DictReader(f))
            expected=np.array([float(r["loss"]) for r in prior],dtype=np.float32)
            common=min(len(expected),len(losses))
            diff=np.flatnonzero(expected[:common]!=losses[:common])
            comparison=dict(reference_loss=str(loss_file),reference_steps=len(expected),
                            reference_export_step=next(int(r["step_1_based"]) for r in prior if int(r["exported"])),
                            reference_epe_m=old_epe,epe_delta_m=epe-old_epe,
                            first_different_step=int(diff[0])+1 if len(diff) else None,
                            max_common_loss_delta=float(np.max(np.abs(expected[:common]-losses[:common]))))
            (case_dir/"reference.json").write_text(json.dumps(comparison,indent=2)+"\n")
            print(f"REFERENCE {vehicle} {patience} {comparison}",flush=True)
    prefixes=[]
    for patience,losses in histories.items():
        common=min(len(histories[10]),len(losses))
        np.testing.assert_array_equal(losses[:common], histories[10][:common])
        prefixes.append(dict(patience=patience,shared_steps=common,max_abs_delta=0))
    (directory/"prefix.json").write_text(json.dumps(prefixes,indent=2)+"\n")
    return rows


out = Path(sys.argv[1])
rows = [row for vehicle,case in CASES.items() for row in replay(out,vehicle,case)]
with (out/"vehicles.csv").open("w",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda row:(-row["vehicle"],row["patience"])))
