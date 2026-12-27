"""Rescore the A and 96x6 outputs exported by a new Table 32 run."""
import csv, hashlib, sys
from pathlib import Path
import h5py
import numpy as np

def score(path, h5path, stamp, digest):
    with np.load(path, allow_pickle=False) as pred:
        flow, idx, warped = (pred[k] for k in ["prediction","source_indices","ego_points"])
    if hashlib.sha256(flow.tobytes()).hexdigest() != digest:
        raise ValueError(f"Prediction hash mismatch: {path}")
    with h5py.File(h5path) as h:
        s=h[stamp]
        x=s["lidar"][:,:3].astype("float32")
        valid=s["flow_is_valid"][:].ravel().astype(bool)
        if "eval_mask" in s:
            valid &= s["eval_mask"][:].ravel().astype(bool)
        gt=s["flow"][:].astype("float32")
        source=(~s["ground_mask"][:].ravel().astype(bool)) & (np.abs(x)<=[51.2,51.2,3]).all(1)
    if not np.array_equal(idx,np.flatnonzero(source)) or flow.shape!=warped.shape or flow.shape!=(len(idx),3):
        raise ValueError(f"Source mismatch: {path}")
    mask=(valid & np.isfinite(gt).all(1) & (np.linalg.norm(x[:,:2],axis=1)<=35))[idx]
    target=gt[idx]-(warped-x[idx])
    dynamic=np.linalg.norm(target,axis=1)>=0.05
    error=np.linalg.norm(flow-target,axis=1)
    return [float(error[m].mean()) if m.any() else None for m in (mask,mask&dynamic,mask&~dynamic)]

def main(data,out):
    with (out/"runs.csv").open(encoding="utf-8-sig") as f:
        runs=list(csv.DictReader(f))
    fields=["epe_all","epe_dynamic","epe_static"]
    result={}
    for r in runs:
        if r["name"] not in ("A","96x6"):
            continue
        k=(r["key"],r["seed"],r["name"])
        stamp=k[0].split("_")[-1]
        values=score(out/"predictions"/("_".join(k)+".npz"),data/(r["scene"]+".h5"),stamp,r["flow_hash"])
        for field,v in zip(fields,values):
            if not ((v is None and not r[field]) or (v is not None and abs(v-float(r[field]))<=1e-6)):
                raise ValueError((k, field, v, r[field]))
        result[k]=values
    if len(result)!=120:
        raise ValueError("Expected 120 distinct A and 96x6 outputs")
    with (out/"rescored.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["key","seed","name"]+fields)
        for k,v in result.items():
            writer.writerow([*k,*v])

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
