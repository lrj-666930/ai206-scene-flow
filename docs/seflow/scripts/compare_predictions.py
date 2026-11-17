"""Recompute SeFlow and FastNSF using the same archived AV2 evaluator on CPU."""
import csv, hashlib, json, sys
from pathlib import Path
import h5py
import numpy as np
import torch

se, fast, source, out = map(lambda p:Path(p).resolve(), sys.argv[1:5])
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(source))
from src.utils.eval_metric import OfficialMetrics,evaluate_leaderboard,evaluate_leaderboard_v2,evaluate_ssf
rows=list(csv.DictReader((se/"av2_seflow_demo_31_samples.csv").open()))
assert rows==list(csv.DictReader((fast/"manifest.csv").open())) and len(rows)==31
metrics=[OfficialMetrics(),OfficialMetrics(),OfficialMetrics()]
sums=[0.,0.,0.]; counts=[0,0,0]; checks=[]; instances=[]
with h5py.File(fast/"data/source"/(rows[0]["scene_id"]+".h5"),"r") as h5:
 for i,r in enumerate(rows):
  a,b=r["timestamp0"],r["timestamp1"]
  raw=h5[a]
  with np.load(se/"predictions"/f"{i:02d}.npz",allow_pickle=False) as f: d={k:f[k] for k in f.files}
  with np.load(fast/"full/predictions"/r["scene_id"]/f"{a}_{b}.npz",allow_pickle=False) as f: z={k:f[k] for k in f.files}
  idx=d["point_index"]
  assert idx.dtype==np.int64 and np.all(idx[1:]>idx[:-1]) and idx.min()>=0 and idx.max()<len(raw["lidar"])
  np.testing.assert_array_equal(d["pc"],raw["lidar"][:][idx,:3])
  differences={}
  for key,target in [("gt","flow"),("valid","flow_is_valid"),("category","flow_category_indices"),("ground","ground_mask")]:
   expected=raw[target][:][idx]
   differences[key]=int(np.count_nonzero(np.any(d[key]!=expected,axis=1) if expected.ndim==2 else d[key]!=expected))
  # SeFlow's saved input mask may include ground. Compare actual scoring masks.
  expected_raw=raw["eval_mask"][:].reshape(-1).astype(bool)&~raw["ground_mask"][:].reshape(-1).astype(bool)
  np.testing.assert_array_equal(idx,np.flatnonzero(expected_raw))
  np.testing.assert_allclose(d["rigid"],z["pose_flow"][idx],rtol=1e-5,atol=1e-5)
  assert d["pred"].shape==d["pc"].shape==d["gt"].shape
  assert np.isfinite(d["pred"]).all()
  actual_mask=(d["valid"]&np.isfinite(d["pred"]).all(1)&np.isfinite(d["gt"]).all(1)&
               np.isfinite(d["rigid"]).all(1)&np.isfinite(d["pc"]).all(1)&(np.linalg.norm(d["pc"][:,:2],axis=1)<=35))
  np.testing.assert_array_equal(actual_mask,d["metric_mask"])
  fullmask=np.zeros(len(raw["lidar"]),dtype=bool);fullmask[idx[actual_mask]]=True
  differences["gt_on_scored_points"]=int(np.count_nonzero(np.any(d["gt"]!=raw["flow"][:][idx],axis=1)&actual_mask))
  differences["valid_on_scored_points"]=int(np.count_nonzero((d["valid"]!=raw["flow_is_valid"][:][idx])&actual_mask))
  differences["category_on_scored_points"]=int(np.count_nonzero((d["category"]!=raw["flow_category_indices"][:][idx])&actual_mask))
  differences["scoring_mask"]=int(np.count_nonzero(fullmask!=z["official_point_mask"]))
  for j,(pred,rigid,pc,gt,valid,cat) in enumerate([
    (d["pred"],d["rigid"],d["pc"],d["gt"],d["valid"],d["category"]),
    (z["final_flow"][idx],z["pose_flow"][idx],raw["lidar"][:][idx],raw["flow"][:][idx],raw["flow_is_valid"][:][idx],raw["flow_category_indices"][:][idx]),
    (d["pred"],d["rigid"],d["pc"],raw["flow"][:][idx],raw["flow_is_valid"][:][idx],raw["flow_category_indices"][:][idx])]):
   args=tuple(torch.from_numpy(x) for x in (pred,rigid,pc,gt,valid,cat))
   v1=evaluate_leaderboard(*args); v2=evaluate_leaderboard_v2(*args)
   metrics[j].step(v1,v2,evaluate_ssf(*args))
   err=np.linalg.norm(pred[actual_mask].astype(float)-gt[actual_mask].astype(float),axis=1)
   sums[j]+=err.sum();counts[j]+=len(err)
  checks.append(dict(r,points=int(actual_mask.sum()),source_order=True,differences=differences))
 for case in json.loads((se/"failure_cases.json").read_text()):
  d=dict(np.load(se/"predictions"/f'{case["index"]:02d}.npz',allow_pickle=False))
  center=np.array(case["roi_center_xy"])
  roi=d["metric_mask"]&d["dynamic"]&np.all(np.abs(d["pc"][:,:2]-center)<=3.5,axis=1)
  error=np.linalg.norm(d["pred"]-d["gt"],axis=1)
  assert int(roi.sum())==case["roi_dynamic_points"]
  assert np.isclose(error[roi].mean(),case["roi_dynamic_epe_m"],atol=1e-6)
  ids=h5[case["timestamp0"]]["flow_instance_id"][:][d["point_index"]][roi]
  unique,n=np.unique(ids,return_counts=True)
  instances.append({"case":case["case"],"roi_epe_m":float(error[roi].mean()),"instance_counts":dict(zip(map(str,unique),map(int,n)))})
result={}
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
 return x
for i,name in enumerate(("SeFlow","FastNSF","SeFlow_common_GT")):
 metrics[i].normalize()
 result[name]=clean({"point_weighted_epe_m":sums[i]/counts[i],"points":counts[i],"three_way":metrics[i].epe_3way,"bnepe":metrics[i].bucketed,"success":31,"failed":0})
assert np.isclose(result["SeFlow"]["three_way"]["Three-way"],0.07215089602766143,atol=1e-9)
reference=json.loads((fast/"full/metrics.json").read_text())
assert np.isclose(result["FastNSF"]["three_way"]["Three-way"],reference["three_way_epe_m"]["Three-way"],atol=1e-8)
(out/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
(out/"pair-alignment.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
(out/"failure-audit.json").write_text(json.dumps(instances,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
print("FAILURE INSTANCES",instances)
