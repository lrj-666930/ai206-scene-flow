"""CPU re-evaluation of the released SeFlow NPZ capture using pinned OpenSceneFlow."""
import csv,json,sys
from pathlib import Path
import numpy as np
import torch
package,source,out=map(lambda p:Path(p).resolve(),sys.argv[1:4])
sys.path.insert(0,str(source))
from src.utils.eval_metric import OfficialMetrics,evaluate_leaderboard,evaluate_leaderboard_v2,evaluate_ssf
rows=list(csv.DictReader((package/"av2_seflow_demo_31_samples.csv").open()))
assert len(rows)==31 and len(list((package/"predictions").glob("*.npz")))==31
metric=OfficialMetrics();error_sum=0.;point_count=0
for i,row in enumerate(rows):
 with np.load(package/"predictions"/f"{i:02d}.npz",allow_pickle=False) as f:
  d={k:f[k] for k in f.files}
 args=tuple(torch.from_numpy(d[k]) for k in ("pred","rigid","pc","gt","valid","category"))
 metric.step(evaluate_leaderboard(*args),evaluate_leaderboard_v2(*args),evaluate_ssf(*args))
 mask=d["metric_mask"]
 err=np.linalg.norm(d["pred"][mask].astype(float)-d["gt"][mask].astype(float),axis=1)
 error_sum+=err.sum();point_count+=len(err)
metric.normalize()
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
 return x
result=clean({"point_weighted_epe_m":error_sum/point_count,"points":point_count,"three_way":metric.epe_3way,"bnepe":metric.bucketed,"success":31,"failed":0})
out.mkdir(parents=True,exist_ok=True)
(out/"seflow-metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
assert np.isclose(result["three_way"]["Three-way"],0.07215089602766143,atol=1e-9)
assert np.isclose(result["bnepe"]["Mean"]["Dynamic"],0.31031579613612537,atol=1e-9)
print(json.dumps(result,indent=2))
