import os,sys,time,json,csv,hashlib,shutil,tarfile,difflib,subprocess,platform
from pathlib import Path
import numpy as np,torch,h5py
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parent; os.chdir(ROOT)
OUT=ROOT/"evidence_seflow"; OUT.mkdir(exist_ok=True)
for n in ["logs","source","predictions","figures"]: (OUT/n).mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
for n in ["seflow-spconv116-fix.log","seflow-demo-eval.log","seflow-weight-download.log","seflow-data-download.log"]:
 p=ROOT.parent/n
 if p.exists():shutil.copy2(p,OUT/"logs"/n)
for n in ["eval.py","run_demo_eval.sh","activate_seflow.sh","requirements-resolved.txt","environment.yaml","av2_seflow_demo_31_samples.csv"]:
 if (ROOT/n).exists():shutil.copy2(ROOT/n,OUT/"source"/n)
src=ROOT.parent/"seflow-source.tar.gz"
if src.exists():shutil.copy2(src,OUT/"source"/src.name)
for p in ROOT.glob("logs/jobs/**/.hydra"):
 dst=OUT/"logs"/str(p.parent.relative_to(ROOT/"logs")).replace("/","__")
 shutil.copytree(p,dst,dirs_exist_ok=True)
meta={"checkpoint_url":"https://zenodo.org/records/13744999/files/seflow_best.ckpt","author_alternative":"https://huggingface.co/kin-zhang/OpenSceneFlow/resolve/main/seflow_best.ckpt","code_url":"https://github.com/KTH-RPL/OpenSceneFlow","source_archive_sha256":sha(src) if src.exists() else None,"checkpoint_sha256":sha(ROOT/"checkpoints/seflow_best.ckpt"),"python":sys.version,"platform":platform.platform(),"gpu":subprocess.check_output(["nvidia-smi","--query-gpu=index,name,driver_version,memory.total","--format=csv,noheader"],text=True),"selected_gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),"argv":sys.argv,"scope":"same 31 demo validation pairs; capture hook preserves original metrics"}
tree=ROOT.parent/"seflow-tree.json"
if tree.exists():meta["recorded_github_tree_sha"]=json.loads(tree.read_text()).get("sha")
with tarfile.open(OUT/"source/actual_source_snapshot.tar.gz","w:gz") as tf:
 for p in ROOT.rglob("*"):
  rel=p.relative_to(ROOT)
  if p.is_file() and p.suffix in [".py",".yaml",".sh",".cpp",".cu",".h",".hpp"] and not any(s in rel.parts for s in [".venv","data","checkpoints","logs","build","evidence_seflow","__pycache__"]):
   tf.add(p,arcname=str(rel))
ck=torch.load(ROOT/"checkpoints/seflow_best.ckpt",map_location="cpu")
hp=ck.get("hyper_parameters",{})
(OUT/"checkpoint_hyperparameters.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(hp)),encoding="utf-8")
meta["checkpoint_epoch"]=ck.get("epoch");meta["checkpoint_global_step"]=ck.get("global_step")
(OUT/"provenance.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
pairs=list(csv.DictReader(open(ROOT/"av2_seflow_demo_31_samples.csv")))
train_scenes={p.stem for p in (ROOT/"data/demo/preprocess_v2/sensor/train").glob("*.h5")}
(OUT/"training_overlap_audit.json").write_text(json.dumps({"validation_scenes":sorted({r["scene_id"] for r in pairs}),"demo_train_scenes":sorted(train_scenes),"demo_scene_overlap":sorted(train_scenes & {r["scene_id"] for r in pairs}),"conclusion":"Demo train/val scene membership can be checked. The actual pretrained-weight training-frame manifest is not supplied; absence from training cannot be independently proven from this demo/checkpoint alone."},indent=2))
del ck
import src.trainer as tr
orig=tr.evaluate_leaderboard;origstep=tr.ModelWrapper.eval_only_step_;origforward=tr.ModelWrapper.run_model_wo_ground_data
ctx={}; records=[];times=[]
def step(self,batch,res):
 mask=batch["eval_mask"].squeeze()
 ctx["ground"]=batch["gm0"][mask].detach().cpu().numpy()
 ctx["point_index"]=torch.arange(len(mask),device=mask.device)[mask].cpu().numpy()
 return origstep(self,batch,res)
def forward(self,*a,**kw):
 torch.cuda.synchronize();t=time.perf_counter()
 out=origforward(self,*a,**kw)
 torch.cuda.synchronize();times.append(time.perf_counter()-t)
 return out
def capture(est,rigid,pc,gt,valid,cats):
 result=orig(est,rigid,pc,gt,valid,cats)
 i=len(records);r=pairs[i]
 arrays={k:v.detach().cpu().numpy() for k,v in dict(pred=est,rigid=rigid,pc=pc,gt=gt,valid=valid,category=cats).items()}
 finite=np.isfinite(arrays["pred"]).all(1)&np.isfinite(arrays["gt"]).all(1)&np.isfinite(arrays["rigid"]).all(1)&np.isfinite(arrays["pc"]).all(1)
 metric=finite&(np.linalg.norm(arrays["pc"][:,:2],axis=1)<=35)&arrays["valid"].astype(bool)
 dynamic=np.linalg.norm(arrays["gt"]-arrays["rigid"],axis=1)>=.05
 err=np.linalg.norm(arrays["pred"]-arrays["gt"],axis=1)
 arrays.update(metric_mask=metric,dynamic=dynamic,error=err,ground=ctx["ground"],point_index=ctx["point_index"])
 np.savez_compressed(OUT/"predictions"/("%02d.npz"%i),**arrays)
 records.append(dict(index=i,**r,n_points=len(metric),n_metric=int(metric.sum()),n_dynamic=int((metric&dynamic).sum()),mean_epe=float(err[metric].mean()),dynamic_epe=float(err[metric&dynamic].mean()) if (metric&dynamic).any() else None))
 return result
tr.ModelWrapper.eval_only_step_=step
tr.ModelWrapper.run_model_wo_ground_data=forward
tr.evaluate_leaderboard=capture
torch.cuda.reset_peak_memory_stats()
t0=time.perf_counter()
import runpy
runpy.run_path(str(ROOT/"eval.py"),run_name="__main__")
elapsed=time.perf_counter()-t0
assert len(records)==31,len(records)
with open(OUT/"per_frame_metrics.csv","w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
warm=times[5:]
timing={"wall_seconds_including_eval_setup_metrics_prediction_exports":elapsed,"model_preprocess_forward_seconds":times,"warmup_excluded":5,"steady_mean_ms":float(np.mean(warm)*1000),"steady_median_ms":float(np.median(warm)*1000),"steady_p95_ms":float(np.percentile(warm,95)*1000),"steady_pairs_per_second":float(1/np.mean(warm)),"max_allocated_gpu_MB":torch.cuda.max_memory_allocated()/2**20,"timing_scope":"CUDA synchronize around run_model_wo_ground_data: ground filtering + model forward + result unpack; excludes disk IO, official metric computation and NPZ export. Full wall time includes setup/weights/model load, metric computation and NPZ export. Shared server, no exclusive GPU reservation.","old_progress_bar_it_per_second":5.52,"old_speed_warning":"Historical progress-bar throughput, not pure model latency."}
(OUT/"timing.json").write_text(json.dumps(timing,indent=2))
(OUT/"capture_status.txt").write_text("SUCCESS 31/31 original metric calls preserved\n")
print("AUDIT CAPTURE SUCCESS",len(records),json.dumps(timing))
