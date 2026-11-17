from pathlib import Path
import json,csv,hashlib,tarfile,urllib.request,shutil,zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from sklearn.cluster import DBSCAN
R=Path(__file__).resolve().parent; O=R/"evidence_seflow"
rows=list(csv.DictReader(open(O/"per_frame_metrics.csv")))
for r in rows:
 for k in ["index","n_points","n_metric","n_dynamic"]:r[k]=int(r[k])
 for k in ["mean_epe","dynamic_epe"]:r[k]=float(r[k]) if r[k] else None
prov=json.loads((O/"provenance.json").read_text())
treefile=R.parent/"seflow-tree.json"
if treefile.exists():
 tree=json.loads(treefile.read_text()); mismatches=[]
 with tarfile.open(R.parent/"seflow-source.tar.gz") as tf:
  byname={m.name.split("/",1)[1]:m for m in tf.getmembers() if m.isfile() and "/" in m.name}
  for f in tree.get("tree",[]):
   if f["type"]=="blob" and f["path"] in byname:
    b=tf.extractfile(byname[f["path"]]).read()
    if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=f["sha"]:mismatches.append(f["path"])
 prov["original_archive_git_blob_mismatches"]=mismatches
 try:
  req=urllib.request.Request("https://api.github.com/repos/KTH-RPL/OpenSceneFlow/commits?per_page=100",headers={"User-Agent":"SeFlow-reproduction-audit"})
  commits=json.load(urllib.request.urlopen(req,timeout=30))
  matches=[c for c in commits if c["commit"]["tree"]["sha"]==tree["sha"]]
  prov["matched_source_commits"]=[{"sha":c["sha"],"date":c["commit"]["committer"]["date"],"url":c["html_url"]} for c in matches]
 except Exception as e:prov["commit_lookup_error"]=str(e)
(O/"provenance.json").write_text(json.dumps(prov,indent=2))
order=sorted([r for r in rows if r["n_dynamic"]>=20],key=lambda r:r["dynamic_epe"],reverse=True)
if len(order)<2:order=sorted(rows,key=lambda r:r["mean_epe"],reverse=True)
a=order[0];b=next((r for r in order[1:] if abs(r["index"]-a["index"])>=8),order[1])
def load(r):return dict(np.load(O/"predictions"/("%02d.npz"%r["index"])))
def flowrgb(f):
 n=np.linalg.norm(f,axis=1);ang=np.arctan2(f[:,1],f[:,0])
 return hsv_to_rgb(np.stack([(ang+np.pi)/(2*np.pi),np.clip(n/1.,0,1),np.ones(len(n))],1))
def plot(r,center=None,label="overview"):
 d=load(r);m=d["metric_mask"];pc=d["pc"];gt=d["gt"]-d["rigid"];pr=d["pred"]-d["rigid"]
 if center is not None:m=m&(abs(pc[:,0]-center[0])<=3.5)&(abs(pc[:,1]-center[1])<=3.5)
 ids=np.flatnonzero(m)
 if len(ids)>14000:ids=np.random.default_rng(42069).choice(ids,14000,replace=False)
 fig,axs=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
 for ax,f,title in zip(axs[:2],[gt,pr],["Ground truth residual flow","SeFlow residual flow"]):
  ax.scatter(pc[ids,0],pc[ids,1],c=flowrgb(f[ids]),s=3 if center is not None else .65,rasterized=True)
  q=ids[d["dynamic"][ids]]
  if len(q)>180:q=q[::int(np.ceil(len(q)/180))]
  ax.quiver(pc[q,0],pc[q,1],f[q,0],f[q,1],angles="xy",scale_units="xy",scale=1,width=.003,color="#f8f8ff")
  ax.set_title(title)
 vmax=max(.1,float(np.percentile(d["error"][m],95))) if m.any() else .1
 im=axs[2].scatter(pc[ids,0],pc[ids,1],c=d["error"][ids],cmap="magma",vmin=0,vmax=vmax,s=5 if center is not None else 1)
 axs[2].set_title("Point endpoint error (m)");fig.colorbar(im,ax=axs[2],label="EPE (m)")
 for ax in axs:
  ax.set_aspect("equal");ax.set_xlabel("x (m)");ax.set_ylabel("y (m)");ax.grid(alpha=.15);ax.set_facecolor('#202536')
  ax.set_xlim((-35,35) if center is None else (center[0]-3.5,center[0]+3.5));ax.set_ylim((-35,35) if center is None else (center[1]-3.5,center[1]+3.5))
 fig.suptitle("AV2 "+r["scene_id"]+" | "+r["timestamp0"]+" -> "+r["timestamp1"]+"\nSame view / same mask; ego motion subtracted; arrows 1x; shared flow saturation cap 1 m/pair",fontsize=10)
 name="%s_sample_%02d.png"%(label,r["index"]);fig.savefig(O/"figures"/name,dpi=140,bbox_inches="tight",pad_inches=0.15);plt.close(fig)
 return name
cases=[]
for no,r in enumerate([a,b],1):
 d=load(r);m=d["metric_mask"]&d["dynamic"]
 ids=np.flatnonzero(m&(d["error"]>=np.percentile(d["error"][m],70)))
 centers=[]
 if len(ids)>=8:
  labs=DBSCAN(eps=1.0,min_samples=8).fit_predict(d["pc"][ids,:2])
  for lab in set(labs)-{-1}:
   g=ids[labs==lab];centers.append((float(d["error"][g].mean()),d["pc"][g,:2].mean(0)))
 center=max(centers,key=lambda x:x[0])[1] if centers else d["pc"][int(np.argmax(np.where(m,d["error"],-1))),:2]
 roi=m&(abs(d["pc"][:,0]-center[0])<=3.5)&(abs(d["pc"][:,1]-center[1])<=3.5)
 gt=d["gt"][roi]-d["rigid"][roi];pr=d["pred"][roi]-d["rigid"][roi]
 gn=np.linalg.norm(gt,axis=1);pn=np.linalg.norm(pr,axis=1)
 ratio=float(pn.mean()/gn.mean());angles=np.degrees(np.arccos(np.clip((gt*pr).sum(1)/(gn*pn+1e-9),-1,1)))
 reason=("Motion magnitude is underestimated. Static-flow regularization and nearest-neighbor self-supervision may favor a low-motion solution; this is a hypothesis, not a causal result." if ratio<.7 else "Motion magnitude is overestimated while directions remain broadly aligned. Ambiguous nearest-neighbor correspondences or cluster-level motion propagation may over-assign motion; this is a hypothesis, not a causal result." if ratio>1.3 else "Local flow error remains despite comparable average magnitudes. Voxelization and correspondence ambiguity are plausible contributors; not a proven cause.")
 c={"case":no,**r,"roi_center_xy":center.tolist(),"roi_dynamic_points":int(roi.sum()),"roi_dynamic_epe_m":float(d["error"][roi].mean()),"roi_gt_motion_m":float(gn.mean()),"roi_pred_motion_m":float(pn.mean()),"motion_ratio":ratio,"mean_direction_error_deg":float(angles.mean()),"range_m":float(np.linalg.norm(d["pc"][roi,:2],axis=1).mean()),"method_related_hypothesis":reason}
 c["overview"]=plot(r,label="failure_%d_overview"%no);c["zoom"]=plot(r,center,label="failure_%d_zoom"%no);cases.append(c)
plot(rows[0],label="reference")
(O/"failure_cases.json").write_text(json.dumps(cases,indent=2))
t=json.loads((O/"timing.json").read_text());overlap=json.loads((O/"training_overlap_audit.json").read_text())
text="""# SeFlow reproducibility package
## Verified scope
Same 31 AV2 demo validation pairs, one scene. This is not full AV2 benchmark reproduction.
Original complete successful log: logs/seflow-spconv116-fix.log. Supplemental full log: logs/audit_capture.log.
Original Three-way EPE 0.07215089642128635; supplemental run 0.07215089602766143 (difference below 4e-10).
Original evaluation code and all metric calls preserved; instrumentation only saves tensors and adds synchronized timing.
The outputs are scene flow from source timestamp0 to adjacent timestamp1, in the source coordinate convention.
## Re-run
See source/run_demo_eval.sh and source/activate_seflow.sh. GPU 5; WANDB disabled.
Capture command: source activate_seflow.sh; CUDA_VISIBLE_DEVICES=5 python audit_capture.py checkpoint=/raid5/qiaozm/OpenSceneFlow-main/checkpoints/seflow_best.ckpt dataset_path=/raid5/qiaozm/OpenSceneFlow-main/data/demo/preprocess_v2/sensor data_mode=val supervised_flag=False wandb_mode=disabled
Code: source/seflow-source.tar.gz is the original archive; actual_source_snapshot.tar.gz stores the used source and compatibility changes. provenance.json records SHA256, Git tree verification and matching commit if found.
Weight actual source: https://zenodo.org/records/13744999/files/seflow_best.ckpt ; SHA256 in provenance.json. Author alternative: https://huggingface.co/kin-zhang/OpenSceneFlow/resolve/main/seflow_best.ckpt
## Training overlap audit
Author paper describes AV2 Sensor train/val separation: https://arxiv.org/html/2407.01702v1
Author model card does not publish an exact training-frame manifest for this checkpoint: https://huggingface.co/kin-zhang/OpenSceneFlow
Demo train scenes: """+str(overlap["demo_train_scenes"])+"""
Demo val scenes: """+str(overlap["validation_scenes"])+"""
Demo scene overlap: """+str(overlap["demo_scene_overlap"])+"""
Checkpoint hyperparameters are preserved in checkpoint_hyperparameters.yaml. No full actual-training-frame manifest is available here, so non-use of these validation frames during weight training cannot be independently certified. Do not present this mini demo as an independently established held-out benchmark.
## Protocol for comparison with FastNSF
Use exactly av2_seflow_demo_31_samples.csv, source-to-next frame direction, identical point coordinates, ego-motion convention, original HDF5 eval_mask and flow_is_valid, finite-value filtering, 35 m radial XY restriction, category mapping and original src/utils/eval_metric.py + src/utils/av2_eval.py.
Model forward removes ground points, but final flow is reconstructed for original points using rigid flow for ground/out-of-model points. Do not assume the model input mask equals the scoring mask.
Plots/per-frame EPE additionally require flow_is_valid true and radius <=35 m. Original aggregate metrics remain authoritative; per-frame mean EPE is not aggregate three-way EPE.
NaNs for absent classes are not numerical scores or failures.
## Runtime
Hardware/driver/visible GPU: provenance.json. Shared server; no exclusive GPU.
Original progress 5.52 it/s is progress-bar throughput only.
Supplemental wall time including setup, weights/model loading, metrics and NPZ export: %.6f s.
CUDA-synchronized ground-filter + forward + unpack, excluding disk IO/metrics/export; first 5 samples excluded: mean %.3f ms, median %.3f ms, p95 %.3f ms (26 samples).
Peak allocated GPU memory in this captured process: %.2f MiB.
Prediction export and synchronization affect full wall time. Compare FastNSF only with matching timing boundary, warm-up policy, hardware and precision.
## Figures and failure cases
All panels use the same source view, valid-point mask and axes. GT/pred subtract the same rigid flow. Arrows have physical scale 1x; shared flow-color saturation cap is 1 m/pair. Error maps are in meters.
Five PNGs: reference overview, two high-dynamic-error frame-pair overviews, and their 7x7 m zooms.
The two cases are different frame pairs in ONE scene, not independent scenes. Candidates ranked by dynamic EPE; separation >=8 evaluation indices when possible. Zoom center selected from high-error dynamic-point clusters; selection is explicitly error-biased.
"""%(t["wall_seconds_including_eval_setup_metrics_prediction_exports"],t["steady_mean_ms"],t["steady_median_ms"],t["steady_p95_ms"],t["max_allocated_gpu_MB"])
for c in cases:
 text+="\n### Case %d\nFrame pair %s -> %s.\nROI dynamic EPE %.6f m, dynamic points %d, range %.2f m, GT residual %.4f m/pair, predicted residual %.4f m/pair, predicted/GT magnitude %.3f.\n%s\nFigures: figures/%s and figures/%s.\n"%(c["case"],c["timestamp0"],c["timestamp1"],c["roi_dynamic_epe_m"],c["roi_dynamic_points"],c["range_m"],c["roi_gt_motion_m"],c["roi_pred_motion_m"],c["motion_ratio"],c["method_related_hypothesis"],c["overview"],c["zoom"])
text+="\nGit commit could not be resolved from the saved tree ID; use the bundled original archive SHA256 and actual source snapshot as the exact reproducibility identifiers. Do not present the tree ID as a commit ID.\n"
(O/"REPORT.md").write_text(text,encoding="utf-8")
for p in [R/"audit_capture.py",Path(__file__)]:shutil.copy2(p,O/"source"/p.name)
shutil.copy2(R/"audit_capture.log",O/"logs/audit_capture.log")
shutil.copy2(R/"av2_seflow_demo_31_samples.csv",O/"av2_seflow_demo_31_samples.csv")
with zipfile.ZipFile(R/"seflow_evidence_full.zip","w",zipfile.ZIP_DEFLATED) as z:
 for p in O.rglob("*"):
  if p.is_file():z.write(p,p.relative_to(O))
with zipfile.ZipFile(R/"seflow_evidence_brief.zip","w",zipfile.ZIP_DEFLATED) as z:
 for p in O.rglob("*"):
  if p.is_file() and "predictions" not in p.relative_to(O).parts:z.write(p,p.relative_to(O))
print("CASE_SUMMARY",json.dumps(cases))
print("SOURCE",json.dumps(prov.get("matched_source_commits",[])),prov.get("original_archive_git_blob_mismatches"))
print("PACKAGES",[(p.name,p.stat().st_size) for p in R.glob("seflow_evidence_*.zip")])
