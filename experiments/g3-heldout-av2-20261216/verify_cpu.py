"""Offline release verification. No CUDA or model deserialization."""
import argparse, csv, hashlib, json, math, os, re, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZipFile
if not __debug__:
    raise RuntimeError("Use Python without -O")
H=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument("assets",type=Path,help="Directory with both release zip files")
ap.add_argument("--data",type=Path,help="Directory with three H5 files")
ap.add_argument("--osf",type=Path,help="OpenSceneFlow source checkout")
ap.add_argument("--out",type=Path,default=Path("heldout_cpu"))
args=ap.parse_args()
assert bool(args.data)==bool(args.osf), "Supply both --data and --osf"
def digest(b):return hashlib.sha256(b).hexdigest()
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
runs=rows(H/"results/per_run.csv")
assert len(runs)==len({r["run_id"] for r in runs})==180
pred=args.assets/"G3_predictions.zip"
dec=args.assets/"G3_decisions.zip"
assert digest(pred.read_bytes())=="0b63a69a78abd4d1267a05f58fd1f59894edfde40306d6a8407b1961d3d14696"
assert digest(dec.read_bytes())=="e7724d79073e0b2eb94f9915b884676073bc7848e1aea84aadcbbeff4db168f6"
expected={(r["run_id"],int(r["step"])):r for r in rows(H/"results/decisions.csv")}
seen=set()
with ZipFile(pred) as z,ZipFile(dec) as log:
    assert len(z.namelist())==78 and len(log.namelist())==180
    for r in runs:
        rid=r["run_id"]
        assert re.fullmatch("[a-zA-Z0-9_]+",rid)
        h=r["prediction_sha256"]
        assert digest(z.read(h+".npz"))==h
        for d in json.loads(log.read(rid+"/decisions.json")):
            if "features" in d:
                k=(rid,d["step"])
                assert k not in seen
                seen.add(k)
                assert d["action"]==expected[k]["action"]
                assert d["predicted_gain"][-1]==float(expected[k]["gpu_host_gain_m"])
    assert seen==set(expected) and len(seen)==134
    print("Archive integrity OK: 180 runs, 78 NPZ, 134 decisions.")
    if not args.data:
        print("Archive only: no metric recomputation.")
        sys.exit(0)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    for x in {p["scene"] for p in json.loads((H/"pairs.json").read_text())}:
        f=args.data/(x+".h5")
        (out/"data").mkdir(exist_ok=True)
        shutil.copyfile(f,out/"data"/f.name)
    for r in runs:
        folder=out/"results/runs"/r["run_id"]
        folder.mkdir(parents=True)
        (folder/"prediction.npz").write_bytes(z.read(r["prediction_sha256"]+".npz"))
shutil.copyfile(H/"pairs.json",out/"pairs.json")
shutil.copyfile(H/"results/per_run.csv",out/"results/per_run.csv")
env=dict(os.environ,PYTHONPATH=str(H/"cpu_only")+os.pathsep+os.environ.get("PYTHONPATH",""),CUDA_VISIBLE_DEVICES="")
subprocess.run([sys.executable,"-B",str(H/"score.py"),str(out),str(args.osf.resolve())],check=True,env=env)
# Validate identities exactly. Report every floating-point difference.
comparisons=[]
failures=[]
for name in ["frames","scenes","seeds","summary"]:
    rel="results/"+name+".csv"
    ref,got=rows(H/rel),rows(out/rel)
    assert len(got)==len(ref)
    for line,(a,b) in enumerate(zip(ref,got),2):
        for k in ("model","seed","scene","t0","t1","eligible","scored","pairs","sha256"):
            if k in a:assert a[k]==b[k],(name,k,a,b)
        for k in ("EPE_m","FD_m","FS_m","BS_m","three_way_m","dynamic_BNEPE"):
            x,y=float(a[k]),float(b[k])
            tol=2e-6 if name=="frames" and k.endswith("_m") else 1e-6
            gap=abs(x-y)
            ok=(math.isnan(x) and math.isnan(y)) or (math.isfinite(gap) and gap<=tol)
            row=(name,line,k,x,y,gap,tol,ok)
            comparisons.append(row)
            if not ok:failures.append(row)
with (out/"differences.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f)
    w.writerow(["table","line","metric","reference","actual","abs_diff","tolerance","pass"])
    w.writerows(comparisons)
if failures:
    raise ValueError(f"{len(failures)} mismatches, first: {failures[0]}. See differences.csv")
print(f"CPU metrics match ({len(comparisons)} comparisons). Timing is archived, not remeasured.")
