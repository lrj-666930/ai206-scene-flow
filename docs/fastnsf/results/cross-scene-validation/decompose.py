import ast
import __future__
import csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

root = Path(__file__).parent
evidence = root / "evidence"
scoring = Path("fastnsf-smoke-repro-20261118/opensceneflow/src/utils/av2_eval.py")
extract = root / "extract-av2-fixed.py"
if not extract.exists():
    extract = Path("D:/3D/seflow-results/audit-20261117/upstream/OpenSceneFlow-main/dataprocess/extract_av2.py")

def load_functions(path, namespace, names, excluded):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if
                 (isinstance(node, (ast.Import, ast.ImportFrom)) and ast.unparse(node) not in excluded)
                 or isinstance(node, (ast.AnnAssign, ast.ClassDef))
                 or (isinstance(node, ast.FunctionDef) and node.name in names)]
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)

ns = {}
load_functions(scoring, ns, {"read_ego_SE3_sensor"}, {"from rich.progress import track"})
load_functions(extract, ns, {"compute_sceneflow","read_pose_pc_ground"},
               {"from tqdm import tqdm","import fire, time, h5py",
                "from dataprocess.misc_data import create_reading_index, check_h5py_file_exists",
                "from src.utils.av2_eval import read_ego_SE3_sensor"})
foreground = next(v for k,v in ns["FOREGROUND_BACKGROUND_BREAKDOWN"].items() if k.value=="Foreground")
assert 0 not in foreground
manifest = list(csv.DictReader((evidence/"manifest.csv").open()))
reference = {(r["scene_id"],r["timestamp0"],r["patience"]):r
             for r in csv.DictReader((evidence/"full/per-pair.csv").open())}
records = []
raw = root/"raw/sensor/val"
with ZipFile(root/"val-masks.zip") as archive:
    members = {"/".join(k.split("/")[-2:]): k for k in archive.namelist()}
    for pair in manifest:
        scene,a,b = pair.values()
        maps = ns["ArgoverseStaticMap"].from_map_dir(raw/scene/"map",build_raster=True)
        xyz,_,_,_,ground = ns["read_pose_pc_ground"](raw,scene,int(a),maps)
        gt = ns["compute_sceneflow"](raw,scene,(int(a),int(b)),defaultdict(int))
        truth = gt["flow_0_1"].astype(np.float32)
        labels = gt["classes_0"].reshape(-1)
        with archive.open(members[f"{scene}/{a}.feather"]) as stream:
            official = pd.read_feather(stream).to_numpy().reshape(-1).astype(bool)
        data = [dict(np.load(evidence/"full"/f"p{p}"/"predictions"/scene/f"{a}_{b}.npz")) for p in (10,50)]
        for saved in data:
            for key,value in pair.items():
                assert saved[key].item()==value
            np.testing.assert_array_equal(xyz.astype(np.float32),saved["source_xyz"])
            for key in ("pose_flow","official_point_mask"):
                np.testing.assert_array_equal(data[0][key],saved[key])
            assert np.isfinite(saved["final_flow"]).all()
        ego = data[0]["pose_flow"]
        valid = official & ~ground & gt["valid_0"].reshape(-1) & (np.linalg.norm(xyz.astype(np.float32)[:,:2],axis=1)<=35)
        valid &= np.isfinite(truth).all(axis=1) & np.isfinite(ego).all(axis=1)
        np.testing.assert_array_equal(valid,data[0]["official_point_mask"])
        dynamic = np.linalg.norm(truth-ego,axis=1)>=.05
        fg = np.isin(labels,foreground)
        groups = {"FD":fg&dynamic,"FS":fg&~dynamic,"BS":(labels==0)&~dynamic,
                  "background_dynamic":(labels==0)&dynamic,"other":~fg&(labels!=0)}
        assert np.all(sum(g.astype(int) for g in groups.values())==1)
        errors = [np.linalg.norm(x["final_flow"].astype(float)-truth,axis=1) for x in data]
        residual = [np.linalg.norm(x["final_flow"].astype(float)-ego,axis=1) for x in data]
        for p,error in zip((10,50),errors):
            ref = reference[scene,a,str(p)]
            assert valid.sum()==int(ref["eval_points"])
            assert (groups["FD"]&valid).sum()==int(ref["fd_points"])
            assert np.isclose(error[valid].mean(),float(ref["epe_m"]),atol=2e-7,rtol=0)
            assert np.isclose(error[groups["FD"]&valid].mean(),float(ref["fd_m"]),atol=2e-6,rtol=0)
        for kind, mask in groups.items():
            take = mask&valid
            records.append(dict(**pair,category=kind,n=int(take.sum()),
                                s10=errors[0][take].sum(),s50=errors[1][take].sum(),
                                motion10=residual[0][take].sum(),motion50=residual[1][take].sum(),
                                motion_gt=np.linalg.norm(truth-ego,axis=1)[take].sum()))
        print(a,flush=True)
with (root/"decomposition.csv").open("w",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
