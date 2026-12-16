"""Prepare and freeze held-out AV2 pairs using the official val data and masks."""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import random
import subprocess
import shutil
import sys
from urllib.parse import quote, urlencode
from xml.etree import ElementTree
from zipfile import ZipFile

HOST = "https://argoverse.s3.amazonaws.com"
PREFIX = "datasets/av2/sensor/val/"
MASK = "https://argoverse.s3.us-east-1.amazonaws.com/tasks/3d_scene_flow/zips/val-masks.zip"
SEED = 42069
EXCLUDE = {"25e5c600-36fe-3245-9cc0-40ef91620c22"}
ROOT = Path(sys.argv[1]).resolve()


def download(url, path):
    if path.is_file():
        return
    temp = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([shutil.which("curl.exe") or "curl", "-fsSL", "--retry", "3", "--connect-timeout", "15",
                    "--max-time", "240",  "-o", str(temp), url], check=True)
    temp.replace(path)


def s3_list(prefix, delimiter=None):
    cache=ROOT/"source-lists"/(prefix.strip("/").replace("/","_")+("_scenes" if delimiter else "")+".json")
    if cache.is_file():
        yield from json.loads(cache.read_text())
        return
    params = {"list-type": "2", "prefix": prefix}
    tag = "CommonPrefixes" if delimiter else "Contents"
    field = "Prefix" if delimiter else "Key"
    if delimiter:
        params["delimiter"] = delimiter
    values=[]
    while True:
        xml = subprocess.check_output([shutil.which("curl.exe") or "curl", "-fsSL", "--retry", "3", "--max-time", "35",
                                       f"{HOST}/?{urlencode(params)}"])
        node = ElementTree.fromstring(xml)
        values.extend(item.findtext("{*}"+field) for item in node.findall("{*}"+tag))
        continuation = node.findtext("{*}NextContinuationToken")
        if not continuation:
            break
        params["continuation-token"] = continuation
    cache.parent.mkdir(parents=True,exist_ok=True)
    cache.write_text(json.dumps(values)+"\n")
    yield from values


def acquire(scene, data, masks):
    prefix=PREFIX+scene+"/"
    keys=[key for part in ("sensors/lidar/","map/","calibration/") for key in s3_list(prefix+part)]
    keys.extend(prefix+name for name in ("annotations.feather","city_SE3_egovehicle.feather"))
    lidar={Path(key).stem:key for key in keys if "/sensors/lidar/" in key and key.endswith(".feather")}
    timeline=sorted(lidar,key=int)
    pairs=[(a,b) for a,b in zip(timeline,timeline[1:]) if a in masks]
    pairs=[pairs[j*(len(pairs)-1)//4] for j in range(5)]
    wanted_frames={t for pair in pairs for t in pair}
    lidar_keys={lidar[t] for t in wanted_frames}
    wanted = []
    for key in keys:
        relative = key[len(PREFIX+scene)+1:]
        if key in lidar_keys or relative.startswith(("map/","calibration/")) or relative in {
                "annotations.feather","city_SE3_egovehicle.feather"}:
            if not relative.endswith("/"):
                wanted.append((f"{HOST}/{quote(key)}",data/scene/relative))
    assert sum("/sensors/lidar/" in url for url,_ in wanted) >= 6
    assert any(path.name=="annotations.feather" for _,path in wanted)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item: download(*item),wanted))
    return len(wanted),pairs,timeline


def build_h5(scene,data,output,pairs,archive,names):
    import h5py
    import numpy as np
    import pandas as pd
    from dataprocess.extract_av2 import compute_sceneflow, read_pose_pc_ground, ArgoverseStaticMap

    scene_map=ArgoverseStaticMap.from_map_dir(data/scene/"map",build_raster=True)
    instances=defaultdict(lambda:len(instances))
    temp=output.with_suffix(".partial")
    with h5py.File(temp,"w") as h5:
        for stamp in sorted({t for pair in pairs for t in pair},key=int):
            points,lidar_id,lidar_dt,pose,ground=read_pose_pc_ground(data,scene,int(stamp),scene_map)
            group=h5.create_group(stamp)
            for key,value in dict(lidar=points,pose=pose.transform_matrix,ground_mask=ground,
                                  lidar_id=lidar_id,lidar_dt=lidar_dt).items():
                group.create_dataset(key,data=value.astype({"ground_mask":bool,"lidar_id":np.uint8}.get(key,np.float32)))
        for first,second in pairs:
            flow=compute_sceneflow(data,scene,(int(first),int(second)),instances)
            group=h5[first]
            with archive.open(names[first]) as stream:
                mask=pd.read_feather(stream).to_numpy().astype(bool)
            assert mask.size==len(group["lidar"])
            for key,value,dtype in (
                ("flow",flow["flow_0_1"],np.float32),("flow_is_valid",flow["valid_0"],bool),
                ("flow_category_indices",flow["classes_0"],np.uint8),("flow_instance_id",flow["instances"],np.int16),
                ("ego_motion",flow["ego_motion"].transform_matrix,np.float32),("eval_mask",mask,bool),
            ):
                group.create_dataset(key,data=np.asarray(value,dtype=dtype))
    temp.replace(output)


def eligible(scene, h5_path, pairs):
    import h5py
    import numpy as np
    from src.utils.av2_eval import FOREGROUND_BACKGROUND_BREAKDOWN
    foreground=next(ids for key,ids in FOREGROUND_BACKGROUND_BREAKDOWN.items() if key.value=="Foreground")
    rows=[]
    with h5py.File(h5_path,"r") as h5:
        frames=sorted(h5,key=int)
        for first,second in pairs:
            f=h5[first]
            if "eval_mask" not in f or "flow" not in f:
                continue
            points=f["lidar"][:,:3]
            truth=f["flow"][:]
            pose0,pose1=f["pose"][:],h5[second]["pose"][:]
            assert np.isfinite(pose0).all() and np.isfinite(pose1).all()
            transform=np.linalg.solve(pose1.astype(np.float64),pose0.astype(np.float64)).astype(np.float32)
            rigid=(points @ transform[:3,:3].T + transform[:3,3])-points
            category=f["flow_category_indices"][:].reshape(-1)
            mask=f["eval_mask"][:].reshape(-1).astype(bool)&~f["ground_mask"][:].reshape(-1).astype(bool)
            valid=f["flow_is_valid"][:].reshape(-1).astype(bool)
            assert points.shape==truth.shape and len(mask)==len(valid)==len(category)==len(points)
            score=mask & valid & np.isfinite(points).all(axis=1) & np.isfinite(truth).all(axis=1)
            score &= np.linalg.norm(points[:,:2],axis=1)<=35
            fd=int((score & np.isin(category,foreground) & (np.linalg.norm(truth-rigid,axis=1)>=.05)).sum())
            if fd:
                assert len(h5[second]["lidar"]) > 0
                rows.append(dict(scene_id=scene,timestamp0=first,timestamp1=second,fd_points=fd))
    return frames,rows



scenes=['9e9bcfb7-601d-3d80-bc12-ef7025174beb','22052525-4f85-3fe8-9d7d-000a9fffce36','2ff4f798-78d9-3384-87e9-61928aa4cb6d']
data=ROOT/'raw/sensor/val'
val=ROOT/'data'
val.mkdir(exist_ok=True)
rows=[]
with ZipFile(ROOT/'masks/val-masks.zip') as archive:
 for scene in scenes:
    names={Path(n).stem:n for n in archive.namelist() if n.startswith(scene+'/') and n.endswith('.feather')}
    print(scene,flush=True)
    _,pairs,timeline=acquire(scene,data,names)
    out=val/(scene+'.h5')
    if not out.exists():build_h5(scene,data,out,pairs,archive,names)
    for a,b in pairs:rows.append(dict(scene=scene,key=scene[:8]+'_'+a,a=a,b=b,split='heldout'))
(ROOT/'pairs.json').write_text(json.dumps(rows,indent=2))
