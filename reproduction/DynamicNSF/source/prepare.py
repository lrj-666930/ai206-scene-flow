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
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('group',choices=['pairs','training','validation10'])
ap.add_argument('--root',type=Path,default=Path('runtime'))
ap.add_argument('--first',action='store_true')
ap.add_argument('--download-only',action='store_true')
opt=ap.parse_args()
ROOT=opt.root.resolve()
rows=list(csv.DictReader(Path(__file__).with_name(opt.group+'.csv').open(encoding='utf-8-sig')))
if opt.first:rows=rows[:1];ROOT=ROOT/'smoke'


def download(url, path):
    if path.is_file():
        return
    temp = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([shutil.which("curl.exe") or "curl", "-fsSL", "--retry", "3", "--connect-timeout", "15",
                    "--max-time", "900",  "-o", str(temp), url], check=True)
    temp.replace(path)


def download_masks(dest):
    if dest.exists():return
    size=40445895
    def part(start):
        end=min(start+1048575,size-1)
        target=dest.with_suffix('.part'+str(start))
        if not target.exists() or target.stat().st_size!=end-start+1:
            subprocess.run([shutil.which('curl.exe') or 'curl','-fsSL','--retry','3','--max-time','300','-r',f'{start}-{end}','-o',str(target),MASK],check=True)
        if target.stat().st_size!=end-start+1:raise ValueError('Unexpected AV2 archive size; manually save val-masks.zip under '+str(ROOT))
        return target
    with ThreadPoolExecutor(6) as pool:
        parts=list(pool.map(part,range(0,size,1048576)))
    temp=dest.with_suffix('.assembled')
    with temp.open('wb') as f:
        for chunk in parts:f.write(chunk.read_bytes())
    with ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(dest)
    for chunk in parts:chunk.unlink()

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
    pairs=[(r['a'],r['b']) for r in rows if r['scene']==scene]
    assert all(a in timeline and timeline[timeline.index(a)+1]==b for a,b in pairs)
    wanted_frames={t for pair in pairs for t in pair}
    lidar_keys={lidar[t] for t in wanted_frames}
    wanted = []
    for key in keys:
        relative = key[len(PREFIX+scene)+1:]
        if key in lidar_keys or relative.startswith(("map/","calibration/")) or relative in {
                "annotations.feather","city_SE3_egovehicle.feather"}:
            if not relative.endswith("/"):
                wanted.append((f"{HOST}/{quote(key)}",data/scene/relative))
    assert sum("/sensors/lidar/" in url for url,_ in wanted) >= 2
    assert any(path.name=="annotations.feather" for _,path in wanted)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item: download(*item),wanted))
    return len(wanted),pairs,timeline


def build_h5(scene,data,output,pairs,archive,names):
    import h5py
    import numpy as np
    import pandas as pd
    from dataprocess.extract_av2 import compute_sceneflow, read_pose_pc_ground, ArgoverseStaticMap

    from dataprocess.extract_av2 import read_ego_SE3_sensor
    from coordinates import ego_points, check_frame, FRAME
    transform=read_ego_SE3_sensor(data/scene)["up_lidar"].transform_matrix
    scene_map=ArgoverseStaticMap.from_map_dir(data/scene/"map",build_raster=True)
    instances=defaultdict(lambda:len(instances))
    temp=output.with_suffix(".partial")
    with h5py.File(temp,"w") as h5:
        h5.attrs["frame"]=FRAME
        for stamp in sorted({t for pair in pairs for t in pair},key=int):
            points,lidar_id,lidar_dt,pose,ground=read_pose_pc_ground(data,scene,int(stamp),scene_map)
            points=ego_points(points,transform)
            group=h5.create_group(stamp)
            for key,value in dict(lidar=points,pose=pose.transform_matrix,ground_mask=ground,
                                  lidar_id=lidar_id,lidar_dt=lidar_dt).items():
                group.create_dataset(key,data=value.astype({"ground_mask":bool,"lidar_id":np.uint8}.get(key,np.float32)))
        for first,second in pairs:
            flow=compute_sceneflow(data,scene,(int(first),int(second)),instances)
            group=h5[first]
            if archive is None:mask=np.ones(len(group["lidar"]),dtype=bool)
            else:
              with archive.open(names[first]) as stream:
                mask=pd.read_feather(stream).to_numpy().astype(bool)
            assert mask.size==len(group["lidar"])
            for key,value,dtype in (
                ("flow",flow["flow_0_1"],np.float32),("flow_is_valid",flow["valid_0"],bool),
                ("flow_category_indices",flow["classes_0"],np.uint8),("flow_instance_id",flow["instances"],np.int16),
                ("ego_motion",flow["ego_motion"].transform_matrix,np.float32),("eval_mask",mask,bool),
            ):
                group.create_dataset(key,data=np.asarray(value,dtype=dtype))
            check_frame(h5,first)
    temp.replace(output)



from contextlib import nullcontext
data=ROOT/'raw'
dest=ROOT/'data'
dest.mkdir(exist_ok=True,parents=True)
for scene in sorted(set(x['scene'] for x in rows)):
    train=any(x['split']=='train' and x['scene']==scene for x in rows)
    PREFIX='datasets/av2/sensor/'+('train/' if train else 'val/')
    out=dest/(scene+'.h5')
    if out.is_file():
        import h5py
        from coordinates import check_frame
        with h5py.File(out) as cached:
            for row in rows:
                if row['scene']==scene:
                    check_frame(cached,row['a'])
                    assert row['b'] in cached
        continue
    maskfile=ROOT/'val-masks.zip'
    if not train:
        download_masks(maskfile)
        if hashlib.sha256(maskfile.read_bytes()).hexdigest()!='ad1aaaa1d501a91c0752e4c93d2ca8bbcf021863632e465a126a97f86a27eb95':
            raise ValueError('AV2 val-masks.zip hash differs from the verified release')
    with (nullcontext() if train else ZipFile(maskfile)) as z:
        names={} if train else {Path(n).stem:n for n in z.namelist() if n.startswith(scene+'/') and n.endswith('.feather')}
        _,pairs,_=acquire(scene,data,names)
        if not train:assert all(a in names for a,b in pairs)
        if not opt.download_only:build_h5(scene,data,out,pairs,z,names)
        print(scene,len(pairs),'downloaded' if opt.download_only else 'ready',flush=True)
