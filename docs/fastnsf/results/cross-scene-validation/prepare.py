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
                    "--max-time", "240", "-C", "-", "-o", str(temp), url], check=True)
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
    with ThreadPoolExecutor(max_workers=32) as pool:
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


def main():
    assert not (ROOT/"manifest.csv").exists(), "Selection is already frozen"
    data=ROOT/"raw/sensor/val"
    val=ROOT/"data/val"
    val.mkdir(parents=True,exist_ok=True)
    masks=ROOT/"masks/val-masks.zip"
    download(MASK,masks)
    official=sorted({x.rstrip("/").split("/")[-1] for x in s3_list(PREFIX,delimiter="/")})
    assert len(official)==150 and EXCLUDE.issubset(official),len(official)
    (ROOT/"official-val-list.json").write_text(json.dumps(official,indent=2)+"\n")
    with ZipFile(masks) as archive:
        names={}
        for name in archive.namelist():
            path=Path(name)
            if path.suffix==".feather":
                names.setdefault(path.parent.name,{})[path.stem]=name
        pool=sorted(scene for scene in set(official)-EXCLUDE if len(names.get(scene,{}))>=5)
        random.Random(SEED).shuffle(pool)
        print("First candidates:",pool[:3],flush=True)
        if "--download-only" in sys.argv[2:]:
            with ThreadPoolExecutor(max_workers=3) as pool_executor:
                list(pool_executor.map(lambda scene:acquire(scene,data,names[scene]),pool[:3]))
            return
        from src.dataset import HDF5Dataset
        audit, total, selected = [], [], []
        for scene in pool:
            print("Acquiring",scene,flush=True)
            objects,pairs,timeline=acquire(scene,data,names[scene])
            output=val/f"{scene}.h5"
            if not output.exists():
                build_h5(scene,data,output,pairs,archive,names[scene])
            frames,valid=eligible(scene,output,pairs)
            audit.append(dict(scene_id=scene,downloaded_objects=objects,h5_frames=len(frames),official_sweeps=len(timeline),fd_eligible_pairs=len(valid)))
            if len(valid)<5:
                continue
            total.extend([[scene,timestamp] for timestamp in frames])
            selected.extend(valid[i*(len(valid)-1)//4] for i in range(5))
            if len(selected)==15:
                break
    assert len(selected)==15
    selected.sort(key=lambda row:(row["scene_id"],int(row["timestamp0"])))
    total.sort(key=lambda item:(item[0],int(item[1])))
    for file,rows in (("index_total.pkl",total),("index_eval.pkl",[[r["scene_id"],r["timestamp0"]] for r in selected])):
        with (val/file).open("wb") as stream:
            pickle.dump(rows,stream,protocol=4)
    loader=HDF5Dataset(str(val),n_frames=2,eval=True,leaderboard_version=1)
    assert len(loader)==15
    for index,row in enumerate(selected):
        item=loader[index]
        _,pos=loader.valid_index(index)
        assert item["scene_id"]==row["scene_id"] and str(item["timestamp"])==row["timestamp0"]
        assert tuple(loader.data_index[pos+1])==(row["scene_id"],row["timestamp1"])
        assert item["flow"].shape==item["pc0"].shape and len(item["eval_mask"])==len(item["pc0"])
    for name,fields in (("manifest.csv",("scene_id","timestamp0","timestamp1")),
                        ("selection-audit.csv",("scene_id","timestamp0","timestamp1","fd_points"))):
        with (ROOT/name).open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fields,extrasaction="ignore",lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected)
    settings=dict(seed=SEED,excluded=sorted(EXCLUDE),official_source=f"{HOST}/{PREFIX}",official_mask=MASK,
                  rank_rule="Seeded shuffle of sorted official val IDs with >=5 published masks; take first three with >=5 FD candidates",
                  pair_rule="Among sorted eligible sources, choose floor(j*(N-1)/4), j=0..4; targets are adjacent sweeps",
                  candidates_checked=audit,fd_counts_per_scene=dict(Counter(r["scene_id"] for r in selected)))
    (ROOT/"selection.json").write_text(json.dumps(settings,indent=2)+"\n")
    with (ROOT/"frozen.sha256").open("x") as hashes:
        for path in [ROOT/"manifest.csv",ROOT/"selection-audit.csv",ROOT/"selection.json",masks,*sorted(val.glob("*"))]:
            subprocess.run(["sha256sum",str(path.relative_to(ROOT))],cwd=str(ROOT),stdout=hashes,check=True)
    print((ROOT/"manifest.csv").read_text(),flush=True)


if __name__=="__main__":
    main()
