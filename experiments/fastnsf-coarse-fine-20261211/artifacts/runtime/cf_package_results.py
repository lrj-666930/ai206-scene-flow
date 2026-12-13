"""Archive only authorized experiment artifacts; exclude environments and DTs."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path('/root/autodl-tmp/fastnsf_coarse_fine_20261211')
OUT=ROOT/'results'
assert json.loads((ROOT/'progress.json').read_text())['state']=='measurements_complete'
assert (OUT/'case_manifest.json').exists(),'Complete posthoc coverage first'
delivery=ROOT/'delivery';delivery.mkdir(exist_ok=True)
entries=[]
for p in sorted(OUT.rglob('*')):
    rel=p.relative_to(OUT)
    if 'dt_cache' in rel.parts or '__pycache__' in rel.parts or not p.is_file():continue
    entries.append((p,'measurements/'+rel.as_posix()))
for p in sorted((ROOT/'code').rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts:
        entries.append((p,'measurement_code/'+p.relative_to(ROOT/'code').as_posix()))
for name in ['pipeline.log','progress.json','environment_packages.json','cf_pipeline_runtime.py','cf_additional_cases.py']:
    path=ROOT/name
    if path.exists():entries.append((path,'runtime/'+name))
selected=set()
for p in (OUT/'evaluate').glob('*/metrics.json'):
    r=json.loads(p.read_text())
    if r['seed']==42069 and r['repeat']==0 and r['budget']==1. and any(
            r['key'].endswith(t) for t in ['315966113460081000','315966107460266000']):
        selected.add(p.parent/'prediction.npz')
assert len(selected)==8,len(selected)
manifest=[]
full=delivery/'server_complete.zip'
meta=delivery/'analysis_inputs.zip'
with zipfile.ZipFile(full,'w',zipfile.ZIP_DEFLATED) as z,zipfile.ZipFile(meta,'w',zipfile.ZIP_DEFLATED) as m:
    for i,(p,arcname) in enumerate(entries):
        data=p.read_bytes()
        manifest.append(dict(path=arcname,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        compression=zipfile.ZIP_STORED if p.suffix in ['.npz','.zip'] else zipfile.ZIP_DEFLATED
        z.writestr(arcname,data,compress_type=compression)
        if p.suffix!='.npz' or p in selected:
            m.writestr(arcname,data,compress_type=compression)
        if i%1000==0:print('ARCHIVED_FILES',i,flush=True)
    metadata=dict(files=manifest,npz_count=sum(p.suffix=='.npz' for p,_ in entries),
        selected_vehicle_npz_count=len(selected),exclusions=['16GB frozen DT cache','conda environment','raw H5'],
        measurement_code_commit=json.loads((ROOT/'code/code_version.json').read_text())['commit'])
    for archive in [z,m]:archive.writestr('package_manifest.json',json.dumps(metadata,indent=2))
checksums={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [full,meta]}
(delivery/'checksums.json').write_text(json.dumps(checksums,indent=2))
print(json.dumps(dict(archives=checksums,files=len(entries),predictions=metadata['npz_count']),indent=2),flush=True)
