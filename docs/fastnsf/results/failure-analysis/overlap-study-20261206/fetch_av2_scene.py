"""Fetch the fixed public AV2 scene via verified ZIP byte ranges.
Adapted from the team's fetch_scene.py, inspected on GitHub.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests, re, zipfile, os, sys, shutil, json, time

root=Path(sys.argv[1]); target=root/'data'/'source'; target.mkdir(parents=True,exist_ok=True)
scene='25e5c600-36fe-3245-9cc0-40ef91620c22'
rev='e16957f1b6093c912c7f90844b8a023e419145ff'
def fetch(url,a,b=None):
    interval=f'-{a}' if b is None else f'{a}-{b}'
    r=requests.get(url,headers={'Range':'bytes='+interval},timeout=(10,60))
    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
    if r.status_code!=206 or not m: raise ValueError(f'HTTP {r.status_code}, invalid range')
    x,y,n=map(int,m.groups())
    if (x,y)!=((n-a,n-1) if b is None else (a,b)): raise ValueError('wrong byte range')
    if len(r.content)!=y-x+1: raise ValueError('short read')
    return x,n,r.content
for host in ['hf-mirror.com','huggingface.co']:
    url=f'https://{host}/kin-zhang/OpenSceneFlow/resolve/{rev}/demo-data-v2.zip'
    try:
        offset,length,tail=fetch(url,69632); print('source',host,'archive bytes',length,flush=True); break
    except Exception as e: print(host,type(e).__name__,str(e),flush=True)
else: raise SystemExit('No range endpoint reachable')
sparse=root/'data'/'ranges.zip'
with sparse.open('wb') as f: f.truncate(length); f.seek(offset); f.write(tail)
with zipfile.ZipFile(sparse) as z:
    files=sorted(z.infolist(),key=lambda i:i.header_offset)
    selected=[i for i in files if '/val/' in '/'+i.filename and Path(i.filename).name in {scene+'.h5','index_total.pkl','index_eval.pkl'}]
    print([(i.filename,i.file_size,i.compress_size) for i in selected],flush=True)
    assert len(selected)==3
    ranges=[]
    for i in selected:
        j=files.index(i); end=min(files[j+1].header_offset if j+1<len(files) else offset,offset)
        ranges += [(a,min(a+4*1024**2,end)-1) for a in range(i.header_offset,end,4*1024**2)]
fd=os.open(sparse,os.O_WRONLY)
def save(bounds):
    for retry in range(4):
        try:
            a,n,data=fetch(url,*bounds); assert n==length
            assert os.pwrite(fd,data,a)==len(data)
            return len(data)
        except Exception:
            if retry==3: raise
            time.sleep(retry+1)
try:
    with ThreadPoolExecutor(max_workers=8) as pool:
        for k,f in enumerate(as_completed([pool.submit(save,b) for b in ranges]),1):
            f.result()
            if k%10==0 or k==len(ranges): print('ranges',k,'/',len(ranges),flush=True)
finally: os.close(fd)
with zipfile.ZipFile(sparse) as z:
    for i in selected:
        dest=target/Path(i.filename).name
        with z.open(i) as src,dest.open('wb') as out: shutil.copyfileobj(src,out,1024**2)
        print('CRC checked',dest,flush=True)
(target/'provenance.json').write_text(json.dumps({'revision':rev,'url':url,'members':[{'name':i.filename,'crc32':hex(i.CRC),'bytes':i.file_size} for i in selected]},indent=2))
