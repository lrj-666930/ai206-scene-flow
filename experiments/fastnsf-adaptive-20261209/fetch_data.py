import urllib.request,json,zipfile,threading,time,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args()
r=args.root;r.mkdir(parents=True,exist_ok=True)
u='https://huggingface.co/kin-zhang/OpenSceneFlow/resolve/e16957f1b6093c912c7f90844b8a023e419145ff/demo-data-v2.zip'
with urllib.request.urlopen(urllib.request.Request(u,headers={'Range':'bytes=-69632'}),timeout=60) as res:
 assert res.status==206
 n=int(res.headers['Content-Range'].split('/')[-1]);tail=res.read()
p=r/'ranges.zip'
with p.open('wb') as f:f.truncate(n);f.seek(n-len(tail));f.write(tail)
with zipfile.ZipFile(p) as z:
 infos=sorted(z.infolist(),key=lambda i:i.header_offset)
 rows=[dict(name=i.filename,size=i.file_size,compressed=i.compress_size) for i in infos if i.filename.endswith('.h5')]
 print(json.dumps(rows),flush=True)
 (r/'inventory.json').write_text(json.dumps(rows,indent=2))
 selected=[]
 for split in ['train','val']:
  candidates=[i for i in infos if i.filename.endswith('.h5') and '/'+split+'/' in '/'+i.filename]
  candidates.sort(key=lambda i:('25e5c600' not in i.filename,i.file_size))
  selected+=candidates[:3]
 jobs=[]
 for i in selected:
  j=infos.index(i);end=infos[j+1].header_offset if j+1<len(infos) else z.start_dir
  jobs.extend((a,min(a+4*1024**2,end)-1) for a in range(i.header_offset,end,4*1024**2))
lock=threading.Lock()
def fetch(pair):
 a,b=pair
 for k in range(5):
  try:
   req=urllib.request.Request(u,headers={'Range':f'bytes={a}-{b}'})
   with urllib.request.urlopen(req,timeout=60) as res:
    assert res.status==206 and res.headers['Content-Range']==f'bytes {a}-{b}/{n}'
    data=res.read();assert len(data)==b-a+1
   with lock:
    with p.open('r+b') as f:f.seek(a);f.write(data)
   return
  except Exception:
   if k==4:raise
   time.sleep(k+1)
with ThreadPoolExecutor(max_workers=6) as pool:
 for j,f in enumerate(as_completed([pool.submit(fetch,x) for x in jobs]),1):
  f.result()
  if j%10==0 or j==len(jobs):print('ranges',j,'/',len(jobs),flush=True)
with zipfile.ZipFile(p) as z:
 for i in selected:
  with z.open(i) as src,(r/Path(i.filename).name).open('wb') as out:shutil.copyfileobj(src,out)
  print('CRC verified',i.filename,flush=True)
