import os,sys,json,numpy as np
from pathlib import Path
M=1048576
ids={0:'00a6ffc1',6:'76038978',4:'4f363f6a',5:'63f32613',3:'3ea6b5a0',7:'86519a39',9:'a88da814',13:'ec02cf7e'}
def save(p,b):
 p.parent.mkdir(exist_ok=True,parents=True)
 if p.exists():assert p.read_bytes()==b
 else:
  tmp=p.with_suffix(p.suffix+'.partial')
  tmp.write_bytes(b);tmp.replace(p)
def scan(path):
 f=os.open(path,os.O_RDONLY)
 size=os.fstat(f).st_size
 def read(a,n):return os.pread(f,n,a)
 def header(a):
  b=read(a,2048)
  if not b[:512].strip(b'\0'):return '',0,0,0
  pax=b''
  if b[156:157]==b'x':
   n=int(b[124:136].strip(b'\0 '),8)
   pax=b[512:512+n];a+=1024;b=b[1024:]
  assert sum(b[:148])+256+sum(b[156:512])==int(b[148:156].strip(b'\0 '),8)
  n=int(b[124:136].strip(b'\0 '),8)
  return (pax.split(b' path=')[1].splitlines()[0] if b' path=' in pax else b[:100].split(b'\0')[0]).decode(),a+512,n,a+512+(n+511)//512*512
 def arrow(a,n):
  return read(a,6)==b'ARROW1' and read(a+n-6,6)==b'ARROW1'
 low=0;high=size
 while high-low>4*M:
  mid=((low+high)//1024)*512
  block=read(mid,2*M);j=block.find(b'sensor/val/')
  assert j>=0
  if block[j:j+55].split(b'/')[2].decode()>=target:high=mid
  else:low=mid
 a=low
 if low:
  buf=read(low,3*M)
  j=next(m.start() for m in re.finditer(b'sensor/val/',buf) if m.start()%512==0)
  a+=j
  while target not in header(a)[0]:a=header(a)[3]
 count=0
 try:
  while a<size:
   name,_,_,nxt=header(a)
   if not name:break
   s=name.split('/')[2];start=a;city='?';lanes=inter=0;ann=pose=ground=sim=0
   assert s==target
   root=Path('test_raw')/s
   while '/sensors/cameras/' not in name:
    name,o,n,a=header(a)
    if n and '/cameras/' not in name:
     rel=Path(name).relative_to('sensor/val/'+s)
     assert '..' not in rel.parts
     save(root/rel,read(o,n))
    if name.endswith('/annotations.feather'):ann=n if arrow(o,n) else 0
    if name.endswith('/city_SE3_egovehicle.feather'):pose=n if arrow(o,n) else 0
    if 'ground_height' in name:
     ground=read(o,6)==b'\x93NUMPY';city=name.split('____')[-1][:3]
    if 'Sim2' in name:sim=bool(json.loads(read(o,n)))
    if 'log_map_archive' in name:
     m=json.loads(read(o,n));ls=m['lane_segments'];lanes=len(ls);inter=sum(x['is_intersection'] for x in ls.values())
   lo=a;hi=min(start+1600*M,size)
   while hi-lo>3*M:
    mid=((lo+hi)//1024)*512
    block=read(mid,2*M)
    j=block.find(b'sensor/')
    if j<0:raise ValueError('probe')
    if s.encode() in block[j:j+55] and b'/cameras/' in block[j:j+90]:
     lo=mid+j//512*512
     if block[lo-mid:lo-mid+7]!=b'sensor/':
      j=block.find(b'sensor/',j+7)
      assert j>=0 and j%512==0;lo=mid+j
    else:hi=mid
   a=lo;ts=[];bad=0;offsets=[]
   while a<size:
    name,o,n,b=header(a)
    if s not in name:break
    if '/lidar/' in name and n:
     offsets.append((o,n));ts.append(int(name.split('/')[-1].split('.')[0]))
     if read(o,6)!=b'ARROW1':bad+=1
    a=b
   assert ts and a>start
   pairs=sum(90000000<y-x<110000000 for x,y in zip(ts,ts[1:]))
   assert ann and pose and ground and sim and lanes and not bad and pairs==len(ts)-1
   chosen=[]
   for x in rows:
    if x['scene']!=s:continue
    j=ts.index(int(x['a']))
    assert ts[j+1]==int(x['b'])
    for i in [j,j+1]:
     o,n=offsets[i];assert arrow(o,n)
     save(root/'sensors/lidar'/f'{ts[i]}.feather',read(o,n))
    chosen.append([str(ts[j]),str(ts[j+1])])
   save(root/'pairs.json',json.dumps(chosen).encode())
   print(s,len(ts),len(chosen),flush=True)
   return
 finally:os.close(f)

import re
rows=json.loads(Path('repo/experiments/g3-heldout-av2-20261216/pairs.json').read_text())
for target in sorted({x['scene'] for x in rows}):
 v=int(target.startswith('9'))
 if not (Path('test_raw')/target/'pairs.json').exists():scan(f'/root/autodl-pub/argoverse2.0-sensor/val-{v:03}.tar')
