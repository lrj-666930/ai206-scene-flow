"""One entry point for the portable source distribution."""
from pathlib import Path
import argparse,csv,hashlib,os,subprocess,sys,json,zipfile
P=Path(__file__).resolve().parent
os.chdir(P)
if not __debug__:raise SystemExit('Assertions required. Remove -O.')
def verify():
 for row in Path('SHA256SUMS').read_text().splitlines():
  digest,name=row.split('  ',1)
  if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
 splits=[]
 for g,count in [('training',32),('pairs',30),('validation10',100)]:
  rows=list(csv.DictReader(open(g+'.csv',encoding='utf-8-sig')))
  assert len(rows)==len({r['key'] for r in rows})==count
  scenes=set(r['scene'] for r in rows)
  assert all(not scenes.intersection(prev) for prev in splits)
  splits.append(scenes)
  print(g,len(scenes),'scenes',count,'pairs')
 with zipfile.ZipFile('training_traces.zip') as z:
  assert z.testzip() is None
  traces=[json.loads(z.read(n)) for n in z.namelist() if n.endswith('/metadata.json')]
  assert len(traces)==64 and {r['key'] for r in traces}=={r['key'] for r in csv.DictReader(open('training.csv'))}
 print('Package files and manifests OK',flush=True)
def run(*args,exe=sys.executable):
 print('>',exe,*args,flush=True)
 subprocess.run([exe,'-Bu',*args],check=True)
ap=argparse.ArgumentParser()
ap.add_argument('mode',nargs='?',default='verify',choices=['verify','refit','smoke','dev','val','all','scratch','score-dev','score-val'])
a=ap.parse_args()
verify()
run('one_click.py')
if a.mode=='verify':sys.exit()
if a.mode=='refit':
 run('train_mlp.py');sys.exit()
data=os.getenv('DATA_PY',str(P/'.data/bin/python'))
if a.mode.startswith('score-'):
 run('score.py','runtime','pairs' if a.mode=='score-dev' else 'validation10',exe=data);sys.exit()
import torch,FastGeodis,sklearn
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise SystemExit('NVIDIA CUDA GPU with BF16 required')
print(torch.__version__,torch.cuda.get_device_name())
model=[]
if a.mode=='scratch':
 run('prepare.py','training',exe=data)
 run('from_raw.py')
 model=['--model','runtime/raw_training/E_mlp.pkl']
extra=['--first'] if a.mode=='smoke' else []
for group in (['pairs','validation10'] if a.mode in ('all','scratch') else ['validation10'] if a.mode=='val' else ['pairs']):
 root='runtime/smoke' if extra else 'runtime'
 if (Path(root)/group).exists():raise FileExistsError('Move existing result folder first: '+root+'/'+group)
 run('prepare.py',group,*extra,exe=data)
 run('run_gpu_pair.py',group,*extra,*model)
 run('score.py',root,group,*extra,exe=data)
