import shutil,sys,os,json,subprocess
from pathlib import Path
src=Path(__file__).resolve().parent
data=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
shutil.copytree(src/'refit',out/'refit')
for f in ['original','E_mlp.pkl','speed6.py','verify.py']:
 if (src/f).is_dir():shutil.copytree(src/f,out/f)
 else:shutil.copy(src/f,out/f)
os.chdir(out)
sys.path.insert(0,str(out/'refit/code'))
import baseline_adaptive as base
import torch
torch.set_num_threads(4)
f=Path('refit/setup.json')
a=json.loads(f.read_text())
for r in a['test']:
 r['path']=str(data/(r['scene']+'.h5'))
 assert Path(r['path']).exists(),r['path']
 torch.set_float32_matmul_precision('highest')
 base.prepare_dt(base.load_pair(r),out)
f.write_text(json.dumps(a))
for cmd in ['speed6.py','verify.py']:subprocess.run([sys.executable,'-Bu',cmd],check=True)
