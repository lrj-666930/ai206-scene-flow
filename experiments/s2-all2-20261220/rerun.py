import shutil,sys,os,json,subprocess
from pathlib import Path
src=Path(__file__).resolve().parent
here=src
src=here.parent/'l6-speed6-20261220'
data=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
shutil.copytree(src/'refit',out/'refit')
for f in ['E_mlp.pkl']:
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
 base.prepare_dt(base.load_pair(r),out)
f.write_text(json.dumps(a))
shutil.copytree(out/'refit/code',out/'speed6/code')
shutil.copy(here/'s2_base.py',out/'speed6/code/accelerated.py')
for folder,name in [('Oracle_S2','oracle_s2'),('LocalP12','localp12'),('LocalRelax','localrelax')]:
 subprocess.run([sys.executable,'-Bu',str(here/folder/(name+'.py'))],check=True)
