from pathlib import Path
import sys,shutil,subprocess,os,csv
here=Path(__file__).resolve().parent
data=Path(sys.argv[1]).resolve()
root=Path(sys.argv[2]).resolve()
root.mkdir(parents=True,exist_ok=False)
src=root/'driver'
d=root/'final3'
(d/'manifests').mkdir(parents=True)
shutil.copyfile(here/'pairs.csv',d/'manifests/pairs.csv')
for r in csv.DictReader((here/'pairs.csv').open()):
 f=d/r['path']
 f.parent.mkdir(exist_ok=True)
 if not f.exists():f.symlink_to(data/f.name)
 assert f.is_file(),f
prev=here.parent/'l6-speed6-20261220'
shutil.copytree(prev/'refit/code',src/'speed6/code')
shutil.copy(here.parent/'s2-all2-20261220/s2_base.py',src/'speed6/code/accelerated.py')
shutil.copy(prev/'E_mlp.pkl',src)
(d/'cache').mkdir()
for script in ['arch.py','archprof.py']:
 (src/script).write_text((here/script).read_text().replace('/root/final3cache','cache'))
 subprocess.run([sys.executable,'-Bu',script],cwd=src,check=True)