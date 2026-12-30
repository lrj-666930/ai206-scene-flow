import subprocess,sys,json,csv
from pathlib import Path
p=Path(__file__).resolve().parent
root=Path('runtime').resolve()
out=root/'raw_training'
out.mkdir(parents=True,exist_ok=False)
rows=list(csv.DictReader((p/'training.csv').open()))
for r in rows:
 r['path']=str(root/'data'/(r['scene']+'.h5'))
 assert Path(r['path']).is_file()
(out/'split.json').write_text(json.dumps(rows))
for stage in ('trajectories','train'):
 subprocess.run([sys.executable,'-u',str(p/'gpu/trajectory.py'),'--stage',stage,'--data',str(root/'data'),'--out',str(out)],check=True)
