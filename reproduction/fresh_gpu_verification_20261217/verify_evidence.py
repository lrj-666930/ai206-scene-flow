"""Integrity/count checks only: no model execution and no GT rescore."""
from pathlib import Path
import json,csv,hashlib
B=Path(__file__).resolve().parent
manifest=json.loads((B/'file_sha256.json').read_text(encoding='utf-8'))
for name,digest in manifest.items():
 assert hashlib.sha256((B/name).read_bytes()).hexdigest()==digest,name
for folder,count in [('main_gpu',620),('heldout_gpu',180),('budget_gpu',744)]:
 with (B/folder/'per_run.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==len({r['run_id'] for r in rows})==count,(folder,len(rows))
 audit=json.loads((B/folder/('audit.json' if folder=='heldout_gpu' else 'prediction_audit.json')).read_text())
 assert audit.get('runs',audit.get('predictions'))==count
 if folder!='heldout_gpu':assert audit['status']=='passed' and audit['all_finite']
print('PASS: committed file hashes and 1544 complete formal measurement records.')
print('This is file/record verification, not GPU execution or GT metric recomputation.')
