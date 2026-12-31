"""Check and run the same offline entry shipped in the ZIP."""
from pathlib import Path
import hashlib, subprocess, sys, tempfile, zipfile
z=Path(__file__).resolve().parent.with_suffix('.zip')
if hashlib.sha256(z.read_bytes()).hexdigest()!='957c03f66ddbe465d6699d7186f22f643db582fb46fd577422732e2834527acd':raise SystemExit("Unexpected ZIP checksum")
with tempfile.TemporaryDirectory() as t:
 with zipfile.ZipFile(z) as file:file.extractall(t)
 root=Path(t)/"DynamicNSF"
 subprocess.run([sys.executable,"-I",str(root/"verify_all.py")],check=True)
 for name in ("DynamicNSF_table7.csv","DynamicNSF_table8.csv","DynamicNSF_table32.csv","DynamicNSF_table32a.csv"):
  Path(name).write_bytes((root/name).read_bytes())
