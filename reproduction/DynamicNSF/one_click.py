"""Check and run the same offline entry shipped in the ZIP."""
from pathlib import Path
import hashlib, subprocess, sys, tempfile, zipfile
z=Path(__file__).resolve().parent.with_suffix('.zip')
if hashlib.sha256(z.read_bytes()).hexdigest()!='d04096085460e543cdb48ff5bd0ee2903e55f6a056f17bbf9b27cd98ae8d4f0c':raise SystemExit("Unexpected ZIP checksum")
with tempfile.TemporaryDirectory() as t:
 with zipfile.ZipFile(z) as file:file.extractall(t)
 root=Path(t)/"DynamicNSF"
 subprocess.run([sys.executable,"-I",str(root/"reproduce.py"),"verify"],check=True)
 for name in ("DynamicNSF_table32.csv","DynamicNSF_table32a.csv"):
  Path(name).write_bytes((root/name).read_bytes())
