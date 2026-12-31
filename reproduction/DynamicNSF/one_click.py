"""Check and run the same offline entry shipped in the ZIP."""
from pathlib import Path
import shutil, hashlib, subprocess, sys, tempfile, zipfile
z=Path(__file__).resolve().parent.with_suffix('.zip')
if hashlib.sha256(z.read_bytes()).hexdigest()!='aa13750762a0890b5f9e3d7f232c2e34e2ce9a874651247a590b7bfef482fe0a':raise SystemExit("Unexpected ZIP checksum")
with tempfile.TemporaryDirectory() as t:
 with zipfile.ZipFile(z) as file:file.extractall(t)
 root=Path(t)/"DynamicNSF"
 subprocess.run([sys.executable,"-I",str(root/"verify_all.py")],check=True)
 for name in ("DynamicNSF_table7.csv","DynamicNSF_table8.csv","DynamicNSF_table32.csv","DynamicNSF_table32a.csv"):
  Path(name).write_bytes((root/name).read_bytes())

 shutil.copytree(root/"paper_results",Path("paper_results"),dirs_exist_ok=True)
