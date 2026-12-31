"""Check and run the same offline entry shipped in the ZIP."""
from pathlib import Path
import shutil, hashlib, subprocess, sys, tempfile, zipfile
z=Path(__file__).resolve().parent.with_suffix('.zip')
if hashlib.sha256(z.read_bytes()).hexdigest()!='827d9532d50a25c5a710b40146920da95290cbf1be6832fea16c5163f95584f6':raise SystemExit("Unexpected ZIP checksum")
with tempfile.TemporaryDirectory() as t:
 with zipfile.ZipFile(z) as file:file.extractall(t)
 root=Path(t)/"DynamicNSF"
 subprocess.run([sys.executable,"-I",str(root/"verify_all.py")],check=True)
 for name in ("DynamicNSF_table7.csv","DynamicNSF_table8.csv","DynamicNSF_table32.csv","DynamicNSF_table32a.csv"):
  Path(name).write_bytes((root/name).read_bytes())

 shutil.copytree(root/"paper_results",Path("paper_results"),dirs_exist_ok=True)
