"""Validate the first pair before allowing the remaining predictions."""
from pathlib import Path
import sys


path=Path(sys.argv[1])/"src/runner.py"
source=path.read_text()
before="            if sequence_index == int(os.environ['AI206_LIMIT']):\n"
assert source.count(before)==1
extra=(
    "            if sequence_index == 1:\n"
    "                import subprocess\n"
    "                out = Path(os.environ['AI206_SEQUENCE_DIR'])\n"
    "                subprocess.run([sys.executable, '-B', str(out.parent/'score.py'), "
    "str(out.parent), str(out), '1'], check=True)\n"
    "                from shutil import copyfile\n"
    "                copyfile(out/'per-pair.csv', out/'trial-per-pair.csv')\n"
    "                copyfile(out/'summary.csv', out/'trial-summary.csv')\n"
)
source=source.replace(before,extra+before)
compile(source,str(path),"exec")
path.write_text(source)
