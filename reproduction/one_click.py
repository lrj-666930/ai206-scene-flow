"""Verify the distributed predictions using the original evaluation masks."""
import argparse, hashlib, subprocess, sys, zipfile, venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = 'FastNSF_reproduce.zip'
SHA = '528228fb44388e5579cb29c4a99f895f3c6943a4af8be7e956456915e088c409'
URL = 'https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-reproduce-20261213'


def run(*args):
    subprocess.run(list(map(str, args)), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path)
    ap.add_argument('--zip', type=Path, help='Local demo-data-v2.zip')
    ap.add_argument('--runtime', type=Path, default=HERE/'runtime')
    ap.add_argument('--current-env', action='store_true', help='Use preinstalled dependencies')
    ap.add_argument('--check-only', action='store_true', help='Only check the prediction archive')
    a = ap.parse_args()
    if sys.version_info[:2] != (3, 12) or not __debug__:
        sys.exit('Use Python 3.12 without -O.')
    paths = [HERE, HERE.parent, Path.cwd(), Path.home()/'Downloads']
    pkg = a.package or next((d/PACKAGE for d in paths if (d/PACKAGE).is_file()), None)
    if not pkg or not pkg.is_file():
        sys.exit(f'Download {PACKAGE} from {URL} and use --package PATH')
    with pkg.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != SHA:
            sys.exit('SHA-256 mismatch. Check your download.')
    rt = a.runtime.resolve()
    rt.mkdir(parents=True, exist_ok=True)
    folder = rt/'FastNSF'
    with zipfile.ZipFile(pkg) as z:
        for item in z.infolist():
            target = (rt/item.filename).resolve()
            if not target.is_relative_to(folder) or target.is_symlink():
                sys.exit('Unexpected path')
            if target.exists():
                if target.read_bytes() != z.read(item):
                    sys.exit(f'File changed: {target}. Use a new --runtime directory.')
            else:
                z.extract(item, rt)
    py = sys.executable
    if not a.current_env:
        env = HERE/'.venv'
        py = env/('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
        if not py.exists():
            venv.create(env, with_pip=True)
        run(py, '-m', 'pip', 'install', '-r', HERE/'requirements-cpu.txt')
    if not a.check_only:
        import json
        names = json.loads((folder/'input_hashes.json').read_text())
        if not all((folder/'data'/n).is_file() for n in names):
            run(py, folder/'prepare_data.py', *(['--zip', a.zip.resolve()] if a.zip else []))
    run(py, '-u', folder/'check_cpu.py', *(['--check-only'] if a.check_only else []))
    if not a.check_only:
        print('Results:', folder/'checked_metrics.csv')


if __name__ == '__main__':
    main()
