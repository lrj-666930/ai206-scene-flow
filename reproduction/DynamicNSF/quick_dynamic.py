"""Check one development pair with moving points, without changing the release."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent / "source"
KEY = "42f92807_315976323859894000"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(rows, method, count, error):
    expected = {(arm, seed) for arm in ("A", "96x6") for seed in ("42069", "42070")}
    if len(rows) != 4 or {(r[method], r["seed"]) for r in rows} != expected:
        raise ValueError("Expected both methods and both seeds")
    for r in rows:
        if r["key"] != KEY or int(r[count]) != 4505 or not math.isfinite(float(r[error])):
            raise ValueError("Check pair, dynamic mask and EPE: " + str(r))
    for arm in ("A", "96x6"):
        mean = sum(float(r[error]) for r in rows if r[method] == arm) / 2
        print(arm, "dynamic EPE (m)", round(mean, 6), flush=True)


def run(exe, cwd, *args):
    subprocess.run([exe, "-Bu", *args], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="offline archive check only")
    args = parser.parse_args()
    run(sys.executable, SOURCE, "reproduce.py", "verify")
    pair, = [r for r in read(SOURCE / "pairs.csv") if r["key"] == KEY]
    print("Archive:", KEY, "4505 moving points", flush=True)
    check([r for r in read(SOURCE / "reference/pairs.csv") if r["key"] == KEY],
          "arm", "moving", "dynamic")
    if args.check:
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Use the BF16 CUDA environment from setup.sh")
    data = Path(os.environ.get("DATA_PY", SOURCE / ".data/bin/python")).absolute()
    if not data.is_file():
        raise SystemExit("Run setup.sh in source first")
    runtime = SOURCE / "runtime"
    # A quick run gets a new result directory but shares the main DT cache.
    cache = Path(os.environ.get("DYNAMICNSF_DT_CACHE", runtime / "dt_cache"))
    os.environ["DYNAMICNSF_DT_CACHE"] = str(cache.expanduser().resolve())
    runtime.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="dynamic-", dir=runtime))
    print("Run directory:", work, flush=True)
    # Only the isolated copy uses a one-row manifest. Keep original hashes intact.
    for line in (SOURCE / "SHA256SUMS").read_text().splitlines():
        name = line.split("  ", 1)[1]
        if name.endswith(".py") or name == "source/E_mlp.pkl":
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, work / name)
    with (work / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pair)
        writer.writeheader()
        writer.writerow(pair)
    run(data, work, "prepare.py", "pairs")
    run(sys.executable, work, "run_gpu_pair.py", "pairs")
    run(data, work, "score.py", "runtime", "pairs")
    results = work / "runtime/pairs"
    print("Fresh GPU:", results / "summary.csv")
    check(read(results / "runs.csv"), "name", "dynamic_points", "epe_dynamic")


if __name__ == "__main__":
    main()
