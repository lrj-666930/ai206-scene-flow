"""Rebuild DynamicNSF Table 32 from archived per-run metrics. Python 3.12."""
import csv
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE if (HERE / "runs.csv").exists() else HERE.parents[1] / "experiments/fastnsf-96x6"


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Please install Python 3.12.")
    subprocess.run([sys.executable, "-I", str(DATA / "verify.py")], check=True)
    runs = read("runs.csv")
    pairs = read("pairs.csv")
    keys = {(p["key"], seed) for p in pairs for seed in p["seeds"].split("|")}
    if len(keys) != 60 or len({p["scene"] for p in pairs}) != 3:
        raise ValueError("Unexpected scene or seed manifest")
    result = []
    for tag, label in [("A", "FastNSF"), ("96x6", "DynamicNSF")]:
        rows = [r for r in runs if r["name"] == tag]
        dynamic = [r for r in rows if int(r["dynamic_points"]) > 0]
        if len(rows) != 60 or {(r["key"], r["seed"]) for r in rows} != keys or len(dynamic) != 44:
            raise ValueError("Unexpected evaluation coverage")
        def mean(column, subset=rows):
            return statistics.mean(float(r[column]) for r in subset)
        p95 = statistics.quantiles([float(r["total_seconds"]) for r in rows],
                                   n=100, method="inclusive")[94]
        metrics = [mean("epe_dynamic", dynamic), mean("epe_static"), mean("epe_all"),
                   mean("total_seconds"), p95, mean("steps")]
        result.append([label] + [f"{v:.4f}" for v in metrics[:5]] + [f"{metrics[5]:.1f}"])
    header = ["method", "dynamic_m", "static_m", "overall_m", "mean_s", "p95_s", "steps"]
    output = HERE / "DynamicNSF_table32.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows([header] + result)
    print("\nTable 32 | Archived timings, not a new GPU benchmark")
    for row in [header] + result:
        print(" ".join(v.rjust(12) for v in row))
    delta = 100 * (1 - float(result[1][1]) / float(result[0][1]))
    print(f"PASS | Dynamic EPE reduction (displayed values): {delta:.2f}%")
    print(output)


if __name__ == "__main__":
    main()
