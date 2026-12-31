"""Check paper-level anchors and invoke archived record checks. No GPU required."""
import csv
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
G3 = ROOT / "docs/g3/experiments"


def table(path, *keys):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[k] for k in keys): r for r in rows}
    if not rows or len(result) != len(rows):
        raise ValueError(f"Empty or duplicate keys in {path}")
    return result


def check(label, values, expected, digits):
    actual = [round(float(x), digits) for x in values]
    if actual != expected:
        raise ValueError(f"{label}: {actual} vs {expected}")
    print("PASS", label, actual, flush=True)


def main():
    if not __debug__:
        raise SystemExit("Remove -O to enable archive checks")
    run = table(EXP / "fastnsf-graph-controls-20261213/results/comparison.csv", "组别")
    arms = ["A_CG", "G3", "B500_CG"]
    check("Fig16 dynamic", [run[m,]["动态EPE米"] for m in arms], [.4211, .2335, .2037], 4)
    held = table(EXP / "g3-heldout-av2-20261216/results/summary.csv", "model", "seed")
    check("Table10 FD", [held[m, "both"]["FD_m"] for m in arms], [.2744, .1695, .1504], 4)
    data = table(G3 / "data-generalization/d1/results/summary.csv", "model")
    check("6.3.2 G3/D1", [data["G3",]["EPE_m"], mean(float(data[f"D1-{i}",]["EPE_m"])
          for i in (42069, 42070, 42071))], [.05831, .06451], 5)
    reward = table(G3 / "reward-label-ablation/tables/summary.csv", "split", "model", "mode")
    check("6.3.2 Three-way", [reward["fresh", m, "C"]["tw_mean"] for m in
          ("Original-R0", "Original-R5", "D1-R0", "D1-R5")], [.09026, .08496, .09035, .09201], 5)
    refit = table(EXP / "l6-speed6-20261220/refit/summary.csv", "场景", "方法")
    check("Table11 dynamic", [refit[s, m]["动态EPE米"] for s in ("test", "heldout")
          for m in ("G3", "L4_old", "L6_old")], [.2204, .2047, .2038, .2201, .2395, .2092], 4)
    cg = table(EXP / "fastnsf-mlp-gpu-20261213/artifacts/comparison.csv", "model")
    check("Fig18 CUDA Graph", [cg[m,]["mean_seconds"] for m in ("M1", "G3")], [2.441, .929], 3)
    for script in (
        ROOT / "docs/fastnsf/results/cross-scene-validation/summarize-decomposition.py",
        EXP / "l6-speed6-20261220/verify.py",
        EXP / "s2-all2-20261220/verify.py",
        EXP / "fastnsf-96x6/verify.py",
    ):
        subprocess.run([sys.executable, "-B", str(script)], cwd=script.parent, check=True)
    print("PASS archive checks")


if __name__ == "__main__":
    main()
