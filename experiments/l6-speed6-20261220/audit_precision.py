"""Audit the *archived* 46-pair order, without claiming GPU causality."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
def read(file):
    with (root / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

rows = read("speed6/runs.csv")
old = {r["key"]: float(r["epe_dynamic"]) for r in read("refit/runs.csv") if r["model"] == "L6_old"}
groups = {True: [], False: []}
previous = False
for start in range(0, len(rows), 12):
    block = rows[start:start+12]
    assert len(block)==12 and len({r["key"] for r in block})==1
    scores = {r["name"]: float(r["epe_dynamic"]) for r in block if r["mode"]=="adaptive"}
    groups[previous].append((scores["L6"], scores["S2"],old[block[0]["key"]]))
    previous = block[-1]["tf32"]=="True"
for flag, group in groups.items():
    print("previous TF32",flag,"pairs",len(group),"L6 changed",sum(a!=c for a,b,c in group),
          "L6 / S2 dynamic EPE",mean(a for a,b,c in group),mean(b for a,b,c in group))
