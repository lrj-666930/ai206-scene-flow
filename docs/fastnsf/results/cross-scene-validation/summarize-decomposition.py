import csv
from collections import defaultdict
from pathlib import Path

path = Path(__file__).with_name("decomposition.csv")
with path.open() as stream:
    rows = list(csv.DictReader(stream))
fields = ("n","s10","s50","motion10","motion50","motion_gt")
total = sum(int(r["n"]) for r in rows)

def summarize(keys, subset=rows):
    groups = defaultdict(list)
    for row in subset:
        groups[tuple(row[k] for k in keys)].append(row)
    results = []
    for name, group in groups.items():
        n,a,b,m10,m50,gt = [sum(float(r[k]) for r in group) for k in fields]
        results.append(((b-a)/total, name, int(n), n/total,
                        *([v/n for v in (a,b,m10,m50,gt)] if n else [None]*5)))
    return sorted(results,reverse=True)

for keys in ((),("category",),("scene_id",),("scene_id","category")):
    print(keys)
    for result in summarize(keys):
        print(result)
pair_keys=("scene_id","timestamp0","timestamp1")
top=summarize(pair_keys)
print("top")
for result in top[:5]:
    print(result)
print("breakdown")
for result in top[:2]:
    print(result[1])
    for detail in summarize(("category",), [r for r in rows if tuple(r[k] for k in pair_keys)==result[1]]):
        print(detail)
for field in ("s10","s50"):
    print("FD frame mean",sum(float(r[field])/int(r["n"]) for r in rows if r["category"]=="FD")/15)
