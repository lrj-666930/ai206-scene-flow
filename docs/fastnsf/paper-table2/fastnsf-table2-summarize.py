"""Extract and verify per-sample metrics printed by upstream FastNSF."""
import argparse
import ast
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean


def summarize(run, count):
    with (run / "test-manifest.csv").open(newline="") as stream:
        manifest = list(csv.DictReader(stream))[:count]
    console = (run / "console.log").read_text(errors="replace")
    if "Finish optimization!" not in console or "Traceback (most recent call last)" in console:
        raise ValueError("Author program did not finish cleanly")
    samples = re.findall(r"Working on sample: (.+?\.npz)\.\.\.", console)
    results = [
        ast.literal_eval(line) for line in console.splitlines()
        if line.startswith("{'loss':") and "'EPE3D':" in line
    ]
    if len(samples) != count or len(results) != count or len(manifest) != count:
        raise ValueError(f"Expected {count} results; got {len(samples)} IDs and {len(results)} scores")
    paper = dict(EPE3D=0.071, acc3d_strict=80.05, acc3d_relax=90.71, angle_error=0.289)
    rows = []
    for path, item, result in zip(samples, manifest, results):
        expected = item["sample_id"]
        if not path.endswith("/" + expected):
            raise ValueError(f"Sample identity mismatch: {path} vs {expected}")
        if not all(isinstance(result[key], (int, float)) and math.isfinite(result[key])
                   for key in (*paper, "time", "solver_time")):
            raise ValueError(f"Non-finite evaluation or timing: {path}")
        rows.append({**item, **result})
    wall = dict(line.split(maxsplit=1) for line in (run / "wall-time.txt").read_text().splitlines()
                if line.startswith(("real ", "user ", "sys ")))
    if "real" not in wall:
        raise ValueError("Missing process wall time")
    scores = {key: mean(row[key] for row in rows) for key in paper}
    for key in ("acc3d_strict", "acc3d_relax"):
        scores[key] *= 100
    summary = dict(
        scheduled=count, success=len(rows), failed=count - len(rows), scores=scores,
        comparison_to_table2=(
            {key: dict(paper=paper[key], measured=scores[key], delta=scores[key]-paper[key])
             for key in paper} if count == 212 else None
        ),
        mean_author_solver_timer_seconds=mean(row["time"] for row in rows),
        mean_author_solver_time_seconds=mean(row["solver_time"] for row in rows),
        process_wall_seconds=float(wall["real"]),
    )
    with (run / "per-sample.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, indent=2, allow_nan=False)
    with (run / "summary.json").open("x") as stream:
        stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("count", type=int, choices=(3, 212))
    args = parser.parse_args()
    summarize(args.run, args.count)
