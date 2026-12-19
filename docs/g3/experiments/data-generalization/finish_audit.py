"""Run once with the cloned environment; writes only a new audit directory."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import traceback
from collections import Counter

root = Path("/root/autodl-tmp")
out = Path(tempfile.mkdtemp(prefix="g3-audit.", dir=root))
report = {"output": str(out)}
results = root/"fastnsf_adaptive/results"
issues, ends = [], Counter()
for folder in sorted((results/"runs").glob("*_trajectory")):
    try:
        with (folder/"trace.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8-sig"))
        last = int(rows[-1]["step"])
        ends[f"{last}/{metrics.get('steps')}"] += 1
        assert last == int(metrics["steps"]) == 500
        for name in ("decisions.json", "prediction.npz", "objects.csv"):
            assert (folder/name).is_file(), name
    except Exception as error:
        issues.append({"directory": str(folder), "error": repr(error)})
report["trajectory_end_steps"] = dict(ends)
report["trajectory_issues"] = issues
scenes = ["c865c156-0f26-411c-a16c-be985333f675",
          "e0ea281b-6956-3605-b720-71b54ec87d25",
          "e72ef05c-8b94-3885-a34f-fff3b2b954b4"]
report["earlier_cross_scene_ids_need_g3_manifest_confirmation"] = scenes
report["h5_files"] = [str(p) for p in root.rglob("*.h5")
                      if "/env/" not in str(p)]
report["git_directories"] = [str(Path(base)/".git") for base,dirs,_ in os.walk(root)
                             if ".git" in dirs]
(out/"audit.json").write_text(json.dumps(report, indent=2))
try:
    source = root/"fastnsf_adaptive/code/adaptive.py"
    spec = importlib.util.spec_from_file_location("audit_adaptive", source)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    split = json.loads((root/"fastnsf_graph_controls_20261213/code/split_original.json").read_text())
    row = next(dict(r) for r in split if r["split"] == "val")
    row["path"] = root/"fastnsf_adaptive/data"/(row["scene"]+".h5")
    context = base.load_pair(row)
    # Cached DT is read if present; any cache copy or new DT stays in the audit directory.
    import shutil
    (out/"dt_cache").mkdir()
    cached = results/"dt_cache"/(row["key"]+".pt")
    if cached.is_file():
        shutil.copyfile(cached, out/"dt_cache"/cached.name)
    base.prepare_dt(context, out)
    metrics, decisions, trace = base.run(
        context, "trajectory", 42069, out, cap=500, profile=True)
    report["smoke_metrics"] = metrics
    report["smoke_pass"] = metrics["steps"] == 500 and bool(trace)
except Exception:
    report["smoke_pass"] = False
    report["smoke_error"] = traceback.format_exc()
(out/"audit.json").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=2, default=str))
