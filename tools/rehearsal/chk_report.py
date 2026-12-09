"""Summary of the check results (probs, stress, zipdiff) of one rebuilt ZIP; the arithmetic of track2/local_chk_report.py."""
import json, sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1]); res = {}
pr = json.loads((d / "probs.json").read_text())
runs = pr["runs"]
def pair(a, b):
    out = {}
    for mode in a["modes"]:
        ra, rb = a["modes"][mode], b["modes"][mode]
        assert ra["rows"] == rb["rows"]
        pa, pb = np.array(ra["P"]), np.array(rb["P"]); dd = np.abs(pa - pb)
        out[mode] = dict(windows=len(pa), decisions_differ=int((pa.argmax(1) != pb.argmax(1)).sum()), mean_abs_dp=float(dd.mean()), max_abs_dp=float(dd.max()),
                         in_sample_accuracy=[ra["in_sample_accuracy"], rb["in_sample_accuracy"]])
    return out
res["probs"] = dict(gpu=pr["gpu"], torch=pr["torch"], zips=[r["zip"] for r in runs], sha256={r["zip"]: r["sha256"] for r in runs}, rebuilt_vs_shipped=pair(runs[0], runs[1]))
if len(runs) > 2:
    res["probs"]["shipped_vs_shipped_again"] = pair(runs[0], runs[2])
if (d / "stress.json").exists():
    st = json.loads((d / "stress.json").read_text()); rows = next(iter(st.values()))
    bad = sorted(n for n, r in rows.items() if not (r.get("ok") and r.get("valid")))
    res["stress"] = dict(cases=len(rows), passed=len(rows) - len(bad), failed=bad, min_agree=min(r.get("agree", 0) for r in rows.values()))
if (d / "zipdiff.json").exists():
    zd = json.loads((d / "zipdiff.json").read_text())
    res["zipdiff"] = dict(sha256=zd["sha256"], bytes=zd["bytes"], members=zd["members"],
                          arrays=dict(total=zd["arrays"]["in_a"], equal=zd["arrays"]["equal"], differ=len(zd["arrays"]["differ"]), only_in_one=zd["arrays"]["only_in_one"],
                                      by_prefix_equal_differ=zd["arrays"]["by_prefix_equal_differ"],
                                      largest_relative_difference=max([v.get("max_rel_to_rms", 0.0) for v in zd["arrays"]["differ"].values()] or [0.0])),
                          networks={n: dict(file_equal=v["file_equal"], tensors=v["tensors"], tensors_equal=v["tensors_equal"], largest_abs_difference=v["largest_abs_difference"]) for n, v in zd["networks"].items()},
                          config_leaves_that_differ=zd["config"]["leaves_that_differ"], submission_py_equal=zd["submission"]["equal"])
print(json.dumps(res, indent=1))
