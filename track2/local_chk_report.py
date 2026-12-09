"""Collector of track2/local_chk_modal.py: rebuilt-without-Modal against shipped, from the results on pnpl-track2-timing:/local-chk.

  .venv/bin/python -m track2.local_chk_report <rebuilt zip name without .zip> [--shipped pnpl-proteus-gated-v34b] [--out <json>]

Writes reports/track2/local-rebuild-checks.json (key = the rebuilt name) and prints the lines of the report: decisions that
differ on the 2,655 released windows in recording order and under the fixed permutation, mean and largest probability change,
the same for the shipped ZIP against itself (two runs in the same container: the floor), the stress test's cases, and which
members, arrays and networks are bit-identical. Needs numpy and the Modal client on PATH (to fetch the result files).
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/track2/local-rebuild-checks.json"


def fetch(src, cache):
    dst = cache / src.strip("/").replace("/", "__")
    if not dst.exists():
        r = subprocess.run([shutil.which("modal") or "modal", "volume", "get", "--force", "pnpl-track2-timing", src, str(dst)], capture_output=True, text=True)
        if r.returncode:
            return None
    return json.loads(dst.read_text())


def pair(a, b):
    """Two runs of the probs job: per delivery order, decisions that differ and the probability change."""
    out = {}
    for mode in a["modes"]:
        ra, rb = a["modes"][mode], b["modes"][mode]
        assert ra["rows"] == rb["rows"]
        pa, pb = np.array(ra["P"]), np.array(rb["P"])
        d = np.abs(pa - pb)
        out[mode] = dict(windows=len(pa), decisions_differ=int((pa.argmax(1) != pb.argmax(1)).sum()), mean_abs_dp=float(d.mean()), max_abs_dp=float(d.max()),
                         in_sample_accuracy=[ra["in_sample_accuracy"], rb["in_sample_accuracy"]])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rebuilt")
    ap.add_argument("--shipped", default="pnpl-proteus-gated-v34b")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    cache = Path(tempfile.mkdtemp(prefix="pnpl-local-chk-"))
    res = dict(rebuilt=a.rebuilt, shipped=a.shipped)
    pr = fetch(f"/local-chk/probs__{a.rebuilt}.json", cache)
    if pr:
        runs = pr["runs"]
        assert [r["zip"] for r in runs][:2] == [a.shipped, a.rebuilt] and all(r["zip"] == a.shipped for r in runs[2:])
        res["probs"] = dict(gpu=pr["gpu"], torch=pr["torch"], sha256={r["zip"]: r["sha256"] for r in runs}, rebuilt_vs_shipped=pair(runs[0], runs[1]))
        if len(runs) > 2:
            res["probs"]["shipped_vs_shipped_again"] = pair(runs[0], runs[2])
    st = fetch(f"/local-chk/stress__{a.rebuilt}.json", cache)
    if st:
        rows = next(iter(st.values()))
        bad = sorted(n for n, r in rows.items() if not (r.get("ok") and r.get("valid")))
        res["stress"] = dict(cases=len(rows), passed=len(rows) - len(bad), failed=bad, min_agree=min(r.get("agree", 0) for r in rows.values()))
    zd = fetch(f"/local-chk/zipdiff__{a.rebuilt}.json", cache)
    if zd:
        res["zipdiff"] = dict(sha256=zd["sha256"], bytes=zd["bytes"], members=zd["members"],
                              arrays=dict(total=zd["arrays"]["in_a"], equal=zd["arrays"]["equal"], differ=len(zd["arrays"]["differ"]), only_in_one=zd["arrays"]["only_in_one"],
                                          by_prefix_equal_differ=zd["arrays"]["by_prefix_equal_differ"],
                                          largest_relative_difference=max([v.get("max_rel_to_rms", 0.0) for v in zd["arrays"]["differ"].values()] or [0.0])),
                              networks={n: dict(file_equal=v["file_equal"], tensors=v["tensors"], tensors_equal=v["tensors_equal"], largest_abs_difference=v["largest_abs_difference"])
                                        for n, v in zd["networks"].items()},
                              config_leaves_that_differ=zd["config"]["leaves_that_differ"], submission_py_equal=zd["submission"]["equal"])
    shutil.rmtree(cache)
    out = Path(a.out)
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, a.rebuilt: res}, indent=1))
    if "probs" in res:
        for k, label in (("rebuilt_vs_shipped", "rebuilt vs shipped"), ("shipped_vs_shipped_again", "shipped vs shipped again")):
            for mode, v in res["probs"].get(k, {}).items():
                print(f"{label:<26} {mode:<8} decisions differ {v['decisions_differ']:>4} of {v['windows']}, |dp| mean {v['mean_abs_dp']:.2e} max {v['max_abs_dp']:.2e}, "
                      f"in-sample accuracy {v['in_sample_accuracy'][0]:.4f} / {v['in_sample_accuracy'][1]:.4f}")
        print("probs ran on", res["probs"]["gpu"])
    if "stress" in res:
        print(f"stress: {res['stress']['passed']} of {res['stress']['cases']} cases pass, failed {res['stress']['failed']}, smallest agreement {res['stress']['min_agree']}")
    if "zipdiff" in res:
        z = res["zipdiff"]
        print(f"members equal: {sorted(n for n, v in z['members'].items() if v == 'equal')}")
        print(f"members that differ: {sorted(n for n, v in z['members'].items() if v != 'equal')}")
        print(f"arrays of weights.npz: {z['arrays']['equal']} of {z['arrays']['total']} bit-identical; by prefix [equal, differ] {z['arrays']['by_prefix_equal_differ']}")
        for n, v in z["networks"].items():
            print(f"network {n}: {v['tensors_equal']} of {v['tensors']} tensors bit-identical, largest difference {v['largest_abs_difference']:.3g}")
    print("wrote", out)


if __name__ == "__main__":
    main()
