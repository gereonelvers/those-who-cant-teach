"""Run a full LOSO for one CNN config locally (MPS/CPU) and write
reports/track2/deep-probs-<name>.json (per-window softmax per checkpoint, npz row order).

  .venv/bin/python -m track2.deep_run --name eegnet-ea --cfg '{"model":"eegnet"}' --seeds 0,1,2
"""

import argparse
import json
import time

import numpy as np
import torch

from track2.deep_common import ROOT, PEOPLE, load, report, fmt
from track2.deep_cnn import run_fold, DEFAULTS


def save_probs(name, cfg, P_by_ep, seconds, meta, extra=None):
    out = ROOT / f"reports/track2/deep-probs-{name}.json"
    reps = {str(ep): report(meta, P, f"{name}@{ep}") for ep, P in P_by_ep.items()}
    json.dump(dict(name=name, cfg=cfg, seconds=seconds, extra=extra or {},
                   P={str(ep): np.round(P, 5).tolist() for ep, P in P_by_ep.items()},
                   reports=reps), open(out, "w"))
    return reps


def collect(name):
    """Score /tmp/deep_raw_<name>.json written by track2/modal_deep.py."""
    d = json.load(open(f"/tmp/deep_raw_{name}.json"))
    X, meta, _, _ = load()
    P_by_ep = {}
    for r in d["results"]:
        if "state" in r:
            continue
        for ep, p in r["P"].items():
            P_by_ep.setdefault(int(ep) if str(ep).isdigit() else ep, np.full((len(X), 3), 1 / 3))[r["idx"]] = np.array(p)
    assert len(d["results"]) == len(PEOPLE), f"only {len(d['results'])} folds"
    reps = save_probs(name, d["cfg"], P_by_ep, d["gpu_seconds"], meta)
    for ep, rep in sorted(reps.items(), key=lambda t: str(t[0])):
        print(fmt(rep))


def collect_known(name, split, out_model):
    """/tmp/deep_raw_<name>.json (one SPLIT fold) -> reports/track2/deep-probs-known-<model>-<split>.json
    with NaN outside the test rows."""
    from track2.deep_common import score_rows
    d = json.load(open(f"/tmp/deep_raw_{name}.json"))
    X, meta, _, _ = load()
    (r,) = d["results"]
    idx = np.array(r["idx"])
    P_by, reps = {}, {}
    for ep, p in r["P"].items():
        P = np.full((len(X), 3), np.nan)
        P[idx] = np.array(p)
        P_by[ep] = P
        s, cells = score_rows(meta, P, idx)
        reps[ep] = dict(deep_alone_balanced=s, cells=cells)
        print(f"{out_model} {split} @{ep}: deep alone (balanced) {s:.1f}  " +
              " ".join(f"{k}:{v:.0f}" for k, v in cells.items()))
    out = ROOT / f"reports/track2/deep-probs-known-{out_model}-{split}.json"
    json.dump(dict(name=f"{out_model}-{split}", split=split, cfg=d["cfg"], seconds=d["gpu_seconds"],
                   test_rows=idx.tolist(),
                   extra=dict(note="P[ep]: (2655, 3) softmax, NaN outside test rows; keys '<ep>' = "
                                   "3 crops, '<ep>c1' = 1 centre crop (REVE)"),
                   P={ep: [[None if np.isnan(v) else round(float(v), 6) for v in row] for row in P]
                      for ep, P in P_by.items()},
                   reports=reps), open(out, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect")
    ap.add_argument("--name")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--folds", default=",".join(PEOPLE))
    ap.add_argument("--known", nargs=2, metavar=("SPLIT", "MODEL"))
    a = ap.parse_args()
    if a.collect and a.known:
        return collect_known(a.collect, *a.known)
    if a.collect:
        return collect(a.collect)
    torch.set_num_threads(6)
    cfg = {**DEFAULTS, **json.loads(a.cfg)}
    seeds = [int(s) for s in a.seeds.split(",")]
    X, meta, _, _ = load()
    P_by_ep, t0 = {}, time.time()
    for f in a.folds.split(","):
        r = run_fold(cfg, f, seeds, a.device, X, meta, log=lambda s: None)
        for ep, p in r["P"].items():
            P_by_ep.setdefault(ep, np.full((len(X), 3), 1 / 3))[r["idx"]] = p
        print(f, f"{r['seconds']:.0f}s", flush=True)
    reps = save_probs(a.name, cfg, P_by_ep, time.time() - t0, meta)
    for ep, rep in reps.items():
        print(fmt(rep))


if __name__ == "__main__":
    main()
