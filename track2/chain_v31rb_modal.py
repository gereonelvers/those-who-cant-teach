"""Package checks of the FROM-SCRATCH REBUILD of gated-v31 (audit8-pnpl-proteus-gated-v31.zip, request R43): the cloud side.

Nothing here builds or changes a package. One app of its own (pnpl-track2-v31-rb), so that the spend is counted apart. The job
bodies of the shipped v31's chain (track2/chain_v31pkg_modal.py) are reused unchanged through .local(), with their result folder
redirected to /vol/chain-v31rb; one job is new:

  rehearse   track2/modal_fullscale_rehearsal.py::rehearse unchanged: the rebuilt ZIP in both orders (8 replicas, 21,240 windows)
             and the shipped v31 once (random permutation) in the same launch. Result: /vol/rehearsal/<zip>__<tag>.json.
  stress     track2/stress_test.py (27 cases). Result: /vol/chain-v31rb/stress__<zip>.json.
  pair       rebuilt, shipped, shipped, rebuilt in ONE container (one replica each, random permutation seed 0).
  agate      the check of the opening's plumbing (chain_v31pkg_modal.agate_job) on the rebuilt ZIP.
  probs      NEW: class probabilities of several ZIPs on all 2,655 released windows, every session a stream, in recording order
             and under one fixed permutation, in ONE container, exactly as the review's probs suite
             (reports/track2/adversarial-review/v29_compliance_modal.py::probs: a deep copy of the loaded model per stream,
             reset_state(), decision() one window at a time, the same permutation seeds, rounded to 6 decimals), so that the
             review's yardsticks apply. Result: /vol/chain-v31rb/probs__<label>.json ({zip: {sha256, modes: {mode: rows, P}}}).

  .venv/bin/python -m track2.chain_v31rb_run jobs     # -> .cache/track2/chain-v31rb/jobs.json
  modal run --detach track2/chain_v31rb_modal.py::main --jobs @.cache/track2/chain-v31rb/jobs.json --run v31rb

Only modal and the standard library are imported at module level; remote functions return plain Python types.
"""

import json
import time
from pathlib import Path

import modal

from track2 import chain_v31pkg_modal as c31
from track2 import modal_fullscale_rehearsal as mf
from track2 import modal_stress_test as ms

app = modal.App("pnpl-track2-v31-rb")
vol = mf.vol                       # pnpl-track2-timing
STATE = "/vol/chain-v31rb"
c31.STATE = STATE                  # the reused job bodies write their results here
GPU = "A100-40GB"


def _result(job):
    k = job["kind"]
    if k == "rehearse":
        return f"/vol/rehearsal/{job['name']}__{job['tag']}.json"
    if k == "stress":
        return f"{STATE}/stress__{job['name']}.json"
    if k == "pair":
        return f"{STATE}/pair__{job['tag']}.json"
    if k == "probs":
        return f"{STATE}/probs__{job['label']}.json"
    return f"{STATE}/agate__{job['label']}.json"


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def rehearse_job(name, reps, order_mode, order_seed, cfg, tag):
    return c31.rehearse_job.local(name, reps, order_mode, order_seed, cfg, tag)


@app.function(image=ms.image.add_local_python_source("track2"), gpu=GPU, timeout=3600, cpu=8, memory=32768, volumes={"/vol": vol})
def stress_job(name):
    c31.STATE = STATE
    return c31.stress_job.local(name)


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=49152, volumes={"/vol": vol})
def pair_job(names, tag, reps=1, order_mode="shuffle", order_seed=0):
    c31.STATE = STATE
    return c31.pair_job.local(names, tag, reps, order_mode, order_seed)


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=2 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def agate_job(label, streams, name):
    c31.STATE = STATE
    return c31.agate_job.local(label, streams, name)


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def probs_job(label, names):
    """Probabilities of each ZIP of `names` (in this order, one container) on the 2,655 released windows; see the module docstring."""
    import copy
    import gc
    import hashlib
    import importlib.util
    import os
    import sys
    import tempfile
    import zipfile

    import numpy as np
    import torch
    sys.path.insert(0, "/harness")
    d = np.load(mf.DATA_REMOTE)
    X, y = d["X"], d["y"]
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    ses = d["session"].astype(str)
    order = np.lexsort((d["start"], d["run"].astype(int), ses, subj))
    ch = [str(c) for c in d["ch_names"]]
    streams = sorted({(p, s) for p, s in zip(subj, ses)})
    out = dict(label=label, names=list(names), gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), runs=[])
    for i, name in enumerate(names):
        zp = f"/vol/{name}.zip"
        sha = hashlib.sha256(open(zp, "rb").read()).hexdigest()
        tmp = Path(tempfile.mkdtemp(prefix=f"rb{i}-"))
        zipfile.ZipFile(zp).extractall(tmp)
        spec = importlib.util.spec_from_file_location(f"pkg_rb_{i}", tmp / "submission.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        meta = dict(sfreq=120., n_classes=3, device="cuda", ch_names=list(ch), n_chans=41, n_times=480, submission_dir=tmp)
        model = mod.Solver.__new__(mod.Solver).load_model(meta)
        run = dict(position=i, zip=name, sha256=sha, modes={})
        t0 = time.time()
        for mode in ("chrono", "shuffle"):
            rows, P = [], []
            for p, s in streams:
                idx = order[(subj[order] == p) & (ses[order] == s)]
                if mode == "shuffle":
                    idx = np.random.default_rng([0, sum(map(ord, f"{p}|{s}"))]).permutation(idx)
                cur = copy.deepcopy(model)
                cur.reset_state()
                with torch.inference_mode():
                    for j in idx:
                        P.append(np.round(np.asarray(cur.decision(torch.as_tensor(X[j:j + 1]).to("cuda"))[0], np.float64), 6).tolist())
                rows += [int(j) for j in idx]
                del cur
            acc = float((np.array(P).argmax(1) == y[np.array(rows)]).mean())
            run["modes"][mode] = dict(rows=rows, P=P, in_sample_accuracy=acc, finite=bool(np.isfinite(np.array(P)).all()))
            print(name, mode, "in-sample accuracy", round(acc, 4), flush=True)
        run["seconds"] = round(time.time() - t0, 1)
        out["runs"].append(run)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    os.makedirs(STATE, exist_ok=True)
    with open(f"{STATE}/probs__{label}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return dict(label=label, gpu=out["gpu"], runs=[[r["zip"], r["sha256"][:12], {m: v["in_sample_accuracy"] for m, v in r["modes"].items()}] for r in out["runs"]])


@app.function(image=modal.Image.debian_slim(python_version="3.13").add_local_python_source("track2"), timeout=8 * 3600, cpu=1, retries=2, volumes={"/vol": vol})
def orchestrate(jobs, run):
    """Fan the jobs out and wait. Returns {"done", "skipped", "no_zip", "failed"} (lists of job labels)."""
    import os
    say = lambda s: print(f"[v31rb {time.strftime('%H:%M:%S')}] {s}", flush=True)
    vol.reload()
    path = f"{STATE}/state-{run}.json"
    state = json.load(open(path)) if os.path.exists(path) else {}
    out = dict(done=[], skipped=[], no_zip=[], failed=[])
    calls = []
    for j in jobs:
        k = j["kind"]
        label = f"{k} " + (f"{j['name']} {j['tag']}" if k == "rehearse" else j["name"] if k == "stress" else j["tag"] if k == "pair" else j["label"])
        zips = j["names"] if k in ("pair", "probs") else [j["name"]]
        if not all(os.path.exists(f"/vol/{z}.zip") for z in zips):
            out["no_zip"].append(label)
            say(f"NO ZIP {label}")
            continue
        if os.path.exists(_result(j)):
            out["skipped"].append(label)
            continue
        key = json.dumps(j, sort_keys=True)
        if key in state:
            c = modal.FunctionCall.from_id(state[key])
        elif k == "rehearse":
            c = rehearse_job.spawn(j["name"], j.get("reps", 1), j.get("order_mode", "chrono"), j.get("order_seed", 0), j.get("cfg"), j["tag"])
        elif k == "stress":
            c = stress_job.spawn(j["name"])
        elif k == "pair":
            c = pair_job.spawn(j["names"], j["tag"], j.get("reps", 1), j.get("order_mode", "shuffle"), j.get("order_seed", 0))
        elif k == "probs":
            c = probs_job.spawn(j["label"], j["names"])
        else:
            c = agate_job.spawn(j["label"], j["streams"], j["name"])
        state[key] = c.object_id
        calls.append((label, j, c))
    os.makedirs(STATE, exist_ok=True)
    json.dump(state, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    vol.commit()
    say(f"{len(calls)} jobs queued or re-attached, {len(out['skipped'])} already done, {len(out['no_zip'])} without a ZIP")
    for label, j, c in calls:
        try:
            say(f"{label}: {str(c.get())[:300]}")
            out["done"].append(label)
        except Exception as e:
            vol.reload()
            if os.path.exists(_result(j)):
                out["done"].append(label)
                say(f"{label}: call failed ({e!r}) but the result exists"[:400])
            else:
                out["failed"].append(label)
                say(f"FAILED {label}: {e!r}"[:600])
    say(f"finished: {len(out['done'])} done, {len(out['failed'])} failed")
    return out


@app.local_entrypoint()
def main(jobs: str, run: str = ""):
    """Detached: modal run --detach track2/chain_v31rb_modal.py::main --jobs @<file> [--run <name of an earlier launch>]"""
    J = json.loads(Path(jobs[1:]).read_text() if jobs.startswith("@") else jobs)
    run = run or time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    call = orchestrate.spawn(J, run)
    print("orchestrator call", call.object_id, len(J), "jobs, run", run, flush=True)
