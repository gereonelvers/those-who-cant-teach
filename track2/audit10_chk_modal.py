"""Checks of the from-scratch rebuild `audit10-` of gated-v34b / gated-v34t4 (track2/audit10_modal.py; report
reports/track2/chain-v34-rebuild.md, section 2 of the re-run; a copy of track2/audit9_chk_modal.py with
the names changed). App pnpl-track2-audit10-chk, environment main; results in pnpl-track2-timing:/audit10.
Nothing here builds or changes a package; the job bodies of the earlier rebuild chains are reused unchanged through .local().

  zipdiff   CPU: for each pair of ZIPs on the volume, member by member (bytes), weights.npz array by array, the configuration,
            every network file tensor by tensor (the walker of track2/chain_v31rb_run.py), the model card. -> /vol/audit10/zipdiff.json
  probs     track2/chain_v31rb_modal.py::probs_job unchanged (the review's probs suite: all 2,655 released windows, every
            session a stream, recording order and one fixed permutation, ONE container): shipped, rebuilt, shipped again.
            -> /vol/audit10/probs__<label>.json
  stress    track2/stress_test.py, 27 cases (chain_v31pkg_modal.stress_job unchanged). -> /vol/audit10/stress__<zip>.json
  rehearse  track2/modal_fullscale_rehearsal.py::rehearse unchanged (8 replicas, 21,240 windows, predict_streams); the shipped
            and the rebuilt ZIP in the same launch, same order and seed. -> /vol/rehearsal/<zip>__<tag>.json

  modal run --detach track2/audit10_chk_modal.py::main --jobs @/tmp/t2-audit10/jobs.json --run a
Only modal and the standard library are imported at module level; remote functions return plain Python types.
"""

import json
import time
from pathlib import Path

import modal

from track2 import chain_v31pkg_modal as c31
from track2 import chain_v31rb_modal as c31rb
from track2 import modal_fullscale_rehearsal as mf
from track2 import modal_stress_test as ms

app = modal.App("pnpl-track2-audit10-chk")
vol = mf.vol                       # pnpl-track2-timing
STATE = "/vol/audit10"
GPU = "A100-40GB"


def _result(job):
    k = job["kind"]
    if k == "rehearse":
        return f"/vol/rehearsal/{job['name']}__{job['tag']}.json"
    if k == "stress":
        return f"{STATE}/stress__{job['name']}.json"
    if k == "probs":
        return f"{STATE}/probs__{job['label']}.json"
    return f"{STATE}/zipdiff__{job['label']}.json"


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def rehearse_job(name, reps, order_mode, order_seed, cfg, tag):
    return c31.rehearse_job.local(name, reps, order_mode, order_seed, cfg, tag)


@app.function(image=ms.image.add_local_python_source("track2"), gpu=GPU, timeout=3600, cpu=8, memory=32768, volumes={"/vol": vol})
def stress_job(name):
    c31.STATE = STATE
    return c31.stress_job.local(name)


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def probs_job(label, names):
    c31rb.STATE = STATE
    return c31rb.probs_job.local(label, names)


@app.function(image=mf.image.add_local_python_source("track2"), timeout=2 * 3600, cpu=4, memory=24576, volumes={"/vol": vol})
def zipdiff_job(label, a, b):
    """ZIP a against ZIP b (names on the volume, without .zip)."""
    import hashlib
    import io
    import os
    import tempfile
    import zipfile

    import numpy as np
    import torch

    def fsha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        return h.hexdigest()

    def msha(z, n):
        h = hashlib.sha256()
        with z.open(n) as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        return h.hexdigest()

    def tensors(z, member):
        d = Path(tempfile.mkdtemp(prefix="a9-"))
        f = Path(z.extract(member, d))
        obj = torch.load(f, map_location="cpu", weights_only=False)
        f.unlink()
        flat = {}

        def walk(o, pre):
            if isinstance(o, torch.Tensor):
                flat[pre] = o
            elif isinstance(o, np.ndarray) and o.dtype.kind in "biuf":
                flat[pre] = torch.from_numpy(np.ascontiguousarray(o))
            elif isinstance(o, dict):
                for k, v in o.items():
                    walk(v, f"{pre}.{k}" if pre else str(k))
            elif isinstance(o, (list, tuple)):
                for i, v in enumerate(o):
                    walk(v, f"{pre}[{i}]")
            else:
                flat[pre] = o
        walk(obj, "")
        return flat

    pa, pb = f"/vol/{a}.zip", f"/vol/{b}.zip"
    za, zb = zipfile.ZipFile(pa), zipfile.ZipFile(pb)
    names = sorted(set(za.namelist()) | set(zb.namelist()))
    out = dict(label=label, a=a, b=b, sha256={a: fsha(pa), b: fsha(pb)}, bytes={a: os.path.getsize(pa), b: os.path.getsize(pb)},
               members={}, member_sha256={}, networks={})
    for n in names:
        if n not in za.namelist() or n not in zb.namelist():
            out["members"][n] = "only in one"
            continue
        ha, hb = msha(za, n), msha(zb, n)
        out["members"][n] = "equal" if ha == hb else "bytes differ"
        out["member_sha256"][n] = [ha, hb]
    with np.load(io.BytesIO(za.read("weights.npz")), allow_pickle=False) as wa, np.load(io.BytesIO(zb.read("weights.npz")), allow_pickle=False) as wb:
        ka, kb = set(wa.files) - {"config_json"}, set(wb.files) - {"config_json"}
        eq, diff = [], {}
        for k in sorted(ka & kb):
            x, y = wa[k], wb[k]
            if x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
                eq.append(k)
            elif x.shape == y.shape and x.dtype.kind in "fiu":
                d = np.abs(x.astype(float) - y.astype(float))
                diff[k] = dict(max_abs=float(d.max()), max_rel_to_rms=float(d.max() / (np.sqrt((x.astype(float) ** 2).mean()) + 1e-300)),
                               share_of_entries_that_differ=float((x != y).mean()), dtype=str(x.dtype), shape=list(x.shape))
            else:
                diff[k] = dict(shape=[list(x.shape), list(y.shape)], dtype=[str(x.dtype), str(y.dtype)])
        ca, cb = json.loads(str(wa["config_json"])), json.loads(str(wb["config_json"]))
    groups = {}
    for k in eq:
        groups.setdefault(k.split("_")[0], [0, 0])[0] += 1
    for k in diff:
        groups.setdefault(k.split("_")[0], [0, 0])[1] += 1
    cdiff = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))

    def sub(x, y, pre=""):          # leaf paths at which two JSON values differ
        if isinstance(x, dict) and isinstance(y, dict):
            r = []
            for k in sorted(set(x) | set(y)):
                r += sub(x.get(k), y.get(k), f"{pre}.{k}" if pre else k)
            return r
        return [] if x == y else [pre]
    sp = (Path("/root/track2/proteus_submission.py") if Path("/root/track2/proteus_submission.py").exists() else None)
    out["arrays"] = dict(in_a=len(ka), in_b=len(kb), only_in_one=sorted(ka ^ kb), equal=len(eq), differ=diff, by_prefix_equal_differ=groups)
    out["config"] = dict(keys_that_differ=cdiff, leaves_that_differ=sub(ca, cb), values={k: [ca.get(k), cb.get(k)] for k in cdiff if k != "fit"},
                         fit_leaves={p: None for p in sub(ca.get("fit"), cb.get("fit"), "fit")} if "fit" in cdiff else {},
                         night=[ca.get("night"), cb.get("night")], sched=[ca.get("sched"), cb.get("sched")])
    fa, fb = ca.get("fit") or {}, cb.get("fit") or {}
    out["config"]["fit_values"] = {k: [fa.get(k), fb.get(k)] for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
    card_a, card_b = json.loads(za.read("model_card.json")), json.loads(zb.read("model_card.json"))
    out["model_card"] = dict(leaves_that_differ=sub(card_a, card_b), code_commit=[card_a.get("code_commit"), card_b.get("code_commit")])
    out["submission"] = dict(equal=out["members"].get("submission.py") == "equal", sha256=out["member_sha256"].get("submission.py"))
    for n in names:
        if not n.endswith(".pt") or out["members"][n] == "only in one":
            continue
        A, B = tensors(za, n), tensors(zb, n)
        same, worst, nt, odiff, tdiff = 0, 0.0, 0, {}, {}
        for k in sorted(set(A) | set(B)):
            x, y = A.get(k), B.get(k)
            if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
                nt += 1
                if x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y):
                    same += 1
                else:
                    w = float((x.double() - y.double()).abs().max()) if x.shape == y.shape else float("inf")
                    worst = max(worst, w)
                    top = k.split(".")[0].split("[")[0]
                    t = tdiff.setdefault(top, [0, 0.0])
                    t[0] += 1
                    t[1] = max(t[1], w)
            elif repr(x) != repr(y):
                odiff[k] = [repr(x)[:200], repr(y)[:200]]
        out["networks"][n] = dict(file_equal=out["members"][n] == "equal", tensors=nt, tensors_equal=same, all_tensors_equal=same == nt,
                                  largest_abs_difference=worst, differing_tensors_by_top_key=tdiff, non_tensor_entries_that_differ=odiff,
                                  keys_only_in_one=sorted(set(A) ^ set(B))[:40])
        del A, B
        print(n, json.dumps({k: v for k, v in out["networks"][n].items() if k != "differing_tensors_by_top_key"})[:1500], flush=True)
    os.makedirs(STATE, exist_ok=True)
    with open(f"{STATE}/zipdiff__{label}.json", "w") as f:
        json.dump(out, f, indent=1)
    vol.commit()
    return dict(label=label, members=out["members"], arrays_equal=len(eq), arrays=len(ka), by_prefix=groups,
                networks={n: [v["tensors_equal"], v["tensors"]] for n, v in out["networks"].items()}, config=out["config"]["leaves_that_differ"][:30])


@app.function(image=modal.Image.debian_slim(python_version="3.13").add_local_python_source("track2"), timeout=8 * 3600, cpu=1, retries=2, volumes={"/vol": vol})
def orchestrate(jobs, run):
    """Fan the jobs out and wait. Returns {"done", "skipped", "no_zip", "failed"} (lists of job labels)."""
    import os
    say = lambda s: print(f"[audit10 {time.strftime('%H:%M:%S')}] {s}", flush=True)
    vol.reload()
    path = f"{STATE}/state-{run}.json"
    state = json.load(open(path)) if os.path.exists(path) else {}
    out = dict(done=[], skipped=[], no_zip=[], failed=[])
    calls = []
    for j in jobs:
        k = j["kind"]
        label = f"{k} " + (f"{j['name']} {j['tag']}" if k == "rehearse" else j["name"] if k == "stress" else j["label"])
        zips = j["names"] if k == "probs" else [j["a"], j["b"]] if k == "zipdiff" else [j["name"]]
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
            c = rehearse_job.spawn(j["name"], j.get("reps", 8), j.get("order_mode", "shuffle"), j.get("order_seed", 0), j.get("cfg"), j["tag"])
        elif k == "stress":
            c = stress_job.spawn(j["name"])
        elif k == "probs":
            c = probs_job.spawn(j["label"], j["names"])
        else:
            c = zipdiff_job.spawn(j["label"], j["a"], j["b"])
        state[key] = c.object_id
        calls.append((label, j, c))
    os.makedirs(STATE, exist_ok=True)
    json.dump(state, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    vol.commit()
    say(f"{len(calls)} jobs queued or re-attached, {len(out['skipped'])} already done, {len(out['no_zip'])} without a ZIP")
    for label, j, c in calls:
        try:
            say(f"{label}: {str(c.get())[:600]}")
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
    with open(f"{STATE}/orchestrate-{run}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return out


@app.local_entrypoint()
def main(jobs: str, run: str = ""):
    """Detached: modal run --detach track2/audit10_chk_modal.py::main --jobs @<file> [--run <name of an earlier launch>]"""
    J = json.loads(Path(jobs[1:]).read_text() if jobs.startswith("@") else jobs)
    run = run or time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    call = orchestrate.spawn(J, run)
    print("orchestrator call", call.object_id, len(J), "jobs, run", run, flush=True)
