"""Modal fan-out for the personal-deep study (track2/personal_deep.py).

  modal run track2/modal_personal.py --jobs '<json list>'

Job kinds:
  {"name", "kind": "ft", "cfg", "folds": [...], "seed_groups": [[0,1,2,3],[4,5,6,7]]}
      general model + (a) full / (b) head fine-tunes per training person, one container per
      (fold, seed group); fold "ALL" also returns the state dicts (final weights).
  {"name", "kind": "up", "cfg", "folds": [...], "k": 4, "seeds": [0..7]}
      (c) upweighted general training, one container per (fold, training person).
Every result is written to the Modal volume `pnpl-track2-personal` as /<job>/<tag>.json (and
.pt for fold "ALL") as soon as it is done; finished tags are skipped on re-runs, so a run
survives a dropped client (use `modal run --detach`). Fetch with
  modal volume get pnpl-track2-personal /<job> artifacts/track2/personal/vol/
track2/personal_eval.py then reads artifacts/track2/personal/vol/<job>/*.json.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"
OUT = ROOT / "artifacts/track2/personal"
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]
PRICE = {"A10G": 1.10, "L4": 0.80, "T4": 0.59}

image = (
    modal.Image.debian_slim(python_version="3.13")
    # versions pinned to the local .venv for the reproducibility audit
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1",
                 "mne==1.13.2")
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-personal", image=image)
vol = modal.Volume.from_name("pnpl-track2-personal", create_if_missing=True)
VOL = "/out"


def _tolist(d):
    import numpy as np
    if isinstance(d, dict):
        return {k: _tolist(v) for k, v in d.items()}
    if isinstance(d, np.ndarray):
        return d.tolist()
    return d


def _done(name, tag):
    import os
    vol.reload()
    return os.path.exists(f"{VOL}/{name}/{tag}.json")


def _save(name, tag, out, blob=None):
    import os
    os.makedirs(f"{VOL}/{name}", exist_ok=True)
    if blob is not None:
        open(f"{VOL}/{name}/{tag}.pt", "wb").write(blob)
    json.dump(out, open(f"{VOL}/{name}/{tag}.json", "w"))
    vol.commit()


@app.function(gpu="L4", timeout=3600, cpu=4, memory=16384, volumes={VOL: vol})
def ft_fold(name, cfg, fold, seeds):
    tag = f"{fold.replace(':', '_')}-s{'-'.join(map(str, seeds))}"
    if _done(name, tag):
        return tag
    import io
    import torch
    from track2.deep_common import load
    from track2.personal_deep import run_fold
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, _, _ = load(DATA_REMOTE)
    final = fold == "ALL"
    r = run_fold(cfg, fold, seeds, device="cuda", X=X, meta=meta, keep_models=final, log=print)
    out = dict(fold=fold, seeds=seeds, idx=r["idx"].tolist(), people=r["people"],
               P_gen=_tolist(r["P_gen"]), P_ft=_tolist(r["P_ft"]), seconds=time.time() - t0)
    blob = None
    if final:
        buf = io.BytesIO()
        torch.save(dict(cfg=cfg, seeds=seeds, prior=r["prior"], people=r["people"],
                        states=r["states"], gpu=torch.cuda.get_device_name(0)), buf)
        blob = buf.getvalue()
        out = dict(fold=fold, seeds=seeds, seconds=time.time() - t0)
    _save(name, tag, out, blob)
    return tag


@app.function(gpu="L4", timeout=3600, cpu=4, memory=16384, volumes={VOL: vol})
def up_fold(name, cfg, fold, person, k, seeds):
    tag = f"{fold.replace(':', '_')}-{person}"
    if _done(name, tag):
        return tag
    import torch
    from track2.deep_common import load
    from track2.personal_deep import run_upweight
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, _, _ = load(DATA_REMOTE)
    r = run_upweight(cfg, fold, person, k, seeds, device="cuda", X=X, meta=meta, log=print)
    _save(name, tag, dict(fold=fold, person=person, idx=r["idx"].tolist(), P=r["P"].tolist(),
                          seconds=time.time() - t0))
    return tag


@app.function(gpu="L4", timeout=3600, cpu=4, memory=16384, volumes={VOL: vol})
def final_person(model, gen_bytes, person, dest="final"):
    """(a') final per-person weights on all released data; saved as /<dest>/<model>-<person>.pt."""
    import io
    import os
    import torch
    from track2.deep_common import load
    from track2.personal_deep import finetune_final
    t0 = time.time()
    X, meta, _, _ = load(DATA_REMOTE)
    gen = torch.load(io.BytesIO(gen_bytes), map_location="cpu", weights_only=False)
    blob = finetune_final(gen, person, X, meta, device="cuda")
    buf = io.BytesIO()
    torch.save(blob, buf)
    os.makedirs(f"{VOL}/{dest}", exist_ok=True)
    open(f"{VOL}/{dest}/{model}-{person}.pt", "wb").write(buf.getvalue())
    json.dump(dict(model=model, person=person, seconds=time.time() - t0, n_windows=blob["n_windows"]),
              open(f"{VOL}/{dest}/{model}-{person}.json", "w"))
    vol.commit()
    return f"{model}-{person} {time.time() - t0:.0f}s"


@app.local_entrypoint()
def final(gpu: str = "L4", prefix: str = "", dest: str = "final"):
    """modal run --detach track2/modal_personal.py::final  (general = deep-pilot final blobs).
    --prefix repro- --dest repro-final: start from the rebuilt general blobs (track2/reproduce.py)."""
    fn = final_person.with_options(gpu=gpu)
    src = {"shallow": ROOT / f"artifacts/track2/deep-pilot/{prefix}final-shallow-ea.pt",
           "fbcnet": ROOT / f"artifacts/track2/deep-pilot/{prefix}final-fbcnet-ea.pt"}
    calls = [fn.spawn(m, p.read_bytes(), s, dest) for m, p in src.items() for s in PEOPLE]
    for c in calls:
        try:
            print("done", c.get(), flush=True)
        except Exception as e:
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)


@app.local_entrypoint()
def main(jobs: str, gpu: str = "L4"):
    jobs = json.loads(jobs)
    ft = ft_fold.with_options(gpu=gpu)
    up = up_fold.with_options(gpu=gpu)
    calls = []
    for j in jobs:
        if j["kind"] == "ft":
            for f in j["folds"]:
                for sg in j["seed_groups"]:
                    calls.append(ft.spawn(j["name"], j["cfg"], f, sg))
        else:
            for f in j["folds"]:
                held = None if f == "ALL" else (f[6:] if f.startswith("SPLIT:") else f)
                for s in PEOPLE:
                    if s != held:
                        calls.append(up.spawn(j["name"], j["cfg"], f, s, j["k"], j["seeds"]))
    t0 = time.time()
    print(f"spawned {len(calls)} calls", flush=True)
    for i, c in enumerate(calls):
        try:
            print("done", c.get(), f"{i + 1}/{len(calls)} {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)
