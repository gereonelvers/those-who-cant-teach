"""Modal fan-out for the v13 per-person deep study (track2/pdeep.py; reports/track2/personal-deep-v13.md).

One container per (model, fold, seed group). Each result goes to the Modal volume `pnpl-track2-pdeep` as
/<model>/<fold>-s<seeds>.json as soon as it is done; finished tags are skipped on a re-run, so
`modal run --detach` survives a dropped client and a relaunch only does missing work.

  ~/.local/bin/modal run --detach track2/modal_pdeep.py --plan study        # all evaluation folds
  ~/.local/bin/modal run --detach track2/modal_pdeep.py --plan debug
  ~/.local/bin/modal run --detach track2/modal_pdeep.py::final --models inceptionmi,reve
  ~/.local/bin/modal volume get pnpl-track2-pdeep / <scratch>/vol
Collection and scoring: track2/pdeep_eval.py.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]

image = (
    modal.Image.debian_slim(python_version="3.13")
    # versions pinned to the local .venv (reports/track2/environment.json), as track2/modal_deep.py
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1",
                 "mne==1.13.2", "safetensors==0.8.0", "huggingface_hub==1.32.0", "peft==0.21.0")
    .env({"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf"})
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_dir(Path.home() / ".cache/huggingface/hub/models--brain-bzh--reve-base",
                   "/hf/hub/models--brain-bzh--reve-base")
    .add_local_dir(Path.home() / ".cache/huggingface/hub/models--brain-bzh--reve-positions",
                   "/hf/hub/models--brain-bzh--reve-positions")
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-pdeep", image=image)
vol = modal.Volume.from_name("pnpl-track2-pdeep", create_if_missing=True)
VOL = "/out"

SEED_GROUPS = {"shallow": [list(range(8))], "fbcnet": [[0, 1, 2, 3], [4, 5, 6, 7]],
               "inceptionmi": [[0, 1, 2], [3, 4, 5]], "reve": [[0, 1], [2, 3], [4, 5]]}
PR = [f"PR:{p}" for p in PEOPLE]
KNOWN = ["SPLIT:S1k2", "SPLIT:S1k3"]
PLANS = {
    # fixed before any result: PR needs every branch (no general model of these folds exists);
    # S1k2/S1k3/S3 reuse the committed ShallowNet/FBCNet fine-tunes (artifacts/track2/personal/vol/ftx-*)
    "study": [(m, f) for m in ("shallow", "fbcnet", "inceptionmi", "reve") for f in PR]
             + [(m, f) for m in ("inceptionmi", "reve") for f in KNOWN + PEOPLE],
    "debug": [("reve-debug", "PR:P02"), ("inceptionmi-debug", "PR:P02")],
    # second seed set for the "+IR@60 mix 0.5" row on the real later sessions (seeds 100+, results under <model>-s2/)
    "seed2": [(f"{m}-s2", f) for m in ("shallow", "fbcnet", "inceptionmi", "reve") for f in KNOWN],
}
SEED2 = {m: [[100 + s for s in g] for g in gs] for m, gs in SEED_GROUPS.items()}


def tag(fold, seeds):
    return f"{fold.replace(':', '_')}-s{'-'.join(map(str, seeds))}"


def _tolist(d):
    import numpy as np
    if isinstance(d, dict):
        return {str(k): _tolist(v) for k, v in d.items()}
    if isinstance(d, np.ndarray):
        return d.round(6).tolist()
    return d


@app.function(gpu="A10G", timeout=4 * 3600, cpu=4, memory=32768, volumes={VOL: vol})
def job(model, fold, seeds):
    import os
    t = tag(fold, seeds)
    path = f"{VOL}/{model}/{t}.json"
    vol.reload()
    if os.path.exists(path):
        return f"{model} {t} cached"
    import torch
    from track2 import pdeep
    from track2.deep_common import load
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, ch, _ = load(DATA_REMOTE)
    kw = {}
    m = model
    if model.endswith("-s2"):
        m = model[:-3]
    if model.endswith("-debug"):  # 2 epochs general / FT, two seeds' worth of plumbing only
        m = model[:-6]
        pdeep.CNN = {k: dict(v, epochs=2) for k, v in pdeep.CNN.items()}
        pdeep.REVE = dict(pdeep.REVE, epochs=1, ckpts=[1])
        kw["fcfg"] = dict(pdeep.FT, epochs=2, sched_epochs=2, ckpts=(1, 2))
    r = pdeep.run(m, fold, seeds, X, meta, ch, device="cuda", **kw)
    out = dict(model=m, fold=fold, seeds=seeds, idx=r["idx"].tolist(), people=r["people"],
               P_gen=_tolist(r["P_gen"]), P_ft=_tolist(r["P_ft"]), seconds=time.time() - t0,
               gpu=torch.cuda.get_device_name(0))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"))
    vol.commit()
    return f"{model} {t} {time.time() - t0:.0f}s"


@app.function(gpu="A10G", timeout=4 * 3600, cpu=4, memory=32768, volumes={VOL: vol})
def final_person(model, gen_bytes, person, dest):
    """Per-person fine-tune of a shipped general all-10 blob on the person's released windows (all sessions)."""
    import io
    import os
    import torch
    from track2.deep_common import load
    from track2.pdeep_final import finetune_blob
    path = f"{VOL}/{dest}/{model}-{person}.pt"
    vol.reload()
    if os.path.exists(path):
        return f"{model}-{person} cached"
    t0 = time.time()
    X, meta, ch, _ = load(DATA_REMOTE)
    gen = torch.load(io.BytesIO(gen_bytes), map_location="cpu", weights_only=False)
    blob = finetune_blob(model, gen, person, X, meta, ch, device="cuda")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.BytesIO()
    torch.save(blob, buf)
    open(path, "wb").write(buf.getvalue())
    json.dump(dict(model=model, person=person, seconds=time.time() - t0, n_windows=blob["n_windows"]),
              open(path[:-3] + ".json", "w"))
    vol.commit()
    return f"{model}-{person} {time.time() - t0:.0f}s"


@app.local_entrypoint()
def main(plan: str = "study", gpu: str = "A10G"):
    fn = job.with_options(gpu=gpu)
    calls = []
    for model, fold in PLANS[plan]:
        groups = SEED2[model[:-3]] if model.endswith("-s2") else SEED_GROUPS[model.replace("-debug", "")]
        if model.endswith("-debug"):
            groups = [[0]]
        for seeds in groups:
            calls.append(fn.spawn(model, fold, seeds))
    print(f"spawned {len(calls)} calls", flush=True)
    t0 = time.time()
    for i, c in enumerate(calls):
        try:
            print("done", c.get(), f"{i + 1}/{len(calls)} {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)


@app.local_entrypoint()
def final(models: str = "shallow,fbcnet,inceptionmi,reve", dest: str = "final60", gpu: str = "A10G", prefix: str = ""):
    """General blobs: the shipped final-*.pt of packages() deep_cfg (--prefix: a reproduce rebuild of them)."""
    dp = ROOT / "artifacts/track2/deep-pilot"
    src = {"shallow": dp / f"{prefix}final-shallow-ea.pt", "fbcnet": dp / f"{prefix}final-fbcnet-ea.pt",
           "inceptionmi": dp / f"{prefix}final-inceptionmi-ea.pt", "reve": dp / f"{prefix}final-reve-lora16-s6.pt"}
    fn = final_person.with_options(gpu=gpu)
    calls = [fn.spawn(m, src[m].read_bytes(), p, dest) for m in models.split(",") for p in PEOPLE]
    for c in calls:
        try:
            print("done", c.get(), flush=True)
        except Exception as e:
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)
