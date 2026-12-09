"""Modal fan-out for v15 (track2/v15_core.py; reports/track2/v15.md).

One container per (model, fold, seed set, seed group). Results go to the volume `pnpl-track2-v15` as
/<model>-<set>/<fold>-s<seeds>.npz as soon as they are done; finished files are skipped on a re-run, so
`modal run --detach` survives a dropped client.

Seed sets (independent): A = 200+, B = 300+ (ShallowNet / FBCNet 16 seeds, InceptionMI / REVE 6 seeds each).
Folds: SPLIT:S1k2, SPLIT:S1k3, SPLIT:SCH (PROTEUS + Scherer 2015 day 1 -> Scherer day 2), P01..P10 (LOSO).

  ~/.local/bin/modal run --detach track2/v15_modal.py --plan study [--sets A,B] [--models ...]
  ~/.local/bin/modal volume get pnpl-track2-v15 / <scratch>/v15/vol
"""

import io
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"
SCH_REMOTE = "/data/proteus_scherer_uv.npz"
HF = Path.home() / ".cache/huggingface/hub"
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1",
                 "mne==1.13.2", "safetensors==0.8.0", "huggingface_hub==1.32.0", "peft==0.21.0")
    .env({"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf"})
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_file(ROOT / "data/track2/seen/proteus_scherer_uv.npz", SCH_REMOTE)
    .add_local_dir(HF / "models--brain-bzh--reve-base", "/hf/hub/models--brain-bzh--reve-base")
    .add_local_dir(HF / "models--brain-bzh--reve-positions", "/hf/hub/models--brain-bzh--reve-positions")
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-v15", image=image)
vol = modal.Volume.from_name("pnpl-track2-v15", create_if_missing=True)
VOL = "/out"

FOLDS = ["SPLIT:S1k2", "SPLIT:S1k3", "SPLIT:SCH"] + PEOPLE
BASE = {"A": 200, "B": 300, "C": 400, "D": 500}
NSEED = {"shallow": 16, "fbcnet": 16, "inceptionmi": 6, "reve": 6}
GROUP = {"shallow": 8, "fbcnet": 4, "inceptionmi": 2, "reve": 2}


def groups(model, s):
    seeds = [BASE[s] + i for i in range(NSEED[model])]
    g = GROUP[model]
    return [seeds[i:i + g] for i in range(0, len(seeds), g)]


def tag(fold, seeds):
    return f"{fold.replace(':', '_')}-s{'-'.join(map(str, seeds))}"


@app.function(gpu="A10G", timeout=5 * 3600, cpu=4, memory=32768, volumes={VOL: vol}, retries=1)
def job(model, fold, sset, seeds):
    import os
    import numpy as np
    import torch
    from track2 import v15_core as v
    path = f"{VOL}/{model}-{sset}/{tag(fold, seeds)}.npz"
    vol.reload()
    if os.path.exists(path):
        return f"{path} cached"
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    d, streams, ch = v.fold_data(fold, DATA_REMOTE, SCH_REMOTE)
    if model == "reve":
        acc, idl, _ = v.run_reve(ch, d, streams, seeds, "cuda", log=lambda s: None)
    else:
        acc, idl, _ = v.run_cnn(model, d, streams, seeds, "cuda", log=lambda s: None)
    out = dict(idx=d["ite"], people=np.array(d["people"]), seeds=np.array(seeds), id_logp=idl,
               seconds=time.time() - t0, gpu=torch.cuda.get_device_name(0))
    for var, (sh, pe) in acc.items():
        out[f"{var}/shared"], out[f"{var}/person"] = sh, pe.astype(np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    open(path, "wb").write(buf.getvalue())
    vol.commit()
    return f"{path} {time.time() - t0:.0f}s"


def _done():
    try:
        return {e.path.strip("/") for e in vol.listdir("/", recursive=True)}
    except Exception:  # noqa: BLE001
        return set()


@app.local_entrypoint()
def main(plan: str = "study", sets: str = "A,B", models: str = "shallow,fbcnet,inceptionmi,reve", folds: str = ""):
    done = _done()
    calls = []
    for s in sets.split(","):
        for m in models.split(","):
            for f in (folds.split(",") if folds else FOLDS):
                for g in groups(m, s):
                    if f"{m}-{s}/{tag(f, g)}.npz" in done:
                        continue
                    calls.append(job.spawn(m, f, s, g))
    print(f"spawned {len(calls)} calls ({len(done)} files on the volume)", flush=True)
    t0 = time.time()
    for i, c in enumerate(calls):
        try:
            print("done", c.get(), f"{i + 1}/{len(calls)} {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)


# ------------------------------------------------------------------ final models (all 2,655 released windows)
@app.function(gpu="A10G", timeout=5 * 3600, cpu=4, memory=32768, volumes={VOL: vol}, retries=1)
def final_job(model, seeds, dest):
    import os
    import numpy as np
    import torch
    from track2 import v15_core as v
    from track2.deep_common import load
    path = f"{VOL}/{dest}/{model}-s{'-'.join(map(str, seeds))}.pt"
    vol.reload()
    if os.path.exists(path):
        return f"{path} cached"
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, ch, _ = load(DATA_REMOTE)
    r = v.final_train(model, X, meta, ch, seeds, "cuda")
    r["seconds"] = time.time() - t0
    r["gpu"] = torch.cuda.get_device_name(0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.BytesIO()
    torch.save(r, buf)
    open(path, "wb").write(buf.getvalue())
    vol.commit()
    return f"{path} {r['seconds']:.0f}s"


@app.local_entrypoint()
def final(dest: str = "final", sets: str = "A,B", models: str = "shallow,fbcnet,inceptionmi,reve"):
    done = _done()
    calls = []
    for s in sets.split(","):
        for m in models.split(","):
            for g in groups(m, s):
                if f"{dest}/{m}-s{'-'.join(map(str, g))}.pt" in done:
                    continue
                calls.append(final_job.spawn(m, g, dest))
    print(f"spawned {len(calls)} final calls", flush=True)
    for c in calls:
        try:
            print("done", c.get(), flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)
