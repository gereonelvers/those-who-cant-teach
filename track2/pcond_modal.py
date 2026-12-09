"""Modal fan-out for the person-conditioned network study (track2/pcond_core.py; reports/track2/pcond.md).

One container per (model, fold, variant, seed group); variant "pcond" (person parameters) or "ctrl" (the same
trunk and pipeline without them). Results go to the volume `pnpl-track2-pcond` as
/<model>-<variant>/<fold>-s<seeds>.npz as soon as they are done; finished tags are skipped on a re-run.

Folds: SPLIT:S1k2, SPLIT:S1k3 (real later sessions of P04/P10), P01..P10 (LOSO, unseen people), SCHERER
(BNCI2015004 day 1 -> day 2, nine people; corpus on the volume `pnpl-track2-pretrain`).

  ~/.local/bin/modal run --detach track2/pcond_modal.py --plan study
  ~/.local/bin/modal volume get pnpl-track2-pcond / <scratch>/vol
Scoring: track2/pcond_eval.py.
"""

import io
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1",
                 "mne==1.13.2", "safetensors==0.8.0", "huggingface_hub==1.32.0", "peft==0.21.0")
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-pcond", image=image)
vol = modal.Volume.from_name("pnpl-track2-pcond", create_if_missing=True)
pre = modal.Volume.from_name("pnpl-track2-pretrain")
VOL, PRE = "/out", "/pre"

SEED_GROUPS = {"shallow": [list(range(8))], "fbcnet": [[0, 1, 2, 3], [4, 5, 6, 7]],
               "inceptionmi": [[0, 1], [2, 3], [4, 5]]}
FOLDS = ["SPLIT:S1k2", "SPLIT:S1k3"] + PEOPLE + ["SCHERER"]
PLANS = {
    "study": [(m, f, v) for m in ("shallow", "fbcnet", "inceptionmi") for f in FOLDS for v in ("pcond", "ctrl")],
    "debug": [("shallow", "SCHERER", "pcond"), ("shallow", "SPLIT:S1k3", "pcond")],
    # confirmation of the post-hoc lead (S+F pcond, own-classifier routing): fresh seeds 100+, under <model>-<variant>-s2/
    "seed2": [(m, f, v) for m in ("shallow", "fbcnet") for f in FOLDS for v in ("pcond-s2", "ctrl-s2")],
}
SEED2 = {m: [[100 + s for s in g] for g in gs] for m, gs in SEED_GROUPS.items()}


def tag(fold, seeds):
    return f"{fold.replace(':', '_')}-s{'-'.join(map(str, seeds))}"


@app.function(gpu="A10G", timeout=4 * 3600, cpu=4, memory=32768, volumes={VOL: vol, PRE: pre})
def job(model, fold, variant, seeds, epochs=0):
    import glob
    import os
    import numpy as np
    import torch
    from track2 import pcond_core as pc
    sub = f"{model}-{variant}" + (f"-e{epochs}" if epochs else "")
    path = f"{VOL}/{sub}/{tag(fold, seeds)}.npz"
    vol.reload()
    if os.path.exists(path):
        return f"{sub} {fold} {seeds} cached"
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    if fold == "SCHERER":
        d = pc.scherer_load(sorted(glob.glob(f"{PRE}/corpus/bnci2015004/*.npz")))
        extra = dict(yte=d["yte"], pte=d["pte"])
    else:
        from track2.deep_common import load
        X, meta, _, _ = load(DATA_REMOTE)
        d = pc.proteus_fold(X, meta, fold)
        extra = dict(idx=d["ite"])
    r = pc.run(model, d["Atr"], d["ytr"], d["ptr"], d["str_"], d["Ate"], seeds, "cuda", variant.startswith("pcond"),
               epochs=epochs or None)
    out = dict(shared=r["shared"], people=np.array(d["people"]), seeds=np.array(seeds),
               seconds=time.time() - t0, gpu=torch.cuda.get_device_name(0), **extra)
    if variant.startswith("pcond"):
        out.update(person=r["person"], id_logp=r["id_logp"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    open(path, "wb").write(buf.getvalue())
    vol.commit()
    return f"{sub} {fold} {seeds} {time.time() - t0:.0f}s"


@app.local_entrypoint()
def main(plan: str = "study", models: str = "", epochs: int = 0):
    calls = []
    for model, fold, variant in PLANS[plan]:
        if models and model not in models.split(","):
            continue
        groups = (SEED2 if plan == "seed2" else SEED_GROUPS)[model] if plan != "debug" else [[0]]
        for seeds in groups:
            calls.append(job.spawn(model, fold, variant, seeds, epochs if plan != "debug" else 2))
    print(f"spawned {len(calls)} calls", flush=True)
    t0 = time.time()
    for i, c in enumerate(calls):
        try:
            print("done", c.get(), f"{i + 1}/{len(calls)} {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)


@app.function(gpu="A10G", timeout=4 * 3600, cpu=4, memory=32768, volumes={VOL: vol})
def final_job(model, seeds, dest):
    """Final person-conditioned models on all released windows (track2/pcond_core.final_train)."""
    import os
    import torch
    from track2 import pcond_core as pc
    from track2.deep_common import load
    path = f"{VOL}/{dest}/{model}-s{'-'.join(map(str, seeds))}.pt"
    vol.reload()
    if os.path.exists(path):
        return f"{path} cached"
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, _, _ = load(DATA_REMOTE)
    r = pc.final_train(model, X, meta, seeds, "cuda")
    r["seconds"] = time.time() - t0
    r["gpu"] = torch.cuda.get_device_name(0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.BytesIO()
    torch.save(r, buf)
    open(path, "wb").write(buf.getvalue())
    vol.commit()
    return f"{path} {r['seconds']:.0f}s"


FINAL_SEEDS = {"shallow": [list(range(8)), [100 + s for s in range(8)]],
               "fbcnet": [[0, 1, 2, 3], [4, 5, 6, 7], [100, 101, 102, 103], [104, 105, 106, 107]]}


@app.local_entrypoint()
def final(dest: str = "final", models: str = "shallow,fbcnet"):
    """The 16 seeds of the confirmed lead (0-7 and 100-107) for ShallowNet and FBCNet, all ten people."""
    calls = [final_job.spawn(m, g, dest) for m in models.split(",") for g in FINAL_SEEDS[m]]
    for c in calls:
        try:
            print("done", c.get(), flush=True)
        except Exception as e:
            print("ERROR", repr(e)[:2000], flush=True)
    print("ALL CALLS FINISHED", flush=True)
