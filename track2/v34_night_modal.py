"""gated-v34: the night encoders on ALL ten released people, and the check that the same script reproduces a fold encoder.

App pnpl-track2-v34-train, volume pnpl-track2-v34 (data copied there as /data/proteus_windows_uv.npz, sha256 6030e45a...,
the file of pnpl-track2-night:/data); pnpl-track2-night is mounted read-only in spirit (nothing is written to it).

Jobs (one container each, A10G as the y1 run):
  mine <person> <seed>   track2/v34_night_train.train_seed after night_core.prepare(person) -> /enc/<person>_s<seed>.pt / .npz
                         (person "ALL" = the shipped encoders; a released person = the reproduction check)
  orig <person> <seed>   night_core.train_fold itself (the y1 code path), tag "orig" -> /runs/orig/<person>_s<seed>.pt
  mineseq / origseq <person> "0,1,2,3"   the same with the seeds one after the other in ONE container, as the y1 run
                         trained them (-> /encseq/, /runs/origseq/)
  mine <person> <seed> <dest>   a rebuild (track2/reproduce.py, stage `night`): the same training, written to its own
                         folders /<dest>enc/ and /<dest>done/, so the shipped runs' files are never overwritten
Every record in /done/ names the GPU model the job ran on (the Modal pool "A10G" hands out NVIDIA A10 and NVIDIA A10G
cards; the shipped encoders were trained on NVIDIA A10, and a training repeats bit for bit only on the same model);
records written from 21 November on also hold the sha256 of the window file the job read.

  modal run --detach track2/v34_night_modal.py::main --jobs '[["mine","ALL",0],...]'
Launcher imports only modal and the standard library at module level.
"""
import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1",
                 "mne==1.13.2", "safetensors==0.8.0", "huggingface_hub==1.32.0", "peft==0.21.0", "threadpoolctl",
                 "benchopt==1.10.0", "psutil")
    .pip_install("pyriemann==0.12")
    .add_local_file(ROOT / "track2/night_core.py", "/root/night_core.py")
    .add_local_file(ROOT / "track2/v34_night_train.py", "/root/v34_night_train.py")
)
app = modal.App("pnpl-track2-v34-train", image=image)
vol = modal.Volume.from_name("pnpl-track2-v34", create_if_missing=True)
Y1 = {"n_shuffle": 10, "n_runshuffle": 10, "task": 1, "save_net": 1, "ext": [], "kinds": ["pro"], "nS": [13], "lam": 0,
      "steps": 12000, "aug_rot": 0.8, "aug_stretch": 0.1, "arch": "sf"}     # pnpl-track2-night:/done/y.json, job "y1"


@app.function(gpu="A10G", timeout=2 * 3600, cpu=4, memory=32768, volumes={"/v": vol}, max_containers=9, retries=1)
def train_job(kind, person, seed, dest=""):
    import hashlib
    import os
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import night_core as NC
    import v34_night_train as VT
    vol.reload()
    t0 = time.time()
    prep = NC.prepare(person, [], 1e-3)
    info = dict(kind=kind, person=person, seed=seed, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cfg=Y1)
    info["data_sha256"] = hashlib.sha256(open(NC.DATA, "rb").read()).hexdigest()
    if dest and kind not in ("mine", "mineseq"):
        raise ValueError("dest: only for the kinds mine / mineseq (night_core.train_fold writes to /runs/)")
    seeds = [int(s) for s in str(seed).split(",")]      # several seeds: one after the other in this container, as y1 ran
    if kind in ("mine", "mineseq"):
        sub = dest + ("enc" if kind == "mine" else "encseq")
        info["train_s"] = []
        for s in seeds:
            sd, arr, ts = VT.train_seed(prep, person, s, dict(Y1), log=lambda *a: print(*a, flush=True))
            os.makedirs(f"/v/{sub}", exist_ok=True)
            torch.save(sd, f"/v/{sub}/{person}_s{s}.pt")
            np.savez(f"/v/{sub}/{person}_s{s}.npz", **arr)
            info["train_s"].append(ts)
    elif kind in ("orig", "origseq"):
        info["summary"] = NC.train_fold(person, seeds, dict(Y1), kind, prep)
    else:
        raise ValueError(kind)
    info["seconds"] = round(time.time() - t0)
    os.makedirs(f"/v/{dest}done", exist_ok=True)
    json.dump(info, open(f"/v/{dest}done/{kind}_{person}_s{seed}.json", "w"))
    vol.commit()
    return info


@app.function(timeout=3 * 3600, cpu=1)
def orchestrate(jobs):
    calls = [(j, train_job.spawn(*j)) for j in jobs]
    res = []
    for j, c in calls:
        try:
            r = c.get()
            res.append(dict(job=j, ok=True, seconds=r.get("seconds")))
        except Exception as e:
            res.append(dict(job=j, ok=False, error=repr(e)[:400]))
        print(f"[v34-train {time.strftime('%H:%M:%S')}] {res[-1]}", flush=True)
    return res


@app.local_entrypoint()
def main(jobs: str, wait: int = 0):
    jj = json.loads(jobs)
    if wait:
        print(orchestrate.remote(jj))
    else:
        call = orchestrate.spawn(jj)
        print("orchestrator", call.object_id, len(jj), "jobs", flush=True)
