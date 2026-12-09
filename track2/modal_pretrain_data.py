"""Modal CPU fan-out that builds the external pretraining corpus on a Modal Volume.

  modal run track2/modal_pretrain_data.py --datasets dreyer2023,lee2019 [--subjects 1,2] [--force]

One container per (dataset, subject): download from the publisher (MOABB / OpenNeuro S3 /
TU Berlin), preprocess like PROTEUS (track2/pretrain_prep.py), and write
/corpus/<dataset>/<subject>.npz to the Volume `pnpl-track2-pretrain`. Raw downloads live in the
container's ephemeral disk only. A summary is written to /tmp/pretrain_data_<datasets>.json.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
vol = modal.Volume.from_name("pnpl-track2-pretrain", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    # pinned to what the image held when the corpus was rebuilt and compared person by person (13 Nov 2026)
    .pip_install("moabb==1.7.2", "mne==1.13.2", "mne-bids==0.19.0", "numpy==2.5.4", "scipy==1.18.1", "pandas==3.0.6",
                 "pooch==1.9.0", "h5py==3.16.0", "edfio==0.4.18", "pymatreader==1.3.2", "requests==2.34.2", "boto3==1.43.114",
                 "scikit-learn==1.9.1", "pyriemann==0.12", "tqdm==4.70.1")
    .env({"MNE_DATA": "/tmp/mne_data", "MNE_LOGGING_LEVEL": "ERROR"})
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-pretrain-data", image=image)


@app.function(cpu=2, memory=24576, timeout=3 * 3600, volumes={"/vol": vol}, retries=1)
def prep_one(name, subject, force=False, root="corpus"):
    import os
    import shutil
    import numpy as np
    from track2.pretrain_prep import prep
    out = f"/vol/{root}/{name}/{subject:03d}.npz"      # root: "corpus" (shipped) or "<prefix>corpus" (a rebuild)
    if os.path.exists(out) and not force:
        with np.load(out) as z:
            return dict(name=name, subject=subject, n=int(len(z["y"])), cached=True)
    os.makedirs("/tmp/mne_data", exist_ok=True)
    t0 = time.time()
    r = prep(name, subject)
    shutil.rmtree("/tmp/mne_data", ignore_errors=True)
    if r is None:
        return dict(name=name, subject=subject, n=0, seconds=time.time() - t0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, **r)
    vol.commit()
    return dict(name=name, subject=subject, n=int(len(r["y"])), counts=np.bincount(r["y"]).tolist(),
                streams=int(len(set(r["stream"].tolist()))), n_real=int(r["real"].sum()),
                n_src=int(r["n_src"]), seconds=time.time() - t0)


KNOWN_MISSING = {("shin2018wg", 17)}   # the publisher's archive for this person cannot be read (also in the shipped corpus)


@app.function(cpu=1, memory=2048, timeout=600)
def list_subjects(name):
    from track2.pretrain_prep import subjects
    return subjects(name)


@app.local_entrypoint()
def main(datasets: str, subjects: str = "", force: bool = False, root: str = "corpus"):
    names = datasets.split(",")
    args = []
    for n in names:
        subs = [int(s) for s in subjects.split(",")] if subjects else list_subjects.remote(n)
        args += [(n, s, force, root) for s in subs]
    t0 = time.time()
    res = list(prep_one.starmap(args, return_exceptions=True))
    # the publishers' servers time out or refuse (403) now and then when 400 containers download at once: the people
    # that failed are prepared again one at a time after a pause, up to three rounds (finished people are kept)
    for rnd in range(3):
        todo = [i for i, r in enumerate(res) if isinstance(r, Exception) and tuple(args[i][:2]) not in KNOWN_MISSING]
        if not todo:
            break
        print(f"retry round {rnd + 1}: {[args[i][:2] for i in todo]}", flush=True)
        time.sleep(120 * (rnd + 1))
        for i in todo:
            try:
                res[i] = prep_one.remote(*args[i])
            except Exception as e:      # noqa: BLE001  (kept and reported below)
                res[i] = e
    ok = [r for r in res if not isinstance(r, Exception)]
    for a, r in zip(args, res):
        if isinstance(r, Exception):
            print("ERROR", a, repr(r)[:600])
    for n in names:
        rs = [r for r in ok if r["name"] == n]
        print(f"{n}: {len(rs)} subjects ok, {sum(r['n'] for r in rs)} windows, "
              f"{sum(r.get('seconds', 0) for r in rs) / 3600:.2f} CPU-container-h")
    json.dump(dict(results=ok, errors=[str(a) for a, r in zip(args, res) if isinstance(r, Exception)],
                   wall=time.time() - t0), open(f"/tmp/pretrain_data_{'_'.join(names)}.json", "w"))
    # fail loudly: every person must be prepared, except those whose source file has never been available
    bad = [a[:2] for a, r in zip(args, res) if isinstance(r, Exception) and tuple(a[:2]) not in KNOWN_MISSING]
    if bad:
        raise SystemExit(f"corpus incomplete, failed: {bad}")
