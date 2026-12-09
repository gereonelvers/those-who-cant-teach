"""Modal fan-out for the Track 2 deep pilot: one GPU container per (config, LOSO fold).

  modal run track2/modal_deep.py --jobs '[{"name":"eegnet-ea","cfg":{"model":"eegnet"},"seeds":[0,1,2]}]'

Each job runs all 10 folds in parallel (A10G by default) and writes
reports/track2/deep-probs-<name>.json locally. GPU seconds are summed into
reports/track2/deep-modal-ledger.json for the cost estimate.

Every fold result (LOSO probabilities, or the final blob) is also written to the Modal volume
pnpl-track2-deep as /runs/<job name>/<fold>.json (+ .pt), and finished folds are skipped on a
re-run, so `modal run --detach` survives a dropped client; track2/reproduce.py (fetch_run)
rebuilds the local outputs from the volume.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"

HF = Path.home() / ".cache/huggingface/hub"
image = (
    modal.Image.debian_slim(python_version="3.13")
    # versions pinned to the local .venv (reports/track2/environment.json) for the reproducibility audit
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
if (HF / "models--brain-bzh--reve-large").is_dir():  # REVE-Large runs only (xsub-v10-revel)
    image = image.add_local_dir(HF / "models--brain-bzh--reve-large", "/hf/hub/models--brain-bzh--reve-large")
app = modal.App("pnpl-track2-deep", image=image)

# Final blobs are also written here (/runs/<job>/<fold>.pt; untagged calls: the legacy path below):
#   modal volume get pnpl-track2-deep /<model>-<fold>-s<seeds>.pt artifacts/track2/deep-pilot/<name>.pt
vol = modal.Volume.from_name("pnpl-track2-deep", create_if_missing=True)

RUNS = "/vol/runs"


def _fold_key(fold):
    return fold.replace(":", "_").replace("+", "_")


def _cached(tag, fold):
    """Finished result of (job tag, fold) on the volume, or None."""
    import os
    if not tag:
        return None
    vol.reload()
    j = f"{RUNS}/{tag}/{_fold_key(fold)}.json"
    if not os.path.exists(j):
        return None
    out = dict(json.load(open(j)), cached=True)  # not re-billed in the ledger
    if os.path.exists(j[:-5] + ".pt"):
        out["blob"] = open(j[:-5] + ".pt", "rb").read().hex()
    return out


def _persist(tag, fold, out, blob=None):
    import os
    if not tag:
        return
    os.makedirs(f"{RUNS}/{tag}", exist_ok=True)
    key = f"{RUNS}/{tag}/{_fold_key(fold)}"
    if blob is not None:
        open(key + ".pt", "wb").write(blob)
    json.dump({k: v for k, v in out.items() if k != "blob"}, open(key + ".json", "w"))
    vol.commit()


PRICE = {"A10G": 1.10, "L4": 0.80, "A100": 2.10, "A100-80GB": 2.50, "T4": 0.59, "H100": 3.95}


@app.function(gpu="A10G", timeout=3600, cpu=4, memory=16384, volumes={"/vol": vol})
def cnn_fold(cfg, fold, seeds, tag=""):
    if (hit := _cached(tag, fold)) is not None:
        return hit
    import numpy as np
    import torch
    from track2.deep_common import load
    from track2.deep_cnn import run_fold
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, _, _ = load(DATA_REMOTE)
    final = fold == "ALL" or fold.startswith("EXCL:")
    if fold.startswith("EXCL:"):  # train on everyone except the listed people (prior from them only)
        keep = ~np.isin(meta["subject"], fold[5:].split("+"))
        X, meta = X[keep], {k: v[keep] for k, v in meta.items()}
    r = run_fold(cfg, None if final else fold, seeds, "cuda", X, meta, log=lambda s: None)
    out = dict(fold=fold, idx=r["idx"].tolist(), P={k: v.tolist() for k, v in r["P"].items()},
               seconds=time.time() - t0)
    if final:
        import io
        buf = io.BytesIO()
        torch.save(dict(cfg=cfg, seeds=seeds, prior=r["prior"],
                        people=sorted(set(meta["subject"].tolist())),
                        states=[m.state_dict() for m in r["models"]], gpu=torch.cuda.get_device_name(0)), buf)
        if not tag:  # legacy location (untagged calls); tagged runs go to /runs/<tag>/ only, so a rebuild
            key = f"{cfg.get('model')}-{fold.replace(':', '_').replace('+', '_')}-s{'_'.join(map(str, seeds))}"
            with open(f"/vol/{key}.pt", "wb") as f:  # never overwrites an earlier run's blob
                f.write(buf.getvalue())
            vol.commit()
        out = dict(fold=fold, seconds=time.time() - t0, blob=buf.getvalue().hex())
        _persist(tag, fold, out, buf.getvalue())
    else:
        _persist(tag, fold, out)
    return out


@app.function(gpu="A10G", timeout=3 * 3600, cpu=4, memory=32768, volumes={"/vol": vol})
def reve_fold(cfg, fold, seeds, tag=""):
    if (hit := _cached(tag, fold)) is not None:
        return hit
    import torch
    from track2.deep_common import load
    from track2.deep_reve import run_fold
    t0 = time.time()
    import numpy as np
    X, meta, ch, sf = load(DATA_REMOTE)
    final = fold == "ALL" or fold.startswith("EXCL:")
    if fold.startswith("EXCL:"):  # train on everyone except the listed people (prior from them only)
        keep = ~np.isin(meta["subject"], fold[5:].split("+"))
        X, meta = X[keep], {k: v[keep] for k, v in meta.items()}
    if final:
        cfg = {**cfg, "return_state": True}
    r = run_fold(cfg, None if final else fold, seeds, "cuda", X, meta, ch, log=print)
    out = dict(fold=fold, idx=r["idx"].tolist(), P={k: v.tolist() for k, v in r["P"].items()},
               seconds=time.time() - t0)
    if final:
        import io
        buf = io.BytesIO()
        torch.save(dict(cfg=cfg, seeds=seeds, prior=r["prior"], ch_names=ch, states=r["state"],
                        people=sorted(set(meta["subject"].tolist())), gpu=torch.cuda.get_device_name(0)), buf)
        out = dict(fold=fold, seconds=time.time() - t0, blob=buf.getvalue().hex())
        _persist(tag, fold, out, buf.getvalue())
    else:
        _persist(tag, fold, out)
    return out


def ledger(name, gpu, seconds):
    import fcntl
    p = ROOT / "reports/track2/deep-modal-ledger.json"
    with open(ROOT / "reports/track2/.deep-modal-ledger.lock", "w") as lock:  # parallel jobs (reproduce.py)
        fcntl.flock(lock, fcntl.LOCK_EX)
        L = json.load(open(p)) if p.exists() else []
        L.append(dict(name=name, gpu=gpu, gpu_seconds=seconds, est_usd=seconds / 3600 * PRICE[gpu],
                      when=time.strftime("%Y-%m-%d %H:%M")))
        json.dump(L, open(p, "w"), indent=1)
    return sum(x["est_usd"] for x in L)


PEOPLE = [f"P{i:02d}" for i in range(1, 11)]


@app.local_entrypoint()
def main(jobs: str, kind: str = "cnn", gpu: str = "A10G", folds: str = ""):
    """Runs in modal's own Python (no numpy): dumps raw fold outputs to /tmp/deep_raw_<name>.json;
    then `.venv/bin/python -m track2.deep_run --collect <name>` scores them."""
    jobs = json.loads(jobs)
    fold_list = folds.split(",") if folds else PEOPLE
    fn = (cnn_fold if kind == "cnn" else reve_fold).with_options(gpu=gpu)
    args = [(j["cfg"], f, j["seeds"], j["name"]) for j in jobs for f in fold_list]
    t0 = time.time()
    results = list(fn.starmap(args, return_exceptions=True))
    for j_i, j in enumerate(jobs):
        rs = results[j_i * len(fold_list):(j_i + 1) * len(fold_list)]
        ok = [r for r in rs if not isinstance(r, Exception)]
        for r in rs:
            if isinstance(r, Exception):
                print("ERROR", j["name"], repr(r)[:2000])
        secs = sum(r["seconds"] for r in ok if not r.get("cached"))
        total = ledger(j["name"], gpu, secs)
        for r in ok:
            if "blob" in r:  # trained on all ten people
                wdir = ROOT / "artifacts/track2/deep-pilot"
                wdir.mkdir(parents=True, exist_ok=True)
                (wdir / f"{j['name']}.pt").write_bytes(bytes.fromhex(r.pop("blob")))
                print("saved", wdir / f"{j['name']}.pt")
        json.dump(dict(name=j["name"], cfg={**j["cfg"], "seeds": j["seeds"], "gpu": gpu},
                       results=ok, gpu_seconds=secs), open(f"/tmp/deep_raw_{j['name']}.json", "w"))
        print(f"{j['name']}: {len(ok)}/{len(rs)} folds, {secs / 3600:.2f} GPU-h; "
              f"ledger total ${total:.2f}; wall {time.time() - t0:.0f}s")
