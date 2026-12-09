"""GPU path of `track2.reproduce compare`: stream every released window through a package ZIP on a
Modal A10G (meta["device"] = "cuda", budget off), one window at a time in worker order with a fresh
deep copy and reset_state() per participant x session stream, exactly like the CPU path in
reproduce.py. Returns the per-window class probabilities; reproduce.py compares them.

  modal run track2/modal_compare.py --zips a.zip,b.zip --out /tmp/pnpl-compare.json

InceptionMI takes about 2 s per window on a CPU, so the CPU path needs hours per package.
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.13")
    # the inference stack of the stress test (track2/modal_stress_test.py)
    .pip_install("torch==2.14.0", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1", "mne==1.13.2",
                 "safetensors==0.8.0", "huggingface_hub==1.32.0", "threadpoolctl", "benchopt==1.10.0")
    .env({"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf", "PNPL_BUDGET_OFF": "1"})
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", "/repo/data/track2/official/proteus_windows_uv.npz")
    .add_local_dir(Path.home() / ".cache/huggingface/hub/models--brain-bzh--reve-base",
                   "/hf/hub/models--brain-bzh--reve-base")
    .add_local_dir(ROOT / "vendor/competition-main/benchmark_utils", "/repo/vendor/competition-main/benchmark_utils")
    .add_local_file(ROOT / "track2/deep_common.py", "/repo/track2/deep_common.py")
)
app = modal.App("pnpl-track2-compare", image=image)
vol = modal.Volume.from_name("pnpl-track2-timing", create_if_missing=True)


@app.function(gpu="A10G", timeout=3 * 3600, cpu=4, memory=32768, volumes={"/vol": vol})
def stream(key):
    import os
    vol.reload()
    if os.path.exists(f"/vol/compare/{key}.json"):  # keyed by the ZIP's sha256: safe to reuse
        return dict(json.load(open(f"/vol/compare/{key}.json")), cached=True)
    import copy
    import importlib.util
    import sys
    import tempfile
    import time
    import zipfile
    import numpy as np
    sys.path[:0] = ["/repo", "/repo/track2", "/repo/vendor/competition-main"]
    from deep_common import load, order_key, seg_session
    t0 = time.time()
    X, meta, ch, sf = load("/repo/data/track2/official/proteus_windows_uv.npz")
    order, seg = order_key(meta), seg_session(meta)
    tmp = Path(tempfile.mkdtemp())
    zipfile.ZipFile(f"/vol/compare/{key}.zip").extractall(tmp)
    spec = importlib.util.spec_from_file_location("pnpl_cmp", tmp / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.Solver.__new__(mod.Solver).load_model(dict(sfreq=sf, ch_names=ch, n_chans=len(ch), n_times=480,
                                                           n_classes=3, device="cuda", submission_dir=tmp))
    proba, last = np.empty((len(X), 3)), None
    for i in order:
        if seg[i] != last:
            c = copy.deepcopy(model)
            c.reset_state()
            last = seg[i]
        proba[i] = c.decision(X[i:i + 1])[0]
    out = dict(key=key, proba=proba.tolist(), classes=model.classes.tolist(), seconds=time.time() - t0)
    json.dump(out, open(f"/vol/compare/{key}.json", "w"))
    vol.commit()
    return out


@app.local_entrypoint()
def main(zips: str, out: str):
    import hashlib
    import os
    import shutil
    import subprocess
    import sys
    # Modal client: next to the interpreter running this entrypoint (.venv-modal), else PATH, else ~/.local/bin (audit10 finding)
    modal_bin = next((p for p in (str(Path(sys.executable).parent / "modal"), shutil.which("modal"),
                                  os.path.expanduser("~/.local/bin/modal")) if p and os.path.exists(p)), "modal")
    keys = []
    for z in zips.split(","):
        key = f"{Path(z).stem}-{hashlib.sha256(Path(z).read_bytes()).hexdigest()[:16]}"
        subprocess.run([modal_bin, "volume", "put", "--force", "pnpl-track2-timing", z, f"/compare/{key}.zip"], check=True)
        keys.append(key)
    res = {}
    for r in stream.map(keys):
        res[r["key"]] = r
        print(r["key"], f"{r['seconds']:.0f}s", flush=True)
    secs = sum(r["seconds"] for r in res.values() if not r.get("cached"))
    json.dump(dict(zips=zips.split(","), keys=keys, results=res, gpu_seconds=secs), open(out, "w"))
    print(f"{secs / 3600:.2f} A10G-hours")
