"""Run track2/stress_test.py (all scenarios) on a Modal A100, meta["device"] = "cuda" (the live
worker has a GPU), for packages whose deep branches are too slow for a local CPU run. Results are
merged into reports/track2/stress-test.json under "<zip> (cuda)".

  modal run track2/modal_stress_test.py --zips artifacts/track2/pnpl-proteus-xsub-v12.zip,...
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.0", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1", "mne==1.13.2",
                 "safetensors", "huggingface_hub", "threadpoolctl", "benchopt==1.10.0")
    .env({"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf", "PNPL_STRESS_DEVICE": "cuda"})
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", "/repo/data/track2/official/proteus_windows_uv.npz")
    .add_local_dir(Path.home() / ".cache/huggingface/hub/models--brain-bzh--reve-base",
                   "/hf/hub/models--brain-bzh--reve-base")
    .add_local_dir(ROOT / "vendor/competition-main/benchmark_utils", "/repo/vendor/competition-main/benchmark_utils")
    .add_local_file(ROOT / "track2/stress_test.py", "/repo/track2/stress_test.py")
)
app = modal.App("pnpl-track2-stress", image=image)
vol = modal.Volume.from_name("pnpl-track2-timing", create_if_missing=True)


@app.function(gpu="A100", timeout=3600, cpu=8, memory=32768, volumes={"/vol": vol})
def stress(name):
    import subprocess
    Path("/repo/reports/track2").mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "/repo/track2/stress_test.py", f"/vol/{name}.zip"], check=True)
    return json.loads(Path("/repo/reports/track2/stress-test.json").read_text())


@app.local_entrypoint()
def main(zips: str):
    import subprocess
    import os
    import shutil
    import sys
    # Modal client: next to the interpreter running this entrypoint (.venv-modal), else PATH, else ~/.local/bin (audit10 finding)
    modal_bin = next((p for p in (str(Path(sys.executable).parent / "modal"), shutil.which("modal"),
                                  os.path.expanduser("~/.local/bin/modal")) if p and os.path.exists(p)), "modal")
    names = []
    for z in zips.split(","):
        subprocess.run([modal_bin, "volume", "put", "--force", "pnpl-track2-timing", z, f"/{Path(z).name}"], check=True)
        names.append(Path(z).stem)
    path = ROOT / "reports/track2/stress-test.json"
    for res in stress.map(names):
        prev = json.loads(path.read_text()) if path.exists() else {}
        prev.update({f"{k} (cuda)": v for k, v in res.items()})
        path.write_text(json.dumps(prev, indent=1))
        for k, rows in res.items():
            bad = [n for n, r in rows.items() if not r.get("ok") or not r.get("valid")]
            print(k, f"{len(rows) - len(bad)}/{len(rows)} ok", "min agree",
                  min(r.get("agree", 0) for r in rows.values()), bad)
