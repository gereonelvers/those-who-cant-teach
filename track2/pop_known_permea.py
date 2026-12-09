"""Person-conditioned networks trained for an unknown delivery order (known-person study, variant "pe").

The swap analysis (reports/track2/known-order.json) shows that for recognised people the person-conditioned
networks lose about 1.5 points under a random permutation of a session's windows through their causal Euclidean
alignment alone: they were trained on windows aligned in recording order. Here every training window appears
twice: aligned in recording order, and aligned under a random permutation of its session (a pseudo-session
"<session>p" with random onsets, so track2.v15_core.final_train is used unchanged). Epochs are unchanged, so the
number of gradient steps doubles.

  modal run --detach track2/pop_known_permea.py::train_pe --split S1k2      # volume pnpl-track2-known /<split>/v15pe/
  modal run --detach track2/pop_known_permea.py::train_pe --split ALL       # production networks, all released windows
  .venv/bin/python -m track2.pop_known_permea build S1k2                 # variants e-v22pe, f-v15pe -> /<split>/pkg/
  modal run --detach track2/pop_known_modal.py::run --split S1k2 --variants e-v22pe,f-v15pe
"""
import json
import sys
import time
from pathlib import Path

try:
    from track2.pop_known_modal import (app, vol, VOL, _train_rows, V15_BASE, V15_NSEED, V15_GROUP)
except ModuleNotFoundError:      # the package venv has no modal: only `build` and `doubled` are usable there
    app = None

ROOT = Path(__file__).resolve().parents[1]


def doubled(X, meta, seed=12345):
    """Rows twice: as they are, and as pseudo-sessions whose order within the session is random."""
    import numpy as np
    rng = np.random.default_rng(seed)
    m2 = {}
    for k, v in meta.items():
        v = np.asarray(v)
        if k == "session":
            m2[k] = np.concatenate([v.astype("U8"), np.char.add(v.astype("U8"), "p")])
        elif k == "start":
            m2[k] = np.concatenate([v, rng.random(len(v))])
        elif k == "run":
            m2[k] = np.concatenate([v, np.zeros_like(v)])
        else:
            m2[k] = np.concatenate([v, v])
    return np.concatenate([X, X]), m2


if app is not None:
    @app.function(gpu="A10G", timeout=5 * 3600, cpu=4, memory=32768, volumes={VOL: vol}, retries=1)
    def v15_fit_pe(split, model, seeds, dest=None):
        """dest: folder of the volume to write to (default: the split's own; a prefixed rebuild of the production
        networks, split "ALL", uses "<prefix>ALL" so that the shipped /ALL/v15pe is never reused or overwritten)."""
        import io
        import os
        import torch
        from track2 import v15_core as v
        path = f"{VOL}/{dest or split}/v15pe/{model}-s{'-'.join(map(str, seeds))}.pt"
        vol.reload()
        if os.path.exists(path):
            return f"{path} cached"
        torch.backends.cudnn.benchmark = True
        t0 = time.time()
        if split == "ALL":           # production: all released windows (as track2.v15_modal.final_job)
            from track2.deep_common import load
            from track2.pop_known_modal import DATA_REMOTE
            X, meta, ch, _ = load(DATA_REMOTE)
            n = len(X)
        else:
            X, meta, ch, n = _train_rows(split)
        X2, meta2 = doubled(X, meta)
        r = v.final_train(model, X2, meta2, ch, seeds, "cuda")
        r.update(seconds=time.time() - t0, split=split, n_train=n, perm_ea=True, gpu=torch.cuda.get_device_name(0))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        buf = io.BytesIO()
        torch.save(r, buf)
        open(path, "wb").write(buf.getvalue())
        vol.commit()
        return f"{path} {r['seconds']:.0f}s"


    @app.function(timeout=8 * 3600, cpu=1)
    def orchestrate_pe(jobs):
        calls = [(a, v15_fit_pe.spawn(*a)) for a in jobs]
        out = []
        for a, c in calls:
            try:
                out.append(str(c.get())[:300])
            except Exception as e:
                out.append(f"FAILED {str(a)[:120]}: {e!r}"[:600])
            print(out[-1], flush=True)
        return out


    @app.local_entrypoint()
    def train_pe(split: str = "S1k2", dest: str = ""):
        jobs = []
        for m in V15_NSEED:
            for s in V15_BASE:
                seeds = [V15_BASE[s] + i for i in range(V15_NSEED[m])]
                jobs += [(split, m, seeds[i:i + V15_GROUP[m]], dest or None) for i in range(0, len(seeds), V15_GROUP[m])]
        call = orchestrate_pe.spawn(jobs)
        print("orchestrator call", call.object_id, len(jobs), "jobs", flush=True)


def build(split):
    """Fetch /<split>/v15pe, export pcond-pe.pt, build e-v22pe (v22 design) and f-v15pe (v15 design), upload."""
    from track2 import pop_known_build as kb
    from track2 import reproduce as rp
    out = ROOT / "artifacts/track2/known" / split
    (out / "v15pe").mkdir(parents=True, exist_ok=True)
    kb.run([kb.MODAL, "volume", "get", "--force", kb.VOL, f"/{split}/v15pe/", out])
    pc = out / "pcond-pe.pt"
    if not pc.exists():
        for m, n in kb.V15_SEEDS.items():
            assert len(list((out / "v15pe").glob(f"{m}-s*.pt"))) == n, f"v15pe {m}: files missing"
        kb.run([kb.PY, "-m", "track2.v15_final", "export", out / "v15pe", pc, rp.V15_SPEC])
        kb.run([kb.PY, "-m", "track2.v15_final", "verify", out / "v15pe", pc])
    files = kb.exports(split, out)
    files["pcond2"] = pc
    kb.DESIGN = {"e-v22pe": "pnpl-proteus-gated-v22", "f-v15pe": "pnpl-proteus-gated-v15-cal"}
    built = kb.build(split, out, files)
    for variant, z in built.items():
        kb.run([kb.MODAL, "volume", "put", "--force", kb.VOL, z, f"/{split}/pkg/{variant}.zip"])
    print(json.dumps({k: str(v) for k, v in built.items()}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
