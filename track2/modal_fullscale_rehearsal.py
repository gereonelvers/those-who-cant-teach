"""Full-scale dress rehearsal of a shipped Track 2 ZIP under the sealed contract.

The released 14 session streams are replicated `reps` times (distinct stream ids), giving a pass of
sealed size (8 reps = 112 streams, 21,240 windows). The package runs through the organizers' own
`benchmark_utils.streaming.predict_streams` (deepcopy + reset_state per stream, B = 1) with the
inference budget ON, exactly as on the worker. Recorded per stream: ms/window, CUDA memory, RSS,
budget tier; and whether every replica of a stream gets the same predictions as the first replica
(state isolation + nothing dropped). Optional `stall_s`: sleep that long once at window
`stall_at` to emulate a transient worker hiccup.

  modal run track2/modal_fullscale_rehearsal.py --name pnpl-proteus-gated-v15-cal --reps 8
  modal run track2/modal_fullscale_rehearsal.py --name pnpl-proteus-gated-v15-cal --reps 2 \
      --stall-at 60 --stall-s 15 --tag stall15

The ZIP must be on the Modal volume pnpl-track2-timing (modal_package_timing.py puts it there).
Results are merged into reports/track2/fullscale-rehearsal.json under "<name>/<tag>".
"""
import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.0", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1", "mne==1.13.2",
                 "safetensors", "huggingface_hub", "threadpoolctl", "benchopt==1.10.0", "psutil")
    .env({"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf"})
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_dir(Path.home() / ".cache/huggingface/hub/models--brain-bzh--reve-base",
                   "/hf/hub/models--brain-bzh--reve-base")
    .add_local_dir(ROOT / "vendor/competition-main/benchmark_utils", "/harness/benchmark_utils")
)
app = modal.App("pnpl-track2-fullscale", image=image)
vol = modal.Volume.from_name("pnpl-track2-timing", create_if_missing=True)


@app.function(gpu="A100", timeout=3 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def rehearse(name, reps=8, stall_at=-1, stall_s=0.0, slow_ms=0.0, slow_until=0, order_mode="chrono", order_seed=0, cfg_override=None, vol_tag=None):
    import importlib.util
    import sys
    import tempfile
    import zipfile

    import numpy as np
    import psutil
    import torch
    sys.path.insert(0, "/harness")
    from benchmark_utils.streaming import predict_streams

    d = np.load(DATA_REMOTE)
    X, y, subj, ses = d["X"], d["y"], d["subject"], d["session"]
    run = d["run"].astype(int)
    order = np.lexsort((d["start"], run, ses, subj))
    # order_mode: how windows are ordered WITHIN a session stream (the organizers no longer guarantee chronology):
    #   chrono = runs by run number, windows by onset; shuffle = random permutation of the stream's windows;
    #   runshuffle = random order of runs, chronological inside; task = runs grouped by task name, chronological inside;
    #   reverse = reverse chronological; bylabel = sorted by class (worst case for balancing)
    def make_order(seed):
        """Window order of one pass: chronological, or re-ordered within each session stream (see order_mode)."""
        order = np.lexsort((d["start"], run, ses, subj))
        if order_mode == "chrono":
            return order
        rng = np.random.default_rng(seed)
        sid = np.char.add(np.char.add(subj[order].astype(str), "|"), ses[order].astype(str))
        new = []
        for s_ in dict.fromkeys(sid.tolist()):
            idx = order[sid == s_]
            if order_mode == "shuffle":
                idx = rng.permutation(idx)
            elif order_mode == "reverse":
                idx = idx[::-1]
            elif order_mode == "bylabel":
                idx = idx[np.argsort(d["y"][idx], kind="stable")]
            elif order_mode == "task":
                idx = idx[np.lexsort((d["start"][idx], d["task"][idx].astype(str)))]
            elif order_mode == "runshuffle":
                runs = rng.permutation(np.unique(run[idx]))
                idx = np.concatenate([idx[run[idx] == r] for r in runs])
            new.append(idx)
        return np.concatenate(new)

    orders = [make_order(order_seed + r) for r in range(reps)]
    order = orders[0]
    seg = np.char.add(np.char.add(subj[order].astype(str), "|"), ses[order].astype(str))
    rec = np.char.add(np.char.add(seg, "|"), run[order].astype(str))
    if order_mode != "chrono":
        rec = np.char.add(np.char.add(seg, "|w"), np.arange(len(order)).astype(str))
    onset = d["start"][order]
    n1 = len(order)

    tmp = Path(tempfile.mkdtemp())
    zipfile.ZipFile(f"/vol/{name}.zip").extractall(tmp)
    spec = importlib.util.spec_from_file_location("pkg", tmp / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = dict(sfreq=120., n_classes=3, device="cuda", ch_names=[str(c) for c in d["ch_names"]],
                n_chans=41, n_times=480, submission_dir=tmp)
    t_start = time.time()
    model = mod.Solver.__new__(mod.Solver).load_model(meta)
    t_load = time.time() - t_start
    if cfg_override:      # experiment switch: config keys read at step / reset time (e.g. bal_step, min_step, insession)
        model.cfg.update(cfg_override)
    proc = psutil.Process()
    log = []
    state = dict(n=0, last=None, t_stream=time.perf_counter(), n_stream=0)

    def loader():
        for r in range(reps):
            order_r = orders[r]
            for j in range(n1):
                i = order_r[j]
                sid = f"r{r}|{seg[j]}"
                if sid != state["last"]:
                    if state["last"] is not None:
                        now = time.perf_counter()
                        b = model.budget
                        log.append(dict(stream=state["last"], n=state["n_stream"],
                                        ms=round(1000 * (now - state["t_stream"]) / max(state["n_stream"], 1), 1),
                                        cuda_alloc_mb=round(torch.cuda.memory_allocated() / 2**20),
                                        cuda_reserved_mb=round(torch.cuda.memory_reserved() / 2**20),
                                        rss_mb=round(proc.memory_info().rss / 2**20),
                                        tier=b.tier, dropped=list(b.order[:b.tier]),
                                        elapsed_s=round(time.time() - t_start)))
                        if len(log) % 14 == 0:
                            print(json.dumps(log[-1]), flush=True)
                        state["t_stream"], state["n_stream"] = now, 0
                    state["last"] = sid
                if state["n"] == stall_at and stall_s > 0:
                    print(f"[rehearsal] stalling {stall_s}s at window {state['n']}", flush=True)
                    time.sleep(stall_s)
                if slow_ms > 0 and state["n"] < slow_until:
                    time.sleep(slow_ms / 1000.)
                state["n"] += 1
                state["n_stream"] += 1
                yield (torch.as_tensor(X[i:i + 1]).to("cuda"), y[i:i + 1],
                       dict(stream_id=np.array([sid]), record_id=np.array([f"r{r}|{rec[j]}"]),
                            onset=np.array([onset[j]])))

    y_true, y_pred, info = predict_streams(model, loader())
    total = time.time() - t_start
    y_pred = np.asarray(y_pred).reshape(reps, n1)
    y_true = np.asarray(y_true).reshape(reps, n1)
    agree = [float((y_pred[r] == y_pred[0]).mean()) for r in range(reps)]
    acc = [float((y_pred[r] == y_true[r]).mean()) for r in range(reps)]
    b = model.budget
    out = dict(name=name, gpu=torch.cuda.get_device_name(0), reps=reps, windows=int(reps * n1),
               load_s=round(t_load, 1), total_s=round(total), ms_per_window=round(1000 * total / (reps * n1), 1),
               final_tier=b.tier, dropped=list(b.order[:b.tier]), replica_agreement_with_first=agree,
               replica_in_sample_acc=acc, stall_at=stall_at, stall_s=stall_s, slow_ms=slow_ms,
               slow_until=slow_until, streams=log, pred_first=y_pred[0].astype(int).tolist(),
               order_mode=order_mode, order_seed=order_seed, order_first=[int(i) for i in order],
               pred_all=y_pred.astype(int).tolist(), order_all=[[int(i) for i in o] for o in orders], cfg_override=cfg_override)
    if vol_tag:   # detached runs: the result is also written to the volume (survives a dropped client)
        import os
        os.makedirs("/vol/rehearsal", exist_ok=True)
        with open(f"/vol/rehearsal/{name}__{vol_tag}.json", "w") as f:
            json.dump(out, f)
        vol.commit()
    return out


@app.function(timeout=6 * 3600, cpu=1)
def orchestrate(args):
    """Runs in the cloud: fans the rehearsal jobs out, so a detached batch survives the local client going away."""
    out = []
    for r in rehearse.starmap(args, return_exceptions=True):
        out.append("finished" if isinstance(r, dict) else f"FAILED {r!r}")
        print(out[-1], flush=True)
    return out


@app.local_entrypoint()
def batch(jobs: str):
    """Detached fan-out: modal run --detach track2/modal_fullscale_rehearsal.py::batch --jobs '<json list>'.
    Each job: {name, reps, order_mode, order_seed, cfg, tag}; results land on the volume pnpl-track2-timing under
    /rehearsal/<name>__<tag>.json (fetch: modal volume get pnpl-track2-timing /rehearsal .cache/track2/)."""
    J = json.loads(Path(jobs[1:]).read_text() if jobs.startswith("@") else jobs)
    args = [(j["name"], j.get("reps", 1), -1, 0.0, 0.0, 0, j.get("order_mode", "chrono"), j.get("order_seed", 0),
             j.get("cfg"), j["tag"]) for j in J]
    call = orchestrate.spawn(args)      # one remote orchestrator = the last triggered function, kept alive when detached
    print("orchestrator call", call.object_id, flush=True)


@app.local_entrypoint()
def main(name: str = "pnpl-proteus-gated-v15-cal", reps: int = 8, stall_at: int = -1, stall_s: float = 0.0,
         slow_ms: float = 0.0, slow_until: int = 0, tag: str = "base", order_mode: str = "chrono", order_seed: int = 0, cfg: str = ""):
    r = rehearse.remote(name, reps, stall_at, stall_s, slow_ms, slow_until, order_mode, order_seed, json.loads(cfg) if cfg else None)
    one = ROOT / ".cache/track2/rehearsal"          # one file per run as well (safe with concurrent runs)
    one.mkdir(parents=True, exist_ok=True)
    (one / f"{name}__{tag}.json").write_text(json.dumps(r))
    out = ROOT / "reports/track2/fullscale-rehearsal.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev[f"{name}/{tag}"] = r
    out.write_text(json.dumps(prev, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ("streams", "pred_first", "pred_all", "order_all", "order_first")}, indent=1))
    print("streams with tier > 0:", [s["stream"] for s in r["streams"] if s["tier"] > 0][:5])
    print("cuda_alloc first/last:", r["streams"][0]["cuda_alloc_mb"], r["streams"][-1]["cuda_alloc_mb"],
          "rss first/last:", r["streams"][0]["rss_mb"], r["streams"][-1]["rss_mb"])
