"""Modal fan-out for the population decoder search (track2/pop_net.py): one A10G container per
(job, LOSO fold), the job's seeds in parallel processes on that GPU; with --packed, one container
per job running all its (fold, seed) trainings in a process pool.

  modal run track2/pop_modal.py::main --jobs '[{"name":"dual-s0","cfg":{},"seeds":[0,1,2]}]' --raw-dir <dir>
  .venv/bin/python -m track2.pop_collect --raw-dir <dir>

Every fold result is written to the Modal volume pnpl-track2-pop (/runs/<name>/<fold>.json) and
finished folds are skipped on a re-run. The local entrypoint (modal's own Python, no numpy) dumps
<raw-dir>/<name>.json; track2/pop_collect.py scores it and writes
reports/track2/deep-probs-pop-<name>.json and reports/track2/pop-search.json.

est_usd in the dumps is GPU list price x seconds inside the function only. The Modal bill of the
search (`modal billing report --for today --show-resources`, app pnpl-track2-pop) was about 1.45x
that: container start-up, CPU and memory are billed on top.

  modal run track2/pop_modal.py::timing --cfg '<json>' --n-models 12   # streaming inference cost

Follow-up (tri3 as the teacher of the in-session head), job groups of track2/pop_jobs.py:
  .venv/bin/python -m track2.pop_jobs known-S1k2 known-S1k3 known-SCH final-fit feats determinism > jobs.json
  modal run track2/pop_modal.py::main --jobs @jobs.json --raw-dir <dir> \
      --weights-dir artifacts/track2/pop/final --feats-dir .cache/track2/pop-feats [--force]
  modal run track2/pop_modal.py::plain            # verify + time track2/pop_plain.py (A10G, 1 CPU thread)
Folds besides the ten people: "SPLIT:S1k2", "SPLIT:S1k3", "SPLIT:SCH" (known-person splits), "ALL"
(final fit on all ten people; blob <weights-dir>/<job>.pt and /vol/runs/<job>/ALL.pt) and
"EXCL:P04+P09" (fit without those people, who are the test rows; blob as for "ALL").
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"
SCH_REMOTE = "/data/proteus_scherer_uv.npz"   # track2/seen_data.py build: PROTEUS rows, then Scherer 2015
image = (
    modal.Image.debian_slim(python_version="3.13")
    # pinned to what the image resolved to when the shipped teacher was trained and rebuilt bit for bit (13 Nov 2026)
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.4", "scipy==1.18.1", "scikit-learn==1.9.1", "mne==1.13.2")
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
)
if (ROOT / "data/track2/seen/proteus_scherer_uv.npz").exists():
    image = image.add_local_file(ROOT / "data/track2/seen/proteus_scherer_uv.npz", SCH_REMOTE)
if (ROOT / ".cache/track2/pop-cov/cov_nested.npz").exists():   # track2/pop_cov.py (cfg sw / poe)
    image = image.add_local_file(ROOT / ".cache/track2/pop-cov/cov_nested.npz", "/data/pop_cov_nested.npz")
image = image.add_local_python_source("track2")
app = modal.App("pnpl-track2-pop", image=image)
vol = modal.Volume.from_name("pnpl-track2-pop", create_if_missing=True)
ext_vol = modal.Volume.from_name("pnpl-track2-pretrain")
PRICE = {"A10G": 1.10, "L4": 0.80, "T4": 0.59, "A100": 2.10, "L40S": 1.95, "H100": 3.95}
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]


def _local_corpus(cfg, corpus="aligned"):
    """Copy the aligned external corpus from the volume to local disk (memory-mapped by the workers).
    corpus: its folder on the volume pnpl-track2-pretrain ("aligned" = the files the shipped teacher was trained on;
    "<prefix>aligned" = a corpus rebuilt from fresh downloads by `reproduce corpus --prefix <prefix>`)."""
    import os
    import shutil
    if not (cfg.get("ext") or cfg.get("recol_ext")):
        return f"/ext/{corpus}"
    os.makedirs("/tmp/corpus", exist_ok=True)
    for f in ("sup1_X.npy", "sup1_meta.npz", "sup1_info.json"):
        if not os.path.exists(f"/tmp/corpus/{f}"):
            shutil.copy(f"/ext/{corpus}/{f}", f"/tmp/corpus/{f}")
    return "/tmp/corpus"


def _key(fold):
    return fold.replace(":", "_").replace("+", "_")


def _fit(fold):
    """Folds whose trained models are a deliverable (blob returned to the client)."""
    return fold == "ALL" or fold.startswith("EXCL:")


def _data(fold):
    """-> X, meta, held_out for run_fold. "ALL": final fit on the ten PROTEUS people (held_out None);
    "SPLIT:SCH": PROTEUS + Scherer day 1 for training, Scherer day 2 = test (the simulator's split)."""
    from track2 import deep_common
    if fold == "SPLIT:SCH":
        X, meta, _, _ = deep_common.load(SCH_REMOTE)
        deep_common.KNOWN_SPLITS["SCH"] = [(f"S{i:02d}", "2") for i in range(1, 10)]
        return X, meta, fold
    X, meta, _, _ = deep_common.load(DATA_REMOTE)
    return X, meta, (None if fold == "ALL" else fold)


def _blobs(name, fold):
    """Binary side files of a finished fold on the volume, hex-encoded: states (.pt), features (.npz)."""
    import os
    out = {}
    for ext, key in ((".pt", "blob"), (".npz", "feats")):
        f = f"/vol/runs/{name}/{_key(fold)}{ext}"
        if os.path.exists(f):
            out[key] = open(f, "rb").read().hex()
    return out


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=3 * 3600, volumes={"/vol": vol, "/ext": ext_vol},
              max_containers=40)
def fold(name, cfg, fold, seeds, par=3, want=(), force=False, corpus="aligned"):
    """One (run, fold): fold = a person (LOSO), "SPLIT:S1k2" / "SPLIT:S1k3" / "SPLIT:SCH", or "ALL"
    (final fit, no test rows). want: "state" -> /vol/runs/<name>/<fold>.pt (torch: cfg, seeds, k0,
    EA prior, training people, one state dict per seed); "feats" -> /vol/runs/<name>/<fold>.npz
    (head inputs per seed, see track2/pop_collect.py). Both are also returned hex-encoded."""
    import os
    path = f"/vol/runs/{name}/{_key(fold)}.json"
    vol.reload()
    if os.path.exists(path) and not force:
        return dict(json.load(open(path)), cached=True, **_blobs(name, fold))
    import numpy as np
    import torch
    from track2.pop_net import run_fold
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, held = _data(fold)
    r = run_fold(cfg, held, seeds, "cuda", X, meta, corpus_root=_local_corpus(cfg, corpus), par=par, log=print,
                 want=tuple(set(want) | ({"state"} if _fit(fold) or "feats" in want else set())))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if "states" in r:
        torch.save(dict(cfg=cfg, seeds=list(seeds), fold=fold, k0=float(cfg.get("k0", 2.0)), prior=r["prior"],
                        people=r["people"], states=[{k: torch.as_tensor(v) for k, v in st.items()} for st in r["states"]],
                        gpu=torch.cuda.get_device_name(0), corpus=corpus),
                   path[:-5] + ".pt")
    if "feats" in r:
        ep = sorted((k for k in r["P_seed"] if k.isdigit()), key=int)[-1]
        heads = {}
        for k in r["feats"]:  # 3-class slice of every head: softmax(W f + b) reproduces p_<stream>
            heads[f"W_{k}"] = np.stack([st[f"heads.{k}.weight"][:3] for st in r["states"]])
            heads[f"b_{k}"] = np.stack([st[f"heads.{k}.bias"][:3] for st in r["states"]])
        np.savez(path[:-5] + ".npz", idx=r["idx"], y=meta["y"][r["idx"]], seeds=np.array(seeds),
                 **r["feats"], **{f"p_{k}": r["P_seed"][f"{ep}:{k}"] for k in r["feats"]}, p_fused=r["P_seed"][ep], **heads)
    out = dict(fold=fold, idx=r["idx"].tolist(), P={k: v.round(5).tolist() for k, v in r["P"].items()},
               seconds=time.time() - t0)
    if r.get("ext_counts"):
        out["ext_counts"] = r["ext_counts"]   # external batches drawn per dataset (all seeds of the fold)
    json.dump(out, open(path, "w"))
    vol.commit()
    return dict(out, **_blobs(name, fold))


@app.function(gpu="A10G", cpu=16, memory=65536, timeout=6 * 3600, volumes={"/vol": vol, "/ext": ext_vol},
              max_containers=40)
def variant(name, cfg, folds, seeds, par=12):
    """One container for a whole variant: every (fold, seed) training in a pool of `par` processes
    on one GPU (used when the workspace has few free GPU slots). Returns the fold dicts; `seconds`
    of each fold = its share of the container's wall time (what the GPU is billed for)."""
    import os
    from track2.pop_net import run_variant
    t0 = time.time()
    vol.reload()
    done = {f: json.load(open(f"/vol/runs/{name}/{f}.json")) for f in folds if os.path.exists(f"/vol/runs/{name}/{f}.json")}
    todo = [f for f in folds if f not in done]
    root = _local_corpus(cfg) if todo else "/ext/aligned"
    os.makedirs(f"/vol/runs/{name}", exist_ok=True)
    out = {}

    last = [t0]

    def on_fold(fold, idx, P, seconds):  # persisted at once; seconds = container wall time since the last fold
        now = time.time()
        out[fold] = dict(fold=fold, idx=idx.tolist(), P={k: v.round(5).tolist() for k, v in P.items()},
                         train_seconds=seconds, seconds=now - last[0])
        last[0] = now
        json.dump(out[fold], open(f"/vol/runs/{name}/{fold}.json", "w"))
        vol.commit()

    if todo:
        run_variant(cfg, todo, seeds, "cuda", DATA_REMOTE, root, par=par, on_fold=on_fold, log=print)
    return [dict(done[f], cached=True) if f in done else out[f] for f in folds]


@app.function(gpu="A10G", cpu=4, memory=8192, timeout=600)
def bench(cfg, n_models):
    """Streaming inference cost of the final ensemble on one GPU and on CPU (1 thread)."""
    import torch
    from track2.pop_net import stream_cost
    torch.set_num_threads(1)
    return [stream_cost(cfg, "cuda", n_models), stream_cost(cfg, "cpu", n_models, n=20)]


@app.local_entrypoint()
def timing(cfg: str, n_models: int = 8):
    print(bench.remote(json.loads(cfg), n_models))


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol})
def plain_check(runs, n_time=200, fold="ALL"):
    """Export the final-fit blobs /vol/runs/<run>/ALL.pt with track2/pop_plain.py, then verify the
    plain implementation against the training modules and time it, on CUDA and on one CPU thread."""
    import os
    import shutil
    import torch
    from track2 import pop_plain
    vol.reload()
    os.makedirs("/tmp/final", exist_ok=True)
    for r in runs:
        shutil.copy(f"/vol/runs/{r}/{_key(fold)}.pt", f"/tmp/final/{r}.pt")
    info = pop_plain.export("/tmp/final", "/tmp/pop-plain.pt")
    torch.set_num_threads(1)
    import numpy
    import platform
    out = dict(export=info, gpu=str(torch.cuda.get_device_name(0)), torch=str(torch.__version__), numpy=str(numpy.__version__),
               cuda=str(torch.version.cuda), cudnn=int(torch.backends.cudnn.version()), python=platform.python_version())
    for dev in ("cuda", "cpu"):
        out[f"verify_{dev}"] = pop_plain.verify("/tmp/pop-plain.pt", "/tmp/final", DATA_REMOTE, dev)
        out[f"timing_{dev}"] = pop_plain.timing("/tmp/pop-plain.pt", dev, n=n_time if dev == "cuda" else 40)
    out["plain_file"] = open("/tmp/pop-plain.pt", "rb").read().hex()
    return out


@app.function(cpu=2, memory=4096, timeout=1800, volumes={"/ext": ext_vol})
def corpus_files():
    """Size and sha256 of the external-corpus files that training reads (volume pnpl-track2-pretrain)."""
    import hashlib
    import os
    out = {}
    for f in ("sup1_X.npy", "sup1_meta.npz", "sup1_info.json"):
        h = hashlib.sha256()
        with open(f"/ext/aligned/{f}", "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        out[f] = dict(bytes=os.path.getsize(f"/ext/aligned/{f}"), sha256=h.hexdigest())
    out["info"] = json.load(open("/ext/aligned/sup1_info.json"))
    return out


@app.local_entrypoint()
def corpus():
    print(json.dumps(corpus_files.remote(), indent=1))


@app.local_entrypoint()
def plain(runs: str = "tri3-final-s0,tri3-final-s3,tri3-final-s6,tri3-final-s9", out: str = ""):
    """Verification and timing of track2/pop_plain.py on Modal (A10G + 1 CPU thread); --out saves the
    plain file exported in the container (it should equal a local export of the same blobs)."""
    r = plain_check.remote(runs.split(","))
    blob = bytes.fromhex(r.pop("plain_file"))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(blob)
    print(json.dumps(r, indent=1))


@app.local_entrypoint()
def main(jobs: str, raw_dir: str, gpu: str = "A10G", folds: str = "", par: int = 3, packed: bool = False,
         weights_dir: str = "", feats_dir: str = "", force: bool = False, corpus: str = "aligned"):
    """One container per (job, fold); a job may carry its own "folds" (default: --folds or the ten
    LOSO folds) and "want" (["state"], ["feats"]). Final-fit blobs (fold "ALL") go to
    <weights-dir>/<job name>.pt, feature dumps to <feats-dir>/<job "feats_stem" or name>-<fold>.npz.
    packed: one container per job (track2.pop_modal.variant, `par` worker processes).
    force: retrain even if the (job, fold) result is already on the volume (a rebuild from scratch)."""
    jobs = json.loads(open(jobs[1:]).read() if jobs.startswith("@") else jobs)
    default = folds.split(",") if folds else PEOPLE
    fl = [j.get("folds") or default for j in jobs]
    t0 = time.time()
    if packed:
        fn = variant.with_options(gpu=gpu) if gpu != "A10G" else variant
        packs = list(fn.starmap([(j["name"], j["cfg"], f, j["seeds"], par) for j, f in zip(jobs, fl)], return_exceptions=True))
        results = []
        for j, f, pk in zip(jobs, fl, packs):
            if isinstance(pk, Exception):
                print("ERROR", j["name"], repr(pk)[:3000])
            results += pk if not isinstance(pk, Exception) else [pk] * len(f)
    else:
        fn = fold.with_options(gpu=gpu) if gpu != "A10G" else fold
        args = [(j["name"], j["cfg"], f, j["seeds"], par, j.get("want", []), force, corpus) for j, ff in zip(jobs, fl) for f in ff]
        results = list(fn.starmap(args, return_exceptions=True))
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    pos = 0
    for j, ff in zip(jobs, fl):
        rs = results[pos:pos + len(ff)]
        pos += len(ff)
        ok = [r for r in rs if not isinstance(r, Exception)]
        for r in rs:
            if isinstance(r, Exception) and not packed:
                print("ERROR", j["name"], repr(r)[:2000])
        for r in ok:
            blob, feats = r.pop("blob", None), r.pop("feats", None)
            if blob and _fit(r["fold"]) and weights_dir:
                Path(weights_dir).mkdir(parents=True, exist_ok=True)
                (Path(weights_dir) / f"{j['name']}.pt").write_bytes(bytes.fromhex(blob))
                print("saved", Path(weights_dir) / f"{j['name']}.pt")
            if feats and feats_dir:
                Path(feats_dir).mkdir(parents=True, exist_ok=True)
                (Path(feats_dir) / f"{j.get('feats_stem', j['name'])}-{_key(r['fold'])}.npz").write_bytes(bytes.fromhex(feats))
        secs = sum(r["seconds"] for r in ok)  # includes cached folds: the cost of producing the result
        json.dump(dict(name=j["name"], cfg=j["cfg"], seeds=j["seeds"], gpu=gpu, folds=ff, results=ok, gpu_seconds=secs,
                       est_usd=secs / 3600 * PRICE[gpu], when=time.strftime("%Y-%m-%d %H:%M")),
                  open(Path(raw_dir) / f"{j['name']}.json", "w"))
        print(f"{j['name']}: {len(ok)}/{len(rs)} folds, {secs:.0f} GPU-s (${secs / 3600 * PRICE[gpu]:.2f}); "
              f"wall {time.time() - t0:.0f}s")
