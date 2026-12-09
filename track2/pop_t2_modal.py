"""Teacher search 2: fold training on Modal with a cloud-side orchestrator (nothing depends on the client).

One job = dict(name, cfg, seeds[, par]): a teacher variant trained per fold (the ten people leave-one-out, "ALL" for
the production model), with its models saved: volume pnpl-track2-pop /runs/<name>/<fold>.pt (cfg, seeds, EA prior,
training people, one state dict per seed) next to <fold>.json (held-out probabilities). A cfg without the key "t2"
is the tri3 trainer of track2/pop_net.py through track2/pop_modal.fold (unchanged); with "t2" it is the trainer of
track2/pop_t2_net.py. Finished folds are skipped, so the same command resumes a run.

  .venv/bin/python -m track2.pop_t2_jobs <group> ... > jobs.json
  modal run --detach track2/pop_t2_modal.py::main --jobs @jobs.json [--folds P01,P02 | ALL]
  .venv/bin/python -m track2.pop_t2_modal fetch <name> ...      # blobs -> .cache/track2/t2/raw/<name>/<fold>.pt
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]

try:
    import modal
    from track2 import pop_modal as pm
except ModuleNotFoundError:      # the project venv has no modal: only `fetch` is usable there
    modal = None

if modal is not None:
    app = modal.App("pnpl-track2-t2", image=pm.image)
    vol, ext_vol = pm.vol, pm.ext_vol

    @app.function(gpu="A10G", cpu=4, memory=16384, timeout=4 * 3600, volumes={"/vol": vol, "/ext": ext_vol}, retries=1,
                  single_use_containers=True)
    def fold(name, cfg, fold, seeds, par=3):
        if "t2" not in cfg:
            r = pm.fold.local(name, cfg, fold, seeds, par, ("state",))
            return dict(fold=fold, seconds=r.get("seconds"), cached=r.get("cached", False))
        from track2 import pop_t2_net
        return pop_t2_net.modal_fold(name, cfg, fold, seeds, par, vol)

    @app.function(timeout=12 * 3600, cpu=1, retries=2, volumes={"/vol": vol})
    def orchestrate(jobs, folds, run):
        """Fan-out of every (job, fold); the call ids are recorded on the volume (/runs/_t2state/<run>.json), so a
        restart of this function re-attaches instead of training twice."""
        state_path = f"/vol/runs/_t2state/{run}.json"
        vol.reload()
        state = json.load(open(state_path)) if os.path.exists(state_path) else {}
        calls = []
        for j in jobs:
            for f in folds:
                if os.path.exists(f"/vol/runs/{j['name']}/{pm._key(f)}.pt"):
                    continue
                k = f"{j['name']}|{f}"
                if k in state:
                    c = modal.FunctionCall.from_id(state[k])
                else:
                    c = fold.spawn(j["name"], j["cfg"], f, j["seeds"], j.get("par", 3))
                    state[k] = c.object_id
                calls.append((k, c))
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        json.dump(state, open(state_path, "w"))
        vol.commit()
        print(f"[t2] {len(calls)} fold trainings queued or re-attached", flush=True)
        out = []
        for k, c in calls:
            try:
                out.append(f"{k} {str(c.get())[:200]}")
            except Exception as e:
                out.append(f"FAILED {k}: {e!r}"[:500])
            print(f"[t2 {time.strftime('%H:%M:%S')}] {out[-1]}", flush=True)
        return out

    # ---- downstream evaluation in the cloud (the exact replay of track2/pop_t2_replay.py on many cores)
    LROOT = "/tmp/pnpl-track2/eeg-foundation-challenge"       # the replay library addresses the repository by this path
    eval_image = (
        modal.Image.debian_slim(python_version="3.13")
        .pip_install("torch==2.14.0", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1", "benchopt==1.10.0", "psutil")
        .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})   # one BLAS thread per worker process
        .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", pm.DATA_REMOTE)
        .add_local_dir(ROOT / "vendor/competition-main/benchmark_utils", "/harness/benchmark_utils")
        .add_local_python_source("track2")
    )
    known_vol = modal.Volume.from_name("pnpl-track2-known")

    @app.function(image=eval_image, cpu=32, memory=65536, timeout=3 * 3600, volumes={"/vol": vol, "/known": known_vol})
    def evaluate(name, runs, parts=("all",), designs=("v26",), readouts=("net",), tag=""):
        """Teacher `name` = the fold blobs of `runs` (/vol/runs/<run>/<Pxx>.pt): plain exports, passes over every recorded
        delivery order (recordings read from pnpl-track2-known /R11/dump, nothing is written there), replay. Everything
        is kept under /vol/t2cache (this volume); the scores of the call go to /vol/t2cache/out/<name><tag>.json as
        {key: result} in the format of the local store .cache/track2/t2/results.jsonl."""
        import multiprocessing
        import sys
        multiprocessing.set_start_method("spawn", force=True)
        vol.reload()
        t2 = f"{LROOT}/.cache/track2/t2"
        for d in (f"{LROOT}/.cache/track2/r11", f"{LROOT}/data/track2/official", f"{LROOT}/vendor", t2, "/vol/t2cache/out", "/vol/t2cache/teachers",
                  "/vol/t2cache/pass", "/vol/t2cache/heads", "/vol/t2cache/hand"):
            os.makedirs(d, exist_ok=True)
        for src, dst in (("/known/R11/dump", f"{LROOT}/.cache/track2/r11/dump"), (pm.DATA_REMOTE, f"{LROOT}/data/track2/official/proteus_windows_uv.npz"),
                         ("/harness", f"{LROOT}/vendor/competition-main"), ("/vol/runs", f"{t2}/raw"), ("/vol/t2cache/teachers", f"{t2}/teachers"),
                         ("/vol/t2cache/pass", f"{t2}/pass"), ("/vol/t2cache/heads", f"{t2}/heads"), ("/vol/t2cache/hand", f"{t2}/hand")):
            if not os.path.lexists(dst):
                os.symlink(src, dst)
        sys.path.insert(0, "/harness")
        from track2 import pop_t2_replay as R
        R.PROCS = 30
        R.STORE = f"/tmp/results-{name}{tag}.jsonl"      # per call: concurrent calls must not share a file on the volume
        t0 = time.time()
        if name != "recorded" and not all(os.path.exists(f"{R.T2}/teachers/{name}/{p}.pt") for p in PEOPLE):
            R.export(name, *runs)
        cands = [R.REF] if name == "recorded" else [(name, r, pt) for r in readouts for pt in parts]
        if name != "recorded":
            R.passes(name, readouts)
            vol.commit()
        R.replay([R.REF], "v26")
        for d in designs:
            R.replay(cands, d)
        out = R.load_store()
        json.dump(out, open(f"/vol/t2cache/out/{name}{tag}.json", "w"))
        vol.commit()
        return f"{name}{tag}: {len(out)} scores, {time.time() - t0:.0f}s"

    @app.function(image=eval_image, cpu=1, timeout=4 * 3600, volumes={"/vol": vol})
    def eval_orchestrate(calls):
        cs = [(c["name"], evaluate.spawn(c["name"], c.get("runs", []), tuple(c.get("parts", ["all"])), tuple(c.get("designs", ["v26"])),
                                         tuple(c.get("readouts", ["net"])), c.get("tag", ""))) for c in calls]
        out = []
        for n, c in cs:
            try:
                out.append(str(c.get()))
            except Exception as e:
                out.append(f"FAILED {n}: {e!r}"[:600])
            print(f"[t2 eval {time.strftime('%H:%M:%S')}] {out[-1]}", flush=True)
        return out

    @app.local_entrypoint()
    def evaluate_main(calls: str):
        """modal run --detach track2/pop_t2_modal.py::evaluate_main --calls '[{"name": "epi", "runs": ["t2-epi-s0", "t2-epi-s3"],
        "parts": ["all", "post", "views"]}]'; then  python -m track2.pop_t2_modal merge epi"""
        C = json.loads(Path(calls[1:]).read_text() if calls.startswith("@") else calls)
        call = eval_orchestrate.spawn(C)
        print("orchestrator call", call.object_id, [c["name"] + c.get("tag", "") for c in C], flush=True)

    @app.local_entrypoint()
    def main(jobs: str, folds: str = ",".join(PEOPLE)):
        J = json.loads(Path(jobs[1:]).read_text() if jobs.startswith("@") else jobs)
        run = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        call = orchestrate.spawn(J, folds.split(","), run)
        print("orchestrator call", call.object_id, [j["name"] for j in J], folds, "run", run, flush=True)


def fetch(names, folds=PEOPLE):
    """Fold blobs of finished runs -> .cache/track2/t2/raw/<name>/<fold>.pt; returns {name: number of folds present}."""
    out = {}
    for n in names:
        d = ROOT / ".cache/track2/t2/raw" / n
        d.mkdir(parents=True, exist_ok=True)
        for f in folds:
            if not (d / f"{f}.pt").exists():
                subprocess.run([os.path.expanduser("~/.local/bin/modal"), "volume", "get", "--force", "pnpl-track2-pop",
                                f"/runs/{n}/{f}.pt", str(d / f"{f}.pt")], cwd=ROOT, capture_output=True, text=True)
        out[n] = sum((d / f"{f}.pt").exists() for f in folds)
    return out


def merge(names):
    """Scores of cloud evaluations (/t2cache/out/<name>.json on pnpl-track2-pop) -> the local store; returns the names found."""
    store = ROOT / ".cache/track2/t2/results.jsonl"
    have = set()
    if store.exists():
        for line in open(store):
            try:
                have.add(json.loads(line)["key"])
            except Exception:
                pass
    got = []
    for n in names:
        tmp = ROOT / ".cache/track2/t2/cloud" / f"{n}.json"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([os.path.expanduser("~/.local/bin/modal"), "volume", "get", "--force", "pnpl-track2-pop", f"/t2cache/out/{n}.json", str(tmp)],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0 or not tmp.exists():
            continue
        new = {k: v for k, v in json.load(open(tmp)).items() if k not in have}
        with open(store, "a") as fh:
            for k, v in new.items():
                fh.write(json.dumps(dict(key=k, res=v)) + "\n")
        have |= set(new)
        got.append((n, len(new)))
    return got


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        print(fetch(sys.argv[2:]))
    elif sys.argv[1] == "merge":
        print(merge(sys.argv[2:]))
