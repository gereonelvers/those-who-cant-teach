"""Run-type study on Modal: fold training of teacher variants (track2/runtype_net.py) and their downstream evaluation
(track2/runtype_replay.py), both through cloud-side orchestrators (nothing depends on the client).

Training: one job = dict(name, cfg {net, rt}, seeds); per fold /vol/runs/<name>/<Pxx>.pt|.json on the volume pnpl-track2-pop, in the
format of track2/pop_modal.fold.  Finished folds are skipped.
Evaluation: teacher `name` = the fold blobs of `runs` -> plain exports, passes over every recorded delivery order, replay with the v26
design (+ other designs), scores split by run type -> /vol/runs/runtype-out/<name><tag>.jsonl.  Caches as track2/pop_t2_modal.evaluate
(/vol/t2cache/teachers|pass|heads, read-outs under heads/<name>/<readout>/); every teacher name of this study starts with "rt-".

  modal run --detach track2/runtype_modal.py::main --jobs @jobs.json [--folds P01,P02] [--prefix repro-]
Training folds: a person, ALL, SPLIT:S1k2 | S1k3 | K3-s2 | K3-s3 | K3-s13 and EXCL:P04+P09 (track2/runtype_net.fold_mask; file key
track2/pop_modal._key).  --prefix: every job trains under the run name <prefix><name> (a from-scratch rebuild next to the shipped runs).
  modal run --detach track2/runtype_modal.py::evaluate_main --calls '[{"name": "rt-onl", "runs": ["rt-onl-s0", "rt-onl-s3"]}]'
  .venv/bin/python -m track2.runtype_modal pull           # /runs/runtype-out -> .cache/track2/runtype/cloud"""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]
try:
    import modal
    from track2 import pop_modal as pm
except ModuleNotFoundError:
    modal = None

if modal is not None:
    app = modal.App("pnpl-track2-runtype", image=pm.image)
    vol, ext_vol = pm.vol, pm.ext_vol

    @app.function(gpu="A10G", cpu=4, memory=16384, timeout=4 * 3600, volumes={"/vol": vol, "/ext": ext_vol}, retries=1, single_use_containers=True, max_containers=40)
    def fold(name, cfg, fold, seeds, par=3):
        from track2 import runtype_net
        return runtype_net.modal_fold(name, cfg, fold, seeds, par, vol)

    @app.function(timeout=12 * 3600, cpu=1, retries=1, volumes={"/vol": vol})
    def orchestrate(jobs, folds, run):
        state_path = f"/vol/runs/_rtstate/{run}.json"; vol.reload(); state = json.load(open(state_path)) if os.path.exists(state_path) else {}; calls = []
        for j in jobs:
            for f in folds:
                if os.path.exists(f"/vol/runs/{j['name']}/{pm._key(f)}.pt"): continue
                k = f"{j['name']}|{f}"
                c = modal.FunctionCall.from_id(state[k]) if k in state else fold.spawn(j["name"], j["cfg"], f, j["seeds"], j.get("par", 3)); state[k] = c.object_id; calls.append((k, c))
        os.makedirs(os.path.dirname(state_path), exist_ok=True); json.dump(state, open(state_path, "w")); vol.commit()
        print(f"[runtype] {len(calls)} fold trainings queued or re-attached", flush=True); out = []
        for k, c in calls:
            try: out.append(f"{k} {str(c.get())[:260]}")
            except Exception as e: out.append(f"FAILED {k}: {e!r}"[:500])
            print(f"[runtype {time.strftime('%H:%M:%S')}] {out[-1]}", flush=True)
        return out

    LROOT = "/tmp/pnpl-track2/eeg-foundation-challenge"       # the replay library addresses the repository by this path
    eval_image = (modal.Image.debian_slim(python_version="3.13")
                  .pip_install("torch==2.14.0", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1", "benchopt==1.10.0", "psutil")
                  .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
                  .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", pm.DATA_REMOTE)
                  .add_local_dir(ROOT / "vendor/competition-main/benchmark_utils", "/harness/benchmark_utils").add_local_python_source("track2"))
    known_vol = modal.Volume.from_name("pnpl-track2-known")

    def _setup():
        """the repository layout the replay library expects, linked to the volumes (as track2/pop_t2_modal.evaluate)"""
        import multiprocessing
        multiprocessing.set_start_method("spawn", force=True); vol.reload(); t2 = f"{LROOT}/.cache/track2/t2"
        for d in (f"{LROOT}/.cache/track2/r11", f"{LROOT}/.cache/track2/runtype", f"{LROOT}/data/track2/official", f"{LROOT}/vendor", t2, "/vol/runs/runtype-out", "/vol/t2cache/teachers", "/vol/t2cache/pass", "/vol/t2cache/heads", "/vol/t2cache/hand", "/vol/runs/runtype-cache/g28"): os.makedirs(d, exist_ok=True)
        for src, dst in (("/known/R11/dump", f"{LROOT}/.cache/track2/r11/dump"), (pm.DATA_REMOTE, f"{LROOT}/data/track2/official/proteus_windows_uv.npz"), ("/harness", f"{LROOT}/vendor/competition-main"), ("/vol/runs", f"{t2}/raw"),
                         ("/vol/t2cache/teachers", f"{t2}/teachers"), ("/vol/t2cache/pass", f"{t2}/pass"), ("/vol/t2cache/heads", f"{t2}/heads"), ("/vol/t2cache/hand", f"{t2}/hand"),
                         ("/vol/runs/runtype-cache/g28", f"{LROOT}/.cache/track2/runtype/g28")):       # the v28 composition's extra Gram matrices (track2/runtype_replay.build28, uploaded)
            if not os.path.lexists(dst): os.symlink(src, dst)
        sys.path.insert(0, "/harness")

    @app.function(image=eval_image, cpu=32, memory=65536, timeout=1800, volumes={"/vol": vol, "/known": known_vol})
    def heads(name, runs):
        """run-type-specific read-outs of teacher `name` (track2/runtype_heads.py): head files on the volume, zero-shot table returned"""
        _setup()
        from track2 import pop_t2_replay as R
        from track2 import runtype_heads as H
        assert name.startswith("rt-"), name
        if not all(os.path.exists(f"{R.T2}/teachers/{name}/{p}.pt") for p in PEOPLE): R.export(name, *runs)
        T = H.fit(name, procs=10); json.dump(T, open(f"/vol/runs/runtype-out/heads-{name}.json", "w")); vol.commit(); return T

    @app.local_entrypoint()
    def heads_main(name: str, runs: str):
        call = heads.spawn(name, runs.split(",")); print("heads call", call.object_id, name, runs, flush=True)

    @app.function(image=eval_image, cpu=1, timeout=2 * 3600, volumes={"/vol": vol})
    def heads_then_eval(name, runs, readouts):
        """read-outs of a trained variant, then their downstream evaluation (one cloud-side chain)"""
        T = heads.remote(name, runs); print("heads done", name, flush=True)
        r = evaluate.remote(name, runs, ("all",), ("v26", "v28"), tuple(readouts), "-ro"); print(r, flush=True); return r

    @app.function(image=eval_image, cpu=0.25, timeout=6 * 3600, volumes={"/vol": vol})
    def after_training(name, runs, readouts, wait_s=5 * 3600):
        """waits until every fold blob of `runs` is on the volume (a training queued elsewhere), then read-outs and evaluation (v26 and v28)"""
        t0 = time.time()
        while time.time() - t0 < wait_s:
            vol.reload()
            if all(os.path.exists(f"/vol/runs/{r}/{p}.pt") for r in runs for p in PEOPLE): break
            time.sleep(60)
        else: return f"{name}: training not finished after {wait_s} s"
        return heads_then_eval.remote(name, runs, readouts)

    @app.local_entrypoint()
    def after_main(name: str, runs: str, readouts: str):
        call = after_training.spawn(name, runs.split(","), readouts.split(";")); print("waiting chain", call.object_id, name, flush=True)

    @app.local_entrypoint()
    def heads_eval_main(name: str, runs: str, readouts: str):
        call = heads_then_eval.spawn(name, runs.split(","), readouts.split(";")); print("chain call", call.object_id, name, flush=True)

    @app.function(image=eval_image, cpu=32, memory=65536, timeout=600, volumes={"/vol": vol, "/known": known_vol})
    def debug2(procs=30):
        """the 170 reference jobs in a pool of 30 as `evaluate` runs them, every worker with a stack-printing watchdog"""
        import faulthandler, resource
        _setup(); faulthandler.dump_traceback_later(200, repeat=True)
        from track2 import runtype_replay as Q
        from threadpoolctl import threadpool_info
        print("BLAS of the parent:", [(d.get("internal_api"), d.get("num_threads")) for d in threadpool_info()], {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}, "cpus", os.cpu_count(), len(os.sched_getaffinity(0)), flush=True)
        t0 = time.time(); done = Q.replay([Q.REF], "v26", store="/tmp/dbg.jsonl", procs=procs, done={}, watchdog=150)
        print("pool", len(done), f"{time.time() - t0:.1f}s", "peak MB of the children", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, flush=True); return len(done)

    @app.function(image=eval_image, cpu=4, memory=16384, timeout=600, volumes={"/vol": vol, "/known": known_vol})
    def debug():
        """one job in the main process, then four jobs in a pool of two, with a watchdog that prints every thread's stack"""
        import faulthandler
        _setup(); faulthandler.dump_traceback_later(150, exit=True)
        from track2 import runtype_replay as Q
        t0 = time.time(); print("single job", Q.job(("recorded", "net", "v26", "all", "LOSO-P01", "chrono", 0))[1], f"{time.time() - t0:.1f}s", flush=True)
        done = Q.replay([Q.REF], "v26", orders=[("chrono", 0)], store="/tmp/dbg.jsonl", procs=2, done={}); print("pool", len(done), f"{time.time() - t0:.1f}s", flush=True); return len(done)

    @app.function(image=eval_image, cpu=32, memory=65536, timeout=1800, volumes={"/vol": vol, "/known": known_vol})
    def evaluate(name, runs, parts=("all",), designs=("v26",), readouts=("net",), tag=""):
        _setup()
        from track2 import pop_t2_replay as R
        from track2 import runtype_replay as Q
        R.PROCS = 30; t0 = time.time(); store = f"/tmp/rt-{name}{tag}.jsonl"
        assert name == "recorded" or name.startswith("rt-"), name
        if name != "recorded":
            if not all(os.path.exists(f"{R.T2}/teachers/{name}/{p}.pt") for p in PEOPLE): R.export(name, *runs)
            R.passes(name, readouts); vol.commit()
        cands = [Q.REF] if name == "recorded" else [(name, r, pt) for r in readouts for pt in parts]; done = {}
        for d in designs: done = Q.replay(cands, d, store=store, procs=30, done=done)
        if os.path.exists(store):
            import shutil
            shutil.copy(store, f"/vol/runs/runtype-out/{name}{tag}.jsonl")
        vol.commit()
        return f"{name}{tag}: {len(done)} scores, {time.time() - t0:.0f}s"

    @app.function(image=eval_image, cpu=1, timeout=4 * 3600, volumes={"/vol": vol})
    def eval_orchestrate(calls):
        cs = [(c["name"], evaluate.spawn(c["name"], c.get("runs", []), tuple(c.get("parts", ["all"])), tuple(c.get("designs", ["v26"])), tuple(c.get("readouts", ["net"])), c.get("tag", ""))) for c in calls]; out = []
        for n, c in cs:
            try: out.append(str(c.get()))
            except Exception as e: out.append(f"FAILED {n}: {e!r}"[:600])
            print(f"[runtype eval {time.strftime('%H:%M:%S')}] {out[-1]}", flush=True)
        return out

    @app.local_entrypoint()
    def evaluate_main(calls: str):
        C = json.loads(Path(calls[1:]).read_text() if calls.startswith("@") else calls); call = eval_orchestrate.spawn(C)
        print("orchestrator call", call.object_id, [c["name"] + c.get("tag", "") for c in C], flush=True)

    @app.local_entrypoint()
    def main(jobs: str, folds: str = ",".join(PEOPLE), prefix: str = ""):
        J = json.loads(Path(jobs[1:]).read_text() if jobs.startswith("@") else jobs); run = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        for j in J: j["name"] = prefix + j["name"]
        call = orchestrate.spawn(J, folds.split(","), run); print("orchestrator call", call.object_id, [j["name"] for j in J], folds, "run", run, flush=True)


def pull():
    d = ROOT / ".cache/track2/runtype/cloud"; d.mkdir(parents=True, exist_ok=True); tmp = ROOT / ".cache/track2/runtype/_dl"; tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run([os.path.expanduser("~/.local/bin/modal"), "volume", "get", "--force", "pnpl-track2-pop", "/runs/runtype-out", str(tmp) + "/"], capture_output=True, text=True)
    src = tmp / "runtype-out"
    if src.is_dir():
        for f in src.iterdir(): f.replace(d / f.name)
    return sorted(p.name for p in d.iterdir())


if __name__ == "__main__":
    if sys.argv[1] == "pull": print(pull())
