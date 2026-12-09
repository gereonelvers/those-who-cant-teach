"""Cloud launcher for the exact CPU replay of the recorded gated-v28 fold packages (Modal, CPU only; library: track2/cloud_replay.py).

What it replays: the in-session heads of gated-v28 on the round-11 recordings of the real honest fold packages (ten leave-one-person-out
stranger folds LOSO-P01..P10 and the recognised splits S1k2 / S1k3), i.e. track2/stack_v29_lib.prep + engine: composition 'm2' of
track2/insession_r16_lib plus the recognised-stream stack.  Passes as in the stack study: 1 chronological, 1 grouped by task, 10 random
permutations, 5 runs shuffled per fold.  One pass of one fold takes about 3 s on one core (P04 / P10 about 10 s).

Inputs, all read from Modal volumes (mounted read-only), nothing from the Mac's .cache:
  pnpl-track2-known:/R11/dump/<fold>/<mode>-<seed>.npz        the recordings
  pnpl-track2-pop:/runs/runtype-cache/g28/<fold>.npz           the composition's extra Gram matrices (population metric, rank-20 views)
  pnpl-track2-known:/R11/sf/sf-t97n20-<split>-<mode>-<seed>.npz  recognised splits only: blend and gate under the deep recognition rule
  pnpl-track2-known:/<fold>/stream/n-v27rs[pe]__<mode>.json    outputs of the real v28 packages (for the agreement check only)
A fold with a missing input is skipped and listed under "skipped" in the result (it is not rebuilt).

Outputs:
  volume pnpl-track2-anatomy (T2_OUT_VOLUME):  /<tag>/<variant>/<fold>__<mode>-<seed>.npz   per window: rows, sess, pos, y, run, out (n, 3),
                                               pkg (n, 3) the real package's output, x_<key> any diagnostics asked for with "keep"
                                               /<tag>/res/<variant>/<fold>__<mode>-<seed>.json  score, cells, sessions, position bins, decisions
                                               /<tag>/summary.json                           the table below
  local reports/track2/<out>.json (default cloud-replay-<tag>.json): per variant, group (strangers | S1k2 | S1k3) and order the mean, per-fold
      values, per-draw means, share of windows with the real package's decision, and the change against the reference variant on identical
      passes (gain, per fold, folds up / down, s.e. over draws and over folds, windows changed).
  Finished passes are kept on the volume: the same command resumes; a variant whose options changed under the same tag is recomputed.

Variants are JSON, so a new variant needs no new code:  {"<name>": {<engine options on top of the v28 baseline>}, ...}
  e.g. '{"ocw50": {"ocw": 0.5}, "true-labels": {"teachers": ["oracle"]}, "ridge-sel": {"lamsel": [0.333, 1, 3]}}'   (lists stand for tuples)
  reserved keys: "engine" "v29" (default, track2/stack_v29_lib.engine) | "e18" | "e16" | "<module>:<function>" (your own engine in track2/),
                 "prep" / "post" "<module>:<function>" hooks, "keep" [diagnostic keys to store per window]: see track2/cloud_replay.replay.
  The reference variant "v28" ({}: the baseline) is always added unless --ref '' is given.  Variant names: letters, digits, . _ + -

Use (from the repository root; the Modal CLI must be logged in):
  modal run track2/cloud_replay_modal.py::check                                    # baseline on every fold with complete inputs, compared with
                                                                                   # reports/track2/loso-order-v28.json -> reports/track2/cloud-replay-v28.json
  modal run track2/cloud_replay_modal.py::main --tag mytest --variants '{"ocw50": {"ocw": 0.5}}'
  modal run track2/cloud_replay_modal.py::main --tag mytest --variants @variants.json --folds LOSO-P04,LOSO-P09 --orders shuffle,chrono --seeds 0-3
  modal run --detach track2/cloud_replay_modal.py::main --tag big --variants @variants.json --no-wait     # long runs: cloud-side orchestrator
  modal run track2/cloud_replay_modal.py::fetch --tag big                                                  # ... then collect the summary
  options: --folds strangers (default) | known | all | comma list;  --orders all | chrono,task,shuffle,runshuffle;  --seeds e.g. 0-4 (draws);
           --ref v28;  --cpu 4 (cores = worker processes per container; one BLAS thread each);  --out <name of the report file>
Other sessions: set T2_APP=pnpl-track2-<your session> (the spend is counted per app name) and, if you want your own output volume, T2_OUT_VOLUME.
One container per fold x order; cost of the full baseline (204 passes) is a few cents."""
import json, os, re, sys, time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = os.environ.get("T2_APP", "pnpl-track2-anatomy"); OUT_VOLUME = os.environ.get("T2_OUT_VOLUME", "pnpl-track2-anatomy")
LROOT = "/tmp/pnpl-track2/eeg-foundation-challenge"       # the replay library addresses the repository by this path
META = "/tmp/t2-cloud-replay/proteus_meta_only.npz"


def _meta_file():
    """the released windows' labels and bookkeeping without the signals (the replay needs y, subject, session, task, run only)."""
    if not os.path.exists(META):      # written with the project's interpreter: the Modal CLI's own interpreter has no numpy
        import subprocess
        code = ("import numpy as np, os, sys; d = np.load(sys.argv[1]); os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True); "
                "np.savez(sys.argv[2] + '.tmp.npz', X=np.zeros((1, 1, 1), np.float32), **{k: d[k] for k in ('subject', 'session', 'task', 'run', 'start', 'y', 'ch_names', 'sfreq')}); "
                "os.replace(sys.argv[2] + '.tmp.npz', sys.argv[2])")
        py = ROOT / ".venv/bin/python"; subprocess.run([str(py) if py.exists() else sys.executable, "-c", code, str(ROOT / "data/track2/official/proteus_windows_uv.npz"), META], check=True)
    return META


if modal.is_local(): _meta_file()
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1", "threadpoolctl", "psutil")
         .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "T2_APP": APP, "T2_OUT_VOLUME": OUT_VOLUME})
         .add_local_file(META, "/data/proteus_windows_uv.npz")
         .add_local_python_source("track2"))
app = modal.App(APP, image=image)
known = modal.Volume.from_name("pnpl-track2-known").read_only(); pop = modal.Volume.from_name("pnpl-track2-pop").read_only()
outv = modal.Volume.from_name(OUT_VOLUME, create_if_missing=True)
VOLS = {"/known": known, "/pop": pop, "/out": outv}


def _setup():
    from track2 import cloud_replay as cr
    cr.layout(LROOT, "/known", "/pop", data="/data/proteus_windows_uv.npz"); return cr


def _hash(opt):
    import hashlib
    return hashlib.sha1(json.dumps(opt, sort_keys=True).encode()).hexdigest()[:12]


@app.function(cpu=4, memory=6144, timeout=4 * 3600, volumes=VOLS, max_containers=60, retries=1)
def batch(fold, passes, variants, tag, procs=4):
    """one fold x order batch: every pass through every variant; finished (variant, pass) results on the volume are reused."""
    import multiprocessing as mp
    cr = _setup(); miss = cr.missing(fold)
    if miss: return dict(fold=fold, skipped=[m.replace(LROOT + "/", "") for m in miss][:6] + ([f"... {len(miss)} files"] if len(miss) > 6 else []))
    t0 = time.time(); done = {}; todo = []
    for m, s in passes:
        need = {}
        for name, opt in variants.items():
            fp = f"/out/{tag}/res/{name}/{fold}__{m}-{s}.json"
            if os.path.exists(fp):
                d = json.load(open(fp))
                if d.get("hash") == _hash(opt) and os.path.exists(f"/out/{tag}/{name}/{fold}__{m}-{s}.npz"): done[(name, m, s)] = d["res"]; continue
            need[name] = opt
        if need: todo.append((fold, m, s, need, f"/out/{tag}"))
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(max(1, min(procs, len(todo)))) as pool:
            for f, m, s, res in pool.imap_unordered(cr.job, todo):
                for name, r in res.items():
                    r["npz"] = r["npz"].replace("/out/", ""); d = f"/out/{tag}/res/{name}"; os.makedirs(d, exist_ok=True)
                    json.dump(dict(hash=_hash(variants[name]), opt=variants[name], res=r), open(f"{d}/{f}__{m}-{s}.json", "w")); done[(name, m, s)] = r
                outv.commit()          # after every pass: a pre-empted container's retry reuses the finished passes
    print(f"[replay] {fold} {passes[0][0]}: {len(todo)} passes computed, {len(passes) - len(todo)} reused, {len(variants)} variants, {time.time() - t0:.0f}s", flush=True)
    return dict(fold=fold, results=[[name, m, s, r] for (name, m, s), r in done.items()])


@app.function(cpu=0.25, memory=2048, timeout=8 * 3600, volumes=VOLS)
def orchestrate(spec):
    """cloud-side: fan out the fold x order batches, gather, summarise -> /out/<tag>/summary.json (survives the launching machine)."""
    cr = _setup(); tag, variants, ref = spec["tag"], spec["variants"], spec.get("ref"); kinds = {}
    for m, s in spec["passes"]: kinds.setdefault(m, []).append((m, s))
    jobs = [(f, ps, variants, tag, spec.get("cpu", 4)) for f in spec["folds"] for ps in kinds.values()]; t0 = time.time()
    fn = batch.with_options(cpu=spec["cpu"]) if spec.get("cpu", 4) != 4 else batch
    results = {}; skipped = {}; failed = []
    for j, r in zip(jobs, list(fn.starmap(jobs, return_exceptions=True))):
        if isinstance(r, Exception): failed.append(f"{j[0]} {j[1][0][0]}: {r!r}"[:400]); continue
        if "skipped" in r: skipped[r["fold"]] = r["skipped"]; continue
        for name, m, s, res in r["results"]: results.setdefault(name, {}).setdefault(r["fold"], {})[f"{m}-{s}"] = res
    out = dict(tag=tag, app=APP, volume=OUT_VOLUME, made=time.strftime("%Y-%m-%d %H:%M:%S GMT", time.gmtime()), seconds=round(time.time() - t0), variants=variants, ref=ref, folds=spec["folds"], passes=spec["passes"],
               skipped=skipped, failed=failed, summary=cr.summarise(results, list(variants), ref),
               scores={n: {f: {p: round(x["score"], 4) for p, x in d.items()} for f, d in R.items()} for n, R in results.items()})
    outv.reload(); os.makedirs(f"/out/{tag}", exist_ok=True); json.dump(out, open(f"/out/{tag}/summary.json", "w")); outv.commit()
    return out


def _spec(tag, variants, folds, orders, seeds, ref, cpu):
    from track2 import cloud_replay as cr
    assert re.fullmatch(r"[A-Za-z0-9._+-]+", tag), tag
    V = json.loads(open(variants[1:]).read() if variants.startswith("@") else variants) if variants else {}
    if ref and ref not in V: V = {ref: {}, **V}
    for n in V: assert re.fullmatch(r"[A-Za-z0-9._+-]+", n), f"variant name {n!r}: letters, digits, . _ + - only"
    F = cr.FOLDS if folds == "strangers" else cr.KNOWN if folds == "known" else cr.FOLDS + cr.KNOWN if folds == "all" else folds.split(",")
    modes = list(cr.MODES) if orders == "all" else orders.split(","); P = [(m, s) for m, s in cr.PASSES if m in modes]
    if seeds:
        a, _, b = seeds.partition("-"); keep = set(range(int(a), int(b or a) + 1)); P = [(m, s) for m, s in P if s in keep or m in ("chrono", "task")]
    return dict(tag=tag, variants=V, folds=F, passes=P, ref=ref or None, cpu=cpu)


def _show(out, dest):
    from track2 import cloud_replay as cr
    os.makedirs(os.path.dirname(dest), exist_ok=True); json.dump(out, open(dest, "w"), indent=1)
    print(f"\n[{out['tag']}] {out['seconds']}s cloud time; orders: chronological / grouped by task / random permutation / runs shuffled")
    for n, o in out["summary"].items():
        for g in o:
            gain = cr.line(out["summary"], n, g, "gain"); same = cr.line(out["summary"], n, g, "same_decision_as_package")
            print(f"  {n:28s} {g:10s} {cr.line(out['summary'], n, g)}" + (f"   change vs {out['ref']}: {gain}" if "gain" in next(iter(o[g].values())) else f"   share of windows with the package's decision: {same}"))
    if out["skipped"]: print("  SKIPPED (inputs missing):", json.dumps(out["skipped"], indent=1))
    if out["failed"]: print("  FAILED:", out["failed"])
    print(f"  -> {dest}; per-window outputs on volume {out['volume']}:/{out['tag']}/")


@app.local_entrypoint()
def main(tag: str, variants: str = "", folds: str = "strangers", orders: str = "all", seeds: str = "", ref: str = "v28", cpu: int = 4, wait: bool = True, out: str = ""):
    spec = _spec(tag, variants, folds, orders, seeds, ref, cpu)
    print(f"[{tag}] {len(spec['variants'])} variants x {len(spec['folds'])} folds x {len(spec['passes'])} passes", flush=True)
    if not wait:
        c = orchestrate.spawn(spec); print(f"spawned {c.object_id}; collect with: modal run track2/cloud_replay_modal.py::fetch --tag {tag}"); return
    _show(orchestrate.remote(spec), str(ROOT / f"reports/track2/{out or 'cloud-replay-' + tag}.json"))


@app.local_entrypoint()
def fetch(tag: str, out: str = ""):
    data = b"".join(outv.read_file(f"{tag}/summary.json")); _show(json.loads(data), str(ROOT / f"reports/track2/{out or 'cloud-replay-' + tag}.json"))


@app.local_entrypoint()
def check(folds: str = "all", tag: str = "v28-baseline"):
    """the v28 baseline against the real packages and against reports/track2/loso-order-v28.json."""
    from track2 import cloud_replay as cr
    res = orchestrate.remote(_spec(tag, "", folds, "all", "", "v28", 4)); S = res["summary"]["v28"]
    ref = json.load(open(ROOT / "reports/track2/loso-order-v28.json")); res["against_real_package_report"] = "reports/track2/loso-order-v28.json"
    _show(res, str(ROOT / "reports/track2/cloud-replay-v28.json"))
    if "strangers" in S: print("  ten strangers, replay:        ", cr.line(res["summary"], "v28"), "\n  ten strangers, real package:  ", cr.line(res["summary"], "v28", key="package_mean"), "  (STATE.md: 82.6 / 82.2 / 81.3 / 81.6)")
