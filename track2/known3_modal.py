"""More honest recognised-people splits of the real package (follow-up to track2/known2_*.py; 13 November).

The recognised side of the evidence rests on S1k2 / S1k3: four and two test sessions of P04 and P10. P04 and P10 have
three released sessions each, so further "one released session, another session of the same person" pairs exist:

  K3-s2    training = session 2 of P04 / P10 (+ everything of the other eight); test = their sessions 1 and 3
           (session 3 is the sealed direction, session 1 the reversed one)
  K3-s3    training = session 3 of P04 / P10; test = their sessions 1 and 2 (both reversed)
  K3-s13   training = sessions 1 and 3; test = session 2 (two released sessions; the session the classical router
           misroutes for P04)

Per split EVERYTHING is fitted without the test sessions, with the unchanged shared tooling (pattern of
track2/pop_loso_modal.py: splits registered in deep_common.KNOWN_SPLITS at run time, all GPU work through one
function, builds in the cloud, finished files skipped, one detached cloud-side orchestrator):

  general   ShallowNet x8, FBCNet x8, REVE-LoRA16 x3 + x3, InceptionMI x6     (pop_known_modal.gen_fit)
  v15       person-conditioned S32 F32 I12 R12                                (pop_known_modal.v15_fit)
  v15pe     the same under both alignments (v23 onward)                       (pop_known_permea.v15_fit_pe)
  pop       tri3 teacher, four seed sets (12 seeds), default recipe           (pop_modal.fold, fold "SPLIT:<split>";
            volume pnpl-track2-pop /runs/tri3-<split>-s{0,3,6,9}/SPLIT_<split>.pt, as for S1k2 / S1k3)
  build     exports with the shipped tools, classical fit (proteus_package.fit) on the split's training rows,
            packages a-v15 (v15 design, v15 networks), i-v26pe and j-v27pe (v26 / v27 designs, v15pe networks)
  stream    every held-out session under chrono, task, shuffle (10 draws), runshuffle (10 draws)
            (pop_known_modal.stream); for j-v27pe also the two halves of the v27 addition by configuration override:
            cfg-noocw (= v26 + sf_recognise) and cfg-nosf (= v26 + ocw)

One deviation from the shipped fit, forced by the splits: proteus_package.router_prior calibrates the router on
"session 1" of every training person. P04 / P10 have no session 1 in the training part of K3-s2 / K3-s3, so here the
person's FIRST TRAINING session takes that role (identical to the shipped rule whenever session 1 is in training).

Volume pnpl-track2-known: /<split>/general, /v15, /v15pe, /pkg, /stream and /K3-state/<run>.json (call record).

  modal run track2/known3_modal.py::selftest --split K3-s2
  modal run --detach track2/known3_modal.py::main --splits K3-s2,K3-s3
  .venv/bin/python -m track2.known3_report
"""

import json
import time
from pathlib import Path

import modal

from track2 import pop_known_modal as km
from track2 import pop_modal as pm
from track2.pop_known_modal import DATA_REMOTE, GENERAL, ORDERS, V15_BASE, V15_GROUP, V15_NSEED, VOL, vol

ROOT = Path(__file__).resolve().parents[1]
HF = Path.home() / ".cache/huggingface/hub"
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1",
                 "mne==1.13.2", "safetensors==0.8.0", "huggingface_hub==1.32.0", "peft==0.21.0", "threadpoolctl",
                 "benchopt==1.10.0", "psutil")
    .pip_install("pyriemann==0.12")
    .env({"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf"})
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_dir(HF / "models--brain-bzh--reve-base", "/hf/hub/models--brain-bzh--reve-base")
    .add_local_dir(HF / "models--brain-bzh--reve-positions", "/hf/hub/models--brain-bzh--reve-positions")
    .add_local_dir(ROOT / "vendor/competition-main/benchmark_utils", "/harness/benchmark_utils")
    .add_local_dir(ROOT / "track2/licenses", "/root/track2/licenses")
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-known3", image=image)
SPLITS = {      # held-out (person, session) pairs
    "K3-s2": [("P04", "1"), ("P04", "3"), ("P10", "1"), ("P10", "3")],
    "K3-s3": [("P04", "1"), ("P04", "2"), ("P10", "1"), ("P10", "2")],
    "K3-s13": [("P04", "2"), ("P10", "2")],
    "K3-s23": [("P04", "1"), ("P10", "1")],
}
# variant -> (design of track2/reproduce.py, person-conditioned networks of the permuted-alignment retrain?)
VARIANTS = {"a-v15": ("pnpl-proteus-gated-v15-cal", False), "i-v26pe": ("pnpl-proteus-gated-v26", True),
            "j-v27pe": ("pnpl-proteus-gated-v27", True)}
OVERRIDES = {"cfg-noocw": {"insession": {"ocw": 0.0}}, "cfg-nosf": {"sf_recognise": None}}   # on j-v27pe
# second launch (14 November, code of 23:10 UTC): v27m = v27 + population metric of the covariance heads, v27s = v27m +
# recognised-stream stack; cfg-sh75 = the stack without its shrink change; cfg-nowmap (chrono / task only) = v27 under
# the newer code, to check that the j-v27pe package of the first launch is the right reference
EXTRA = {"k-v27m": ("pnpl-proteus-gated-v27m", True), "l-v27s": ("pnpl-proteus-gated-v27s", True)}
ALLV = {**VARIANTS, **EXTRA}
OVERRIDES2 = {"cfg-sh75": {"insession": {"known_shrink": 0.75}}, "cfg-nowmap": {"insession": {"wmap": None}}}
ALLO = {**OVERRIDES, **OVERRIDES2}
VOVER = {"j-v27pe": ("cfg-noocw", "cfg-nosf"), "l-v27s": ("cfg-sh75",), "k-v27m": ("cfg-nowmap",)}
POP_SETS = (0, 3, 6, 9)
MODE_GROUPS = (("chrono", "task"), ("shuffle",), ("runshuffle",))      # one container per variant and group


def _register(split):
    from track2 import deep_common as dc
    dc.KNOWN_SPLITS[split] = list(SPLITS[split])
    return dc.KNOWN_SPLITS[split]


def _patch_router_prior(pk):
    """proteus_package.router_prior with "the person's first training session" in place of "session 1"."""
    if getattr(pk.router_prior, "_k3", False):
        return
    orig = pk.router_prior

    def router_prior(F, people_of, session_of, people, C):
        import numpy as np
        first = {q: int(np.min(session_of[people_of == q])) for q in people}
        s1 = np.where(session_of == np.array([first[q] for q in people_of]), 1, 0)
        return orig(F, people_of, s1, people, C)

    router_prior._k3 = True
    pk.router_prior = router_prior


@app.function(gpu="A10G", timeout=5 * 3600, cpu=4, memory=24576, volumes={VOL: vol, "/vol": pm.vol, "/ext": pm.ext_vol},
              retries=1, single_use_containers=True)
def gpu_job(kind, args):
    """One queue for all GPU work. kind: "gen" (split, job) | "v15" / "v15pe" (split, model, seeds) |
    "pop" (split, first seed) | "stream" (split, variant, modes, tag, cfg)."""
    split = args[0]
    _register(split)
    if kind == "gen":
        return km.gen_fit.local(*args)
    if kind == "v15":
        return km.v15_fit.local(*args)
    if kind == "v15pe":
        from track2 import pop_known_permea as pe
        return pe.v15_fit_pe.local(*args)
    if kind == "pop":
        from track2 import pop_jobs
        s0 = int(args[1])
        r = pm.fold.local(f"tri3-{split}-s{s0}", pop_jobs.TRI3, "SPLIT:" + split, [s0, s0 + 1, s0 + 2], 3, ("state",), False)
        return f"pop tri3-{split}-s{s0} {r['seconds']:.0f}s cached={bool(r.get('cached'))} test rows {len(r['idx'])}"
    if kind == "stream":
        _, variant, modes, tag, cfg = args
        return [km.stream.local(split, variant, m, ORDERS[m], None, tag, cfg) for m in modes]
    raise ValueError(kind)


@app.function(timeout=3 * 3600, cpu=16, memory=32768, volumes={VOL: vol, "/pop": pm.vol})
def build(split, variants=tuple(VARIANTS), force=False, light=False):
    """Exports, classical fit on the split's training rows and the package ZIPs (CPU); the steps of
    track2/pop_loso_modal.build for a split of this study, written into the split's own folder.
    light (second launch; only variants on the permuted-alignment networks): the same exports without the
    verification passes and without the v15 networks; the split's first build verified these exports."""
    import os
    import shutil
    import sys
    import numpy as np
    vol.reload()
    todo = [v for v in variants if force or not os.path.exists(f"{VOL}/{split}/pkg/{v}.zip")]
    if not todo:
        return f"{split} packages cached"
    t0 = time.time()
    os.environ.update(PNPL_PROTEUS_UV="1", HF_HUB_OFFLINE="1", PYTHONPATH="/harness:/root")
    sys.path.insert(0, "/harness")
    os.makedirs("/root/data/track2/official", exist_ok=True)
    if not os.path.exists("/root/data/track2/official/proteus_windows_uv.npz"):
        os.symlink(DATA_REMOTE, "/root/data/track2/official/proteus_windows_uv.npz")
    test = _register(split)
    from track2 import pop_known_build as kb
    from track2 import proteus_package as pk
    from track2 import reproduce as rp
    from track2.deep_common import train_mask
    from track2.proteus_eval import load
    _patch_router_prior(pk)
    out = Path("/tmp/build") / split
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for sub in ("general", "v15pe") if light else ("general", "v15", "v15pe"):
        shutil.copytree(f"{VOL}/{split}/{sub}", out / sub)
    (out / "pop-raw").mkdir()
    for s in POP_SETS:
        shutil.copy(f"/pop/runs/tri3-{split}-s{s}/SPLIT_{split}.pt", out / "pop-raw" / f"s{s}.pt")
    for m, n in kb.V15_SEEDS.items():
        assert len(list((out / "v15pe").glob(f"{m}-s*.pt"))) == n, f"v15pe {m}: files missing"
    import torch
    if light:
        assert all(ALLV[v][1] for v in todo), "light build: permuted-alignment variants only"
        from track2 import pop_plain
        g = out / "general"
        fb, inc = g / "final-fbcnet-ea", g / "final-inceptionmi-ea"
        kb.run([kb.PY, "-m", "track2.deep_fbcnet_branch", "export", f"{fb}.pt", f"{fb}-plain.pt"])
        kb.run([kb.PY, "-m", "track2.deep_inception_branch", "export", f"{inc}.pt", f"{inc}-plain.pt"])
        for n in ("final-reve-lora16", "final-reve-lora16-s345"):
            kb.run([kb.PY, "-m", "track2.reve_branch", "embed", g / f"{n}.pt"])
        rp.merge_reve([g / "final-reve-lora16.pt", g / "final-reve-lora16-s345.pt"], g / "final-reve-lora16-s6.pt")
        kb.run([kb.PY, "-m", "track2.v15_final", "export", out / "v15pe", out / "pcond-pe.pt", rp.V15_SPEC])
        print("[k3] pop export", pop_plain.export(str(out / "pop-raw"), str(out / "pop-tri3-plain.pt")), flush=True)
        n_tr = None
        for f in sorted(g.glob("final-*.pt")):
            if f.name.endswith("-plain.pt") or f.name.endswith("-s6.pt"):
                continue
            b = torch.load(f, map_location="cpu", weights_only=False)
            assert b["split"] == split, f
            n_tr = b["n_train"] if n_tr is None else n_tr
            assert b["n_train"] == n_tr, f
        files = dict(deep=g / "final-shallow-ea.pt", fbc=Path(f"{fb}-plain.pt"), reve=g / "final-reve-lora16-s6.pt",
                     inc=Path(f"{inc}-plain.pt"), pcond2=out / "pcond-pe.pt", pop=out / "pop-tri3-plain.pt", n_train=n_tr)
    else:
        files = kb.exports(split, out)           # shipped export tools + the checks of the known-person study
        kb.run([kb.PY, "-m", "track2.v15_final", "export", out / "v15pe", out / "pcond-pe.pt", rp.V15_SPEC])
        kb.run([kb.PY, "-m", "track2.v15_final", "verify", out / "v15pe", out / "pcond-pe.pt"])
    for f in sorted((out / "v15pe").glob("*.pt")):          # as kb.exports checks general / v15
        b = torch.load(f, map_location="cpu", weights_only=False)
        assert b["split"] == split and b["n_train"] == files["n_train"] and b.get("perm_ea"), f
    for s in POP_SETS:                                       # the teacher was trained without the test sessions
        b = torch.load(out / "pop-raw" / f"s{s}.pt", map_location="cpu", weights_only=False)
        assert b["fold"] == "SPLIT:" + split, (s, b["fold"])
    X, meta, ch, sfreq = load(DATA_REMOTE)
    tr = train_mask(meta, "SPLIT:" + split)
    te = np.zeros(len(tr), bool)
    for p, e in test:
        te |= (meta["subject"] == p) & (meta["session"].astype(str) == e)
    assert (tr == ~te).all() and int(tr.sum()) == files["n_train"], (int(tr.sum()), files["n_train"])
    idx = np.flatnonzero(tr)
    designs = rp.packages("")
    pk.ART = out
    os.makedirs(f"{VOL}/{split}/pkg", exist_ok=True)
    done = []
    for variant in todo:
        design, pe = ALLV[variant]
        cfg = dict(designs[design])
        assert "exclude" not in cfg
        for k in ("deep", "fbc", "reve", "inc", "pcond2", "pop"):
            if k in cfg:
                cfg[k] = str(files[k])
        if pe:
            cfg["pcond2"] = str(out / "pcond-pe.pt")
        assert not [k for k, v in cfg.items() if isinstance(v, str) and v.startswith("artifacts/")], cfg
        W = pk.fit(X, meta, idx, sfreq, ch, cfg)
        config = json.loads(str(W["config_json"]))
        card = dict(track="bci_decoding", note=f"recognised-people study build ({split}: fitted without {test}), not for upload",
                    design=design, split=split, test=[list(t) for t in test], n_train=int(len(idx)), config=config,
                    router_prior="first training session of each person in place of session 1")
        extras = {"reve_lora.pt": cfg["reve"], "fbcnet.pt": cfg["fbc"], "inceptionmi.pt": cfg["inc"],
                  "REVE_LICENSE.txt": pk.ROOT / "track2/licenses/REVE_LICENSE.txt",
                  "REVE_NOTICE.txt": pk.ROOT / "track2/licenses/REVE_NOTICE.txt"}
        if cfg.get("pcond2"):
            extras["pcond.pt"] = cfg["pcond2"]
        if cfg.get("pop"):
            extras["pop.pt"] = cfg["pop"]
        z = pk.write_package(W, variant, card, extras)
        shutil.copy(z, f"{VOL}/{split}/pkg/{variant}.zip.part")
        os.replace(f"{VOL}/{split}/pkg/{variant}.zip.part", f"{VOL}/{split}/pkg/{variant}.zip")
        shutil.rmtree(out / variant, ignore_errors=True)
        os.remove(z)
        vol.commit()
        done.append(variant)
    return f"{split} built {done} in {time.time() - t0:.0f}s (n_train {len(idx)})"


def _train_jobs(split):
    jobs = [("gen", (split, j)) for j in GENERAL]
    for kind in ("v15", "v15pe"):
        for m in V15_NSEED:
            for s in V15_BASE:
                seeds = [V15_BASE[s] + i for i in range(V15_NSEED[m])]
                jobs += [(kind, (split, m, seeds[i:i + V15_GROUP[m]])) for i in range(0, len(seeds), V15_GROUP[m])]
    jobs += [("pop", (split, s)) for s in POP_SETS]
    return jobs


def _stream_jobs(split, variants, overrides):
    jobs = []
    for v in variants:
        for tag, cfg in [("", None)] + [(t, ALLO[t]) for t in overrides if t in VOVER.get(v, ())]:
            jobs += [("stream", (split, v, list(g), tag, cfg)) for g in (MODE_GROUPS[:1] if tag == "cfg-nowmap" else MODE_GROUPS)]
    return jobs


def _done(kind, args):
    """Is the job's output on the volume (as the jobs themselves check)?"""
    import os
    split = args[0]
    if kind == "gen":
        return os.path.exists(f"{VOL}/{split}/general/{args[1]['name']}.pt")
    if kind in ("v15", "v15pe"):
        return os.path.exists(f"{VOL}/{split}/{kind}/{args[1]}-s{'-'.join(map(str, args[2]))}.pt")
    if kind == "pop":
        return os.path.exists(f"/vol/runs/tri3-{split}-s{args[1]}/SPLIT_{split}.pt")
    sfx = f"__{args[3]}" if args[3] else ""
    return all(os.path.exists(f"{VOL}/{split}/stream/{args[1]}__{m}{sfx}.json") for m in args[2])


@app.function(timeout=24 * 3600, cpu=2, retries=2, volumes={VOL: vol, "/vol": pm.vol})
def orchestrate(splits, variants, overrides, run):
    """Cloud-side chain (survives the client; restart-safe as track2/pop_loso_modal.orchestrate: every spawned call is
    recorded on the volume and a restart re-attaches to it). Training of every split is queued first; per split,
    when its training is done: build, then the streams."""
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor
    state_path = f"{VOL}/K3-state/{run}.json"
    lock = threading.Lock()
    vol.reload()
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}

    def reload():
        with lock:
            vol.reload()
            pm.vol.reload()

    def say(s):
        print(f"[k3 {time.strftime('%H:%M:%S')}] {s}", flush=True)

    def save():
        with lock:
            os.makedirs(os.path.dirname(state_path), exist_ok=True)
            json.dump(state, open(state_path + ".tmp", "w"))
            os.replace(state_path + ".tmp", state_path)
            vol.commit()

    def call(fn, kind, args):
        key = json.dumps([kind, args], sort_keys=True, default=str)
        with lock:
            if key in state:
                return modal.FunctionCall.from_id(state[key])
            c = fn.spawn(kind, args) if fn is gpu_job else fn.spawn(*args)
            state[key] = c.object_id
            return c

    def gather(calls, what):
        bad = 0
        for (k, a), c in calls:
            try:
                r = c.get()
                say(f"{what} {str(r)[:220]}")
            except Exception as e:
                reload()
                if _done(k, a):
                    say(f"{what} {str(a)[:100]}: call failed ({e!r}) but the output exists"[:400])
                else:
                    bad += 1
                    say(f"FAILED {what} {str(a)[:140]}: {e!r}"[:600])
        return bad

    reload()
    tcalls = {s: [((k, a), call(gpu_job, k, a)) for k, a in _train_jobs(s) if not _done(k, a)] for s in splits}
    save()
    say(f"{splits}: {sum(len(v) for v in tcalls.values())} training jobs queued or re-attached")
    summary = {}

    def tail(split):
        if gather(tcalls[split], f"train {split}"):
            summary[split] = "training failed"
            return []
        try:
            c = call(build, "build", (split, list(variants)))
            save()
            say(c.get())
        except Exception as e:
            summary[split] = f"build failed: {e!r}"[:400]
            say(f"FAILED build {split}: {e!r}"[:600])
            return []
        reload()
        out = [((k, a), call(gpu_job, k, a)) for k, a in _stream_jobs(split, variants, overrides) if not _done(k, a)]
        save()
        say(f"{split}: {len(out)} stream jobs queued or re-attached")
        summary[split] = "streams queued"
        return out

    streams = []
    with ThreadPoolExecutor(len(splits)) as ex:
        for calls in ex.map(tail, splits):
            streams += calls
    bad = gather(streams, "stream")
    say(f"done: {summary}; failed streams {bad}")
    return summary


@app.function(timeout=12 * 3600, cpu=1, volumes={VOL: vol})
def stream_only(splits, variants, overrides):
    """Streams of built splits through THIS launch's own GPU queue (the main orchestrator queues a split's streams
    behind the training jobs of the other splits; finished stream files are skipped by either)."""
    vol.reload()
    calls = [((k, a), gpu_job.spawn(k, a)) for s in splits for k, a in _stream_jobs(s, variants, overrides) if not _done(k, a)]
    print(f"[k3-streams] {splits}: {len(calls)} stream jobs queued", flush=True)
    out = []
    for (k, a), c in calls:
        try:
            out.append(str(c.get())[:300])
        except Exception as e:
            out.append(f"FAILED {str(a)[:140]}: {e!r}"[:600])
        print(out[-1], flush=True)
    return out


@app.function(timeout=12 * 3600, cpu=1, retries=2, volumes={VOL: vol, "/vol": pm.vol})
def extra_orchestrate(splits, variants, overrides):
    """Second launch: per split, wait until its networks and teacher exist (trained by the first launch), build the
    extra variants from the code of THIS launch (light build) and stream them through this launch's own queue."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()

    def reload():
        with lock:
            vol.reload()
            pm.vol.reload()

    def say(s):
        print(f"[k3x {time.strftime('%H:%M:%S')}] {s}", flush=True)

    def one(split):
        need = [(k, a) for k, a in _train_jobs(split) if k != "v15"]
        while True:
            reload()
            if all(_done(k, a) for k, a in need):
                break
            time.sleep(90)
        say(f"{split}: networks and teacher complete")
        try:
            say(build.remote(split, list(variants), False, True))
        except Exception as e:
            say(f"FAILED build {split}: {e!r}"[:800])
            return []
        reload()
        calls = [((k, a), gpu_job.spawn(k, a)) for k, a in _stream_jobs(split, variants, overrides) if not _done(k, a)]
        say(f"{split}: {len(calls)} stream jobs queued")
        return calls

    with ThreadPoolExecutor(len(splits)) as ex:
        groups = list(ex.map(one, splits))
    out = []
    for calls in groups:
        for (k, a), c in calls:
            try:
                out.append(str(c.get())[:300])
            except Exception as e:
                out.append(f"FAILED {str(a)[:140]}: {e!r}"[:600])
            say(out[-1])
    return out


@app.local_entrypoint()
def extra(splits: str = "K3-s2,K3-s3,K3-s13", variants: str = ",".join(EXTRA), overrides: str = ",".join(OVERRIDES2)):
    """Detached: modal run --detach track2/known3_modal.py::extra"""
    call = extra_orchestrate.spawn(splits.split(","), variants.split(","), [o for o in overrides.split(",") if o])
    print("extra orchestrator call", call.object_id, splits, variants, overrides, flush=True)


@app.local_entrypoint()
def streams(splits: str = "K3-s2", variants: str = ",".join(VARIANTS), overrides: str = ",".join(OVERRIDES)):
    call = stream_only.spawn(splits.split(","), variants.split(","), [o for o in overrides.split(",") if o])
    print("stream orchestrator call", call.object_id, splits, flush=True)


@app.function(timeout=3600, cpu=16, memory=32768, volumes={VOL: vol, "/vol": pm.vol, "/ext": pm.ext_vol})
def selftest_remote(split="K3-s2"):
    """Container check (CPU): split masks, the classical fit of the v26 design with the router-prior rule of this
    study on the split's training rows (no deep parts), design names, teacher corpus, local calls."""
    import os
    import sys
    os.environ.update(PNPL_PROTEUS_UV="1", HF_HUB_OFFLINE="1", PYTHONPATH="/harness:/root")
    sys.path.insert(0, "/harness")
    test = _register(split)
    import numpy as np
    from track2 import pop_jobs
    from track2 import pop_known_build as kb
    from track2 import pop_known_permea as pe
    from track2 import proteus_package as pk
    from track2 import reproduce as rp
    from track2.deep_common import train_mask
    from track2.proteus_eval import load
    _patch_router_prior(pk)
    X, meta, ch, sfreq = load(DATA_REMOTE)
    _, mtr, _, n = km._train_rows(split)
    tr = train_mask(meta, "SPLIT:" + split)
    designs = rp.packages("")
    t0 = time.time()
    cfg = {k: v for k, v in designs[VARIANTS["j-v27pe"][0]].items() if k not in ("deep", "fbc", "reve", "inc", "pcond2", "pop")}
    W = pk.fit(X, meta, np.flatnonzero(tr), sfreq, ch, cfg, log=lambda *a: None)
    config = json.loads(str(W["config_json"]))
    ses = {p: sorted(set(mtr["session"][mtr["subject"] == p].astype(str).tolist())) for p in ("P01", "P04", "P10")}
    return dict(split=split, test=test, n_train=n, n_train_mask=int(tr.sum()), n_test=int((~tr).sum()), train_sessions=ses,
                fit_seconds=round(time.time() - t0), fit_keys=len(W), people=config["people"], router_bias=config.get("router_bias"),
                sf_recognise=config.get("sf_recognise"), ocw=config["insession"].get("ocw"),
                designs=[d in designs for d, _ in VARIANTS.values()], tri3=sorted(pop_jobs.TRI3), seed_sets=pop_jobs.SEED_SETS,
                corpus=sorted(os.listdir("/ext/aligned"))[:8], pop_runs=len(os.listdir("/vol/runs")),
                local_calls=[callable(km.gen_fit.local), callable(km.v15_fit.local), callable(pe.v15_fit_pe.local), callable(pm.fold.local),
                             callable(km.stream.local)], kb_root=str(kb.ROOT), jobs=len(_train_jobs(split)),
                stream_jobs=len(_stream_jobs(split, list(VARIANTS), list(OVERRIDES))))


@app.local_entrypoint()
def selftest(split: str = "K3-s2"):
    print(json.dumps(selftest_remote.remote(split), indent=1, default=str))


@app.local_entrypoint()
def main(splits: str = "K3-s2,K3-s3", variants: str = ",".join(VARIANTS), overrides: str = ",".join(OVERRIDES), run: str = ""):
    """Detached: modal run --detach track2/known3_modal.py::main --splits K3-s2,K3-s3
    --run <name> re-attaches to the call record of an earlier launch (finished files are skipped in any case)."""
    run = run or time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    call = orchestrate.spawn(splits.split(","), variants.split(","), [o for o in overrides.split(",") if o], run)
    print("orchestrator call", call.object_id, splits, variants, overrides, "run", run, flush=True)
