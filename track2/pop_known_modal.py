"""Honest known-person test of the real package (job G): deep components trained on a split's
training rows WITH saved models, and the streamed package under different delivery orders.

Split S1k2 / S1k3 (track2.deep_common.KNOWN_SPLITS): training = every released window except the
later sessions of P04 / P10 (sessions 2-3, resp. 3); test = those sessions. Nothing on the existing
volumes holds models for these splits (pnpl-track2-v15 and pnpl-track2-seen keep fold probabilities
only), so every deep component is retrained here with the shipped recipes, unchanged:

  general   ShallowNet x8, FBCNet x8, REVE-LoRA16 x3 + x3, InceptionMI x6 (track2/reproduce.py DEEP_JOBS;
            deep_cnn.run_fold / deep_reve.run_fold on the training rows, blob layout of modal_deep.py)
  v15       person-conditioned S32 F32 I12 R12 (v15_core.final_train on the training rows; seed sets
            A + B and seed groups of v15_modal.py)
  (the tri3 teacher of the split exists: volume pnpl-track2-pop /runs/tri3-<split>-s*/SPLIT_<split>.pt)

Volume pnpl-track2-known: /<split>/general/<name>.pt, /<split>/v15/<model>-s<seeds>.pt (finished files
are skipped), /<split>/pkg/<variant>.zip (uploaded by track2/pop_known_build.py),
/<split>/stream/<variant>__<order>[__<tag>].json (results of `stream`).

  modal run --detach track2/pop_known_modal.py::train --split S1k2      # cloud-side fan-out
  .venv/bin/python -m track2.pop_known_build S1k2                        # exports, fits, package variants
  modal run --detach track2/pop_known_modal.py::run --split S1k2        # all variants x delivery orders
  .venv/bin/python -m track2.pop_known_report S1k2                       # reports/track2/known-order.json

`stream`: the package ZIP is loaded as on the worker (Solver.load_model, device cuda, inference
budget off), and every held-out session is fed one window at a time to a fresh copy of the model
(deepcopy + reset_state per stream, as benchmark_utils.streaming.predict_streams). Order modes as
track2/modal_fullscale_rehearsal.py: chrono, task (runs grouped by task name), shuffle (random
permutation of the session's windows), runshuffle (runs in random order). Recorded per window: class
probabilities, the recognition gate (StreamModel._known), the router's and the deep person
classifier's top person and confidence. `swap` replaces one running statistic by its chronological
value (see _install_hooks).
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
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1",
                 "mne==1.13.2", "safetensors==0.8.0", "huggingface_hub==1.32.0", "peft==0.21.0", "threadpoolctl",
                 "benchopt==1.10.0", "psutil")
    .env({"HF_HUB_OFFLINE": "1", "HF_HOME": "/hf"})
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_dir(HF / "models--brain-bzh--reve-base", "/hf/hub/models--brain-bzh--reve-base")
    .add_local_dir(HF / "models--brain-bzh--reve-positions", "/hf/hub/models--brain-bzh--reve-positions")
    .add_local_dir(ROOT / "vendor/competition-main/benchmark_utils", "/harness/benchmark_utils")
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-known", image=image)
vol = modal.Volume.from_name("pnpl-track2-known", create_if_missing=True)
VOL = "/out"

TASK = {"ea_order": "task"}   # the shipped ShallowNet / FBCNet / REVE recipes (track2/reproduce.py)
GENERAL = [
    dict(kind="cnn", name="final-shallow-ea", cfg={"model": "shallow", "lr": 0.0006, **TASK}, seeds=list(range(8))),
    dict(kind="cnn", name="final-fbcnet-ea", cfg={"model": "fbcnet", **TASK}, seeds=list(range(8))),
    dict(kind="reve", name="final-reve-lora16",
         cfg={"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30], **TASK}, seeds=[0, 1, 2]),
    dict(kind="reve", name="final-reve-lora16-s345",
         cfg={"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30], **TASK}, seeds=[3, 4, 5]),
    dict(kind="cnn", name="final-inceptionmi-ea", cfg={"model": "inceptionmi"}, seeds=list(range(6))),
]
V15_BASE = {"A": 200, "B": 300}
V15_NSEED = {"shallow": 16, "fbcnet": 16, "inceptionmi": 6, "reve": 6}
V15_GROUP = {"shallow": 8, "fbcnet": 4, "inceptionmi": 2, "reve": 2}
VARIANTS = ("a-v15", "b-v21", "c-v22", "d-v12cal")
ORDERS = {"chrono": [0], "task": [0], "shuffle": list(range(10)), "runshuffle": list(range(10))}


def _train_rows(split):
    from track2.deep_common import load, train_mask
    X, meta, ch, _ = load(DATA_REMOTE)
    tr = train_mask(meta, "SPLIT:" + split)
    return X[tr], {k: v[tr] for k, v in meta.items()}, ch, int(tr.sum())


@app.function(gpu="A10G", timeout=4 * 3600, cpu=4, memory=32768, volumes={VOL: vol}, retries=1)
def gen_fit(split, job):
    import io
    import os
    import torch
    path = f"{VOL}/{split}/general/{job['name']}.pt"
    vol.reload()
    if os.path.exists(path):
        return f"{path} cached"
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, ch, n = _train_rows(split)
    people = sorted(set(meta["subject"].tolist()))
    if job["kind"] == "cnn":
        from track2.deep_cnn import run_fold
        r = run_fold(job["cfg"], None, job["seeds"], "cuda", X, meta, log=lambda s: None)
        blob = dict(cfg=job["cfg"], seeds=job["seeds"], prior=r["prior"], people=people,
                    states=[m.state_dict() for m in r["models"]])
    else:
        from track2.deep_reve import run_fold
        cfg = {**job["cfg"], "return_state": True}
        r = run_fold(cfg, None, job["seeds"], "cuda", X, meta, ch, log=print)
        blob = dict(cfg=cfg, seeds=job["seeds"], prior=r["prior"], ch_names=ch, states=r["state"], people=people)
    blob.update(split=split, n_train=n, seconds=time.time() - t0, gpu=torch.cuda.get_device_name(0))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.BytesIO()
    torch.save(blob, buf)
    open(path, "wb").write(buf.getvalue())
    vol.commit()
    return f"{path} {time.time() - t0:.0f}s"


@app.function(gpu="A10G", timeout=5 * 3600, cpu=4, memory=32768, volumes={VOL: vol}, retries=1)
def v15_fit(split, model, seeds):
    import io
    import os
    import torch
    from track2 import v15_core as v
    path = f"{VOL}/{split}/v15/{model}-s{'-'.join(map(str, seeds))}.pt"
    vol.reload()
    if os.path.exists(path):
        return f"{path} cached"
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, ch, n = _train_rows(split)
    r = v.final_train(model, X, meta, ch, seeds, "cuda")
    r.update(seconds=time.time() - t0, split=split, n_train=n, gpu=torch.cuda.get_device_name(0))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.BytesIO()
    torch.save(r, buf)
    open(path, "wb").write(buf.getvalue())
    vol.commit()
    return f"{path} {r['seconds']:.0f}s"


# ------------------------------------------------------------------ streaming the packaged model
def _make_order(d, rows, mode, seed):
    """Delivery order of one session's rows (modal_fullscale_rehearsal.make_order)."""
    import numpy as np
    run = d["run"].astype(int)
    idx = rows[np.lexsort((d["start"][rows], run[rows]))]
    rng = np.random.default_rng(seed)
    if mode == "shuffle":
        idx = rng.permutation(idx)
    elif mode == "task":
        idx = idx[np.lexsort((d["start"][idx], d["task"][idx].astype(str)))]
    elif mode == "runshuffle":
        runs = rng.permutation(np.unique(run[idx]))
        idx = np.concatenate([idx[run[idx] == r] for r in runs])
    elif mode != "chrono":
        raise ValueError(mode)
    return idx


SWAPS = ("pcond_ea", "pcond_evidence", "class_mean", "router_evidence", "balance", "deep_ea")


def _install_hooks(mod, model):
    """Class-level hooks on the loaded submission module (deep copies of the model keep them).

    Recording: before every window the running statistics are stored under the window's row (hook["rec"]);
    every branch's output and the blend before balancing are kept for the window (hook["br"]).
    One-quantity swap (hook["swap"] = set of names, hook["ref"] = the record of a chronological pass): before
    the window is processed, the named statistic is replaced by the value it had for the SAME window in the
    chronological pass, everything else follows the delivered order:
      pcond_ea        causal EA of the person-conditioned networks (PCond2Branch.A, n)
      pcond_evidence  their accumulated person evidence (E of S, F and S+F)
      class_mean      the classical views' running means (set so that this window's update lands on the
                      chronological mean; the window counter is left alone)
      router_evidence the router's accumulated evidence
      balance         the running class balance of the output (q and its window counter; q2 / qt of the non-robust
                      in-session finish)
      deep_ea         causal EA of the general branches (ShallowNet, FBCNet, REVE, InceptionMI)"""
    import numpy as np
    SM = mod.StreamModel
    hook = {"row": None, "rec": {}, "br": {}, "swap": set(), "ref": None}
    cp = lambda v: np.array(v, dtype=np.float64, copy=True)

    def gen_eas(m):   # general branches' EA holders (object, covariance attribute, counter attribute)
        out = []
        if hasattr(m, "deep_S"):
            out.append((m, "deep_S", "deep_n"))
        if getattr(m, "fbc", None) is not None:
            out.append((m.fbc, "S", "n"))
        for h in ("reve", "inc"):
            if getattr(m, h, None) is not None:
                out.append((getattr(m, h).obj, "S", "n"))
        return out

    orig_step = SM.step

    def step(self, feats, raw=None):
        row, Q = hook["row"], getattr(self, "pcond2", None)
        sw, r = hook["swap"], (hook["ref"] or {}).get(hook["row"])
        if sw and r is not None:
            if "class_mean" in sw:
                a = max(1. / (self.cfg["k0"] + self.n + 1), self.cfg["min_step"])
                self.mean = {b: (r["mean_post"][b] - a * feats[b]) / (1. - a) for b in self.views}
            if "router_evidence" in sw:
                self.E = cp(r["E"])
            if "balance" in sw:
                self.q, self.q2, self.qt = cp(r["q"]), cp(r["q2"]), cp(r["qt"])
            if "pcond_ea" in sw and Q is not None:
                Q.A, Q.n = cp(r["QA"]), r["Qn"]
            if "pcond_evidence" in sw and Q is not None:
                Q.E = {k: cp(v) for k, v in r["QE"].items()}
            if "deep_ea" in sw:
                for (o, S, n), (S0, n0) in zip(gen_eas(self), r["gen"]):
                    setattr(o, S, cp(S0))
                    setattr(o, n, n0)
        rec = None
        if not sw:
            rec = dict(E=cp(self.E), q=cp(self.q), q2=cp(self.q2), qt=cp(self.qt),
                       gen=[(cp(getattr(o, S)), getattr(o, n)) for o, S, n in gen_eas(self)])
            if Q is not None:
                rec.update(QA=cp(Q.A), Qn=Q.n, QE={k: cp(v) for k, v in Q.E.items()})
        hook["br"] = {}
        out = orig_step(self, feats, raw)
        if rec is not None:
            rec["mean_post"] = {b: cp(v) for b, v in self.mean.items()}
            rec["n_post"] = self.n
            hook["rec"][row] = rec
        return out

    SM.step = step
    orig_finish = SM._finish

    def finish(self, p):   # "balance": the window counter that sets the balance step is the chronological one too
        r = (hook["ref"] or {}).get(hook["row"])
        if "balance" in hook["swap"] and r is not None:
            n, self.n = self.n, r["n_post"]
            try:
                return orig_finish(self, p)
            finally:
                self.n = n
        return orig_finish(self, p)

    SM._finish = finish
    return hook


def _hook_branches(mod, model, hook):
    """Record each deep branch's probabilities and the blend handed to the balancing step."""
    import numpy as np
    SM = mod.StreamModel

    def wrap(cls, name, keys, arg=False):
        orig = getattr(cls, name)

        def w(self, *a, **k):
            out = orig(self, *a, **k)
            vals = [a[0]] if arg else (out if len(keys) > 1 else [out])
            for key, v in zip(keys, vals):
                hook["br"][key] = np.asarray(v, np.float64).copy()
            return out
        setattr(cls, name, w)

    wrap(SM, "_finish", ["blend"], arg=True)
    if getattr(model, "pcond2", None) is not None:
        Q = type(model.pcond2)
        wrap(Q, "step_sf", ["S", "F"])
        wrap(Q, "step_inc", ["I"])
        wrap(Q, "step_reve", ["R"])
    else:
        wrap(SM, "deep_step", ["S"])
        if getattr(model, "fbc", None) is not None:
            wrap(type(model.fbc), "step", ["F"])
        if getattr(model, "inc", None) is not None:
            wrap(type(model.inc.obj), "step", ["I"])
        if getattr(model, "reve", None) is not None:
            wrap(type(model.reve.obj), "step", ["R"])


@app.function(gpu="A10G", timeout=4 * 3600, cpu=4, memory=16384, volumes={VOL: vol})
def stream(split, variant, mode, seeds, swap=None, tag="", cfg=None):
    import copy
    import importlib.util
    import os
    import sys
    import tempfile
    import zipfile
    import numpy as np
    import torch
    name = f"{variant}__{mode}" + (f"__{tag}" if tag else "")
    out_path = f"{VOL}/{split}/stream/{name}.json"
    vol.reload()
    if os.path.exists(out_path):
        return f"{out_path} cached"
    os.environ["PNPL_BUDGET_OFF"] = "1"
    sys.path.insert(0, "/harness")
    from track2.deep_common import KNOWN_SPLITS
    d = np.load(DATA_REMOTE)
    X = d["X"]
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    ses = d["session"].astype(str)
    tmp = Path(tempfile.mkdtemp())
    zipfile.ZipFile(f"{VOL}/{split}/pkg/{variant}.zip").extractall(tmp)
    spec = importlib.util.spec_from_file_location("pkg", tmp / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = dict(sfreq=120., n_classes=3, device="cuda", ch_names=[str(c) for c in d["ch_names"]], n_chans=41, n_times=480,
                submission_dir=tmp)
    t0 = time.time()
    model = mod.Solver.__new__(mod.Solver).load_model(meta)
    if cfg:    # configuration override of the built package (one level of merging for dict values such as "insession")
        with np.load(tmp / "weights.npz", allow_pickle=False) as w:
            weights = {k: w[k] for k in w.files}
        base = json.loads(str(weights["config_json"]))
        over = {k: ({**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v) for k, v in cfg.items()}
        model = mod.StreamModel(weights, meta, overrides=over)
    load_s = time.time() - t0
    hook = _install_hooks(mod, model)
    _hook_branches(mod, model, hook)
    people = [str(p).split("/")[-1] for p in model.cfg["people"]]
    r5 = lambda v: [round(float(x), 5) for x in v]

    def one_pass(order_mode, seed):
        o = dict(rows=[], P=[], known=[], router_top=[], router_max=[], sf_top=[], g_sf=[], br={})
        for s, e in KNOWN_SPLITS[split]:
            rows = _make_order(d, np.flatnonzero((subj == s) & (ses == e)), order_mode, seed)
            m = copy.deepcopy(model)       # as benchmark_utils.streaming.fresh_model
            m.reset_state()
            for i in rows:
                hook["row"] = int(i)
                with torch.inference_mode():
                    p = m.decision(X[i:i + 1])[0]
                post = np.exp(m.E - m.E.max())
                post /= post.sum()
                Q = getattr(m, "pcond2", None)
                o["rows"].append(int(i))
                o["P"].append(r5(p))
                o["known"].append(round(float(m._known), 4))
                o["router_top"].append(int(post.argmax()))
                o["router_max"].append(round(float(post.max()), 4))
                o["sf_top"].append(int(np.argmax(Q.post_sf)) if Q is not None else -1)
                o["g_sf"].append(round(float(Q.g_sf), 4) if Q is not None else -1.0)
                for k, v in hook["br"].items():
                    o["br"].setdefault(k, []).append(r5(v))
        return o

    if swap:   # reference pass in chronological order; then the named statistics are forced in the re-ordered passes
        one_pass("chrono", 0)
        hook["ref"], hook["rec"] = hook["rec"], {}
        hook["swap"] = set(swap.split("+"))
    passes = []
    for seed in seeds:
        t1 = time.time()
        r = one_pass(mode, seed)
        r.update(seed=seed, seconds=round(time.time() - t1))
        passes.append(r)
        print(name, "seed", seed, f"{time.time() - t1:.0f}s", flush=True)
    out = dict(split=split, variant=variant, mode=mode, swap=swap, tag=tag, cfg=cfg, people=people, gpu=torch.cuda.get_device_name(0),
               load_s=round(load_s, 1), seconds=round(time.time() - t0), passes=passes)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"))
    vol.commit()
    return f"{out_path} {time.time() - t0:.0f}s"


# ------------------------------------------------------------------ cloud-side fan-out (survives a dropped client)
@app.function(timeout=8 * 3600, cpu=1)
def orchestrate(jobs):
    """jobs: list of (kind, args). One remote call fans everything out (the last triggered function of a detached
    run is the one that is kept alive) and waits for all of it."""
    fns = {"gen": gen_fit, "v15": v15_fit, "stream": stream}
    calls = [(k, a, fns[k].spawn(*a)) for k, a in jobs]
    out = []
    for k, a, c in calls:
        try:
            out.append(str(c.get())[:300])
        except Exception as e:
            out.append(f"FAILED {k} {str(a)[:120]}: {e!r}"[:600])
        print(out[-1], flush=True)
    return out


def _train_jobs(split, only=""):
    jobs = []
    if only in ("", "gen"):
        jobs += [("gen", (split, j)) for j in GENERAL]
    if only in ("", "v15"):
        for m in V15_NSEED:
            for s in V15_BASE:
                seeds = [V15_BASE[s] + i for i in range(V15_NSEED[m])]
                jobs += [("v15", (split, m, seeds[i:i + V15_GROUP[m]])) for i in range(0, len(seeds), V15_GROUP[m])]
    return jobs


@app.local_entrypoint()
def train(split: str = "S1k2", only: str = ""):
    """Detached: modal run --detach track2/pop_known_modal.py::train --split S1k2"""
    jobs = _train_jobs(split, only)
    call = orchestrate.spawn(jobs)
    print("orchestrator call", call.object_id, len(jobs), "jobs", flush=True)


@app.local_entrypoint()
def run(split: str = "S1k2", variants: str = ",".join(VARIANTS), modes: str = ",".join(ORDERS), swap: str = "", tag: str = "",
        n_seeds: int = 0, cfg: str = ""):
    """Detached: all variants x delivery orders (one container per variant and order mode).
    --swap <quantity>[+<quantity>]: one-quantity swap diagnosis for the given variants / modes."""
    jobs = []
    for v in variants.split(","):
        for m in modes.split(","):
            seeds = ORDERS[m][:n_seeds] if n_seeds else ORDERS[m]
            jobs.append(("stream", (split, v, m, seeds, swap or None, tag or (f"swap-{swap}" if swap else ""),
                                    json.loads(cfg) if cfg else None)))   # --tag cfg-<name> --cfg '<json>': override
    call = orchestrate.spawn(jobs)
    print("orchestrator call", call.object_id, len(jobs), "jobs", flush=True)
