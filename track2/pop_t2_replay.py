"""Teacher search 2: a teacher judged by the DOWNSTREAM score (exact replay of the real fold packages).

Round 11 recorded, for the ten stranger folds and every delivery order, what the in-session heads of the real
package see (track2/insession_r11_dump_modal.py; local copy .cache/track2/r11/dump). The heads do not feed back
into the package, so a different teacher only changes two recorded inputs of the replay engine
(track2/insession_r11_engine.py):

  teachers['t3']        the teacher's fused posterior of every window
  G['osc'|'sh'|'slow']  Gram matrices of the x-head views = the inputs of the teacher's three read-out layers, seeds
                        concatenated, normalised as the package does (RobustHeadsX: osc and slow with the running
                        z-score `_xnorm`, sh as it is)

Both are recomputed here for a new teacher on the SAME windows in the SAME delivered order of every recorded pass
(the teacher runs its own causal Euclidean alignment over the delivered windows, so the order matters), with the
package's own PopBranch code on a plain export (track2/pop_plain.py), and substituted in the replay.

  teacher  = a folder .cache/track2/t2/teachers/<name>/<Pxx>.pt of plain exports, one per fold (trained without Pxx)
  readout  = "net" (the network's own read-out layers) or a refitted read-out (track2/pop_t2_heads.py), file
             .cache/track2/t2/heads/<teacher>/<readout>/<Pxx>.npz
  design   = "v26" (the candidate design: x views with 4 state components partialled out, 6 back-teaching passes,
             weight 0.5, gate 0.6 / 0.3) | "v24" | "v26-oracle" ...

  python -m track2.pop_t2_replay export tri3-6 tri3-feats-s0 tri3-feats-s3   # fold blobs -> plain exports
  python -m track2.pop_t2_replay check tri3-6       # recomputed old teacher == recorded inputs (t3, Gram matrices)
  python -m track2.pop_t2_replay run tri3-6 [readout ...]   # passes + replay; table against the recorded teacher
  python -m track2.pop_t2_replay eval <teacher> <run> ...   # fetch a trained variant's fold blobs, export, passes, replay
Stores: passes .cache/track2/t2/pass/<teacher>/<fold>/<mode>-<seed>.npz, scores .cache/track2/t2/results.jsonl.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from track2.insession_r11_lib import ALL, C11, DUMP, FOLDS, ORDERS, PEOPLE, ROOT, have, meta, score, sessions

T2 = ROOT + "/.cache/track2/t2"
STORE = T2 + "/results.jsonl"
XV = ("osc", "sh", "slow")
CZ = {"osc": True, "sh": False, "slow": True}          # the package's x-head normalisation (cfg xheads, "norm": "cz")
V26 = dict(partial=("pc", 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3)
DESIGNS = {"v24": {}, "v26": V26, "v26-oracle": dict(V26, teachers=["oracle"], xteach="T"),
           "v26-nox": dict(V26, groups=[], back=0.0, partial=None),      # no heads on the teacher's features
           "v22": dict(groups=[], retro=False)}
PROCS = int(os.environ.get("T2_PROCS", 7))
V22S = {"O": (0.1, 0.75), "D": (0.3, 0.3), "A": (0.3, 0.3), "E": (1.0, 0.15)}     # the co-taught covariance heads


# ---- views derived from the same head inputs (S seeds; osc = (S, 288 filters, 4 segments), sh = (S, 40 filters, 57 bins))
def _split(f, S, k, part):
    a = np.asarray(f, np.float64).reshape(S, -1, k)
    m = a.mean(-1, keepdims=True)
    return (a - m).ravel() if part == "d" else m.ravel()


VIEWS = {   # name: (function of the feature dict and the number of seeds, running z-score as the package's "cz")
    "oscm": (lambda F, S: _split(F["osc"], S, 4, "m"), True),     # log-power of every filter, mean over the four segments
    "oscd": (lambda F, S: _split(F["osc"], S, 4, "d"), True),     # ... each segment relative to that mean: within-window dynamics,
    "shm": (lambda F, S: _split(F["sh"], S, 57, "m"), True),      #     free of any offset that is constant over the window
    "shd": (lambda F, S: _split(F["sh"], S, 57, "d"), True),
    "shz": (lambda F, S: np.asarray(F["sh"], np.float64), True),  # sh with the running z-score
}
XD = {"oscd": (0.3, 0.3), "shd": (0.3, 0.15), "slow": (0.3, 0.15)}
XM = {"oscm": (0.3, 0.3), "shm": (0.3, 0.15), "slow": (0.3, 0.15)}
X24 = {"osc": (0.3, 0.3), "sh": (0.3, 0.15), "slow": (0.3, 0.15)}
ORA = dict(teachers=["oracle"], xteach="T")
DESIGNS.update({
    "v26-dyn": dict(V26, groups=[XD], pviews=tuple(XD)), "v26-mean": dict(V26, groups=[XM], pviews=tuple(XM)),
    "v26+dyn": dict(V26, groups=[{**X24, "oscd": (0.3, 0.15), "shd": (0.3, 0.1)}], pviews=XV + ("oscd", "shd")),
    "v26-shz": dict(V26, groups=[{"osc": (0.3, 0.3), "shz": (0.3, 0.15), "slow": (0.3, 0.15)}], pviews=("osc", "shz", "slow")),
    "v26-dyn-oracle": dict(V26, groups=[XD], pviews=tuple(XD), **ORA), "v26-mean-oracle": dict(V26, groups=[XM], pviews=tuple(XM), **ORA),
    "v26+dyn-oracle": dict(V26, groups=[{**X24, "oscd": (0.3, 0.15), "shd": (0.3, 0.1)}], pviews=XV + ("oscd", "shd"), **ORA),
    "v26-nox-oracle": dict(V26, groups=[], back=0.0, partial=None, **ORA),
    "v26-x-osc": dict(V26, groups=[{"osc": X24["osc"]}], pviews=("osc",)), "v26-x-sh": dict(V26, groups=[{"sh": X24["sh"]}], pviews=("sh",)),
    "v26-x-slow": dict(V26, groups=[{"slow": X24["slow"]}], pviews=("slow",)),
    "v26-x-oscsh": dict(V26, groups=[{"osc": X24["osc"], "sh": X24["sh"]}], pviews=("osc", "sh")),
    "v26-x2": dict(V26, groups=[{k: (l, 2 * a) for k, (l, a) in X24.items()}]),          # x exponents doubled
    # the recorded teacher's member logits (S seeds x 3 streams x 3 classes, running z-score) as a low-dimensional view
    "v26+pz": dict(V26, groups=[{**X24, "pz": (0.3, 0.15)}], pviews=XV + ("pz",)), "v26-pz": dict(V26, groups=[{"pz": (0.3, 0.3)}], pviews=("pz",)),
    "v26+pz-nopart": dict(V26, groups=[{**X24, "pz": (0.3, 0.15)}]),
    "v26-split": dict(V26, groups=[{"oscm": (0.3, 0.2), "oscd": (0.3, 0.2), "shm": (0.3, 0.1), "shd": (0.3, 0.1), "slow": (0.3, 0.15)}],
                      pviews=("oscm", "oscd", "shm", "shd", "slow")),
})
_X = {}


def data():
    if not _X:
        d = np.load(ROOT + "/data/track2/official/proteus_windows_uv.npz")
        _X["X"] = d["X"]
    return _X["X"]


def cz_rows(Z):
    """Rows after the running z-score of RobustHeadsX._xnorm (window t uses windows 0..t); float64."""
    Z = np.asarray(Z, np.float64)
    n = np.arange(1, len(Z) + 1, dtype=np.float64)[:, None]
    m = np.cumsum(Z, 0) / n
    sd = np.sqrt(np.maximum(np.cumsum(Z * Z, 0) / n - m * m, 0.0))
    sd[0] = 1.0
    big = n > 5
    cs = np.cumsum(np.where(big, sd, 0.0), 0)
    floor = 0.1 * np.maximum(np.where(big, cs / np.maximum(n - 5, 1), sd), 1e-6)
    return (Z - m) / np.maximum(sd, floor)


def gram(Z, cz):
    Z = cz_rows(Z) if cz else np.asarray(Z, np.float64)
    return Z @ Z.T


# ------------------------------------------------------------------ teachers
def export(name, *runs):
    """Fold blobs .cache/track2/t2/raw/<run>/<Pxx>.pt (pop_modal / pop_t2_modal, want "state") -> plain exports."""
    import shutil
    import tempfile
    from track2 import pop_plain
    os.makedirs(f"{T2}/teachers/{name}", exist_ok=True)
    for p in PEOPLE:
        tmp = tempfile.mkdtemp()
        for r in runs:
            src = f"{T2}/raw/{r}/{p}.pt"
            if os.path.exists(src):
                shutil.copy(src, f"{tmp}/{r}.pt")
        if not os.listdir(tmp):
            continue
        s = pop_plain.export(tmp, f"{T2}/teachers/{name}/{p}.pt")
        assert s["fold"] == p and p not in s["people"], (s["fold"], s["people"])
        print(name, p, "seeds", s["seeds"], flush=True)
        shutil.rmtree(tmp)


class Readout:
    """A refitted read-out of the three streams (track2/pop_t2_heads.py): per seed and stream a linear map on the
    stream's head input minus a causal running mean of the delivered windows (shrunk to the training mean by k0
    pseudo-windows); kind "plain" = no centring. Fusion as the network: (p_osc + p_sh + 0.5 p_slow) / 2.5, seed mean."""

    def __init__(self, path):
        z = np.load(path)
        self.kind, self.k0 = str(z["kind"]), float(z["k0"])
        self.W = {v: z["W_" + v].astype(np.float64) for v in XV}      # (S, 3, d)
        self.b = {v: z["b_" + v].astype(np.float64) for v in XV}      # (S, 3)
        self.mu0 = {v: z["mu0_" + v].astype(np.float64) for v in XV}  # (S, d)
        self.sd = {v: z["sd_" + v].astype(np.float64) for v in XV}    # (S, d) fixed feature scale
        self.sw = z["stream_w"].astype(np.float64)
        self.reset()

    def reset(self):
        self.sum, self.n = {v: 0.0 for v in XV}, 0

    def step(self, feats):
        self.n += 1
        p = 0.0
        for w, v in zip(self.sw, XV):
            S = self.W[v].shape[0]
            f = np.asarray(feats[v], np.float64).reshape(S, -1)
            if self.kind == "plain":
                x = (f - self.mu0[v]) / self.sd[v]
            else:
                self.sum[v] = self.sum[v] + f
                x = (f - (self.k0 * self.mu0[v] + self.sum[v]) / (self.k0 + self.n)) / self.sd[v]
            z = np.einsum("skd,sd->sk", self.W[v], x) + self.b[v]
            e = np.exp(z - z.max(1, keepdims=True))
            p = p + w * (e / e.sum(1, keepdims=True)).mean(0)
        return p / self.sw.sum()


def _pass(job):
    """One recorded pass with one teacher: posteriors of every read-out and the x-view Gram matrices."""
    import torch
    torch.set_num_threads(1)
    name, fold, mode, seed, readouts, views = job
    dst = f"{T2}/pass/{name}/{fold}/{mode}-{seed}.npz"
    have_ = dict(np.load(dst)) if os.path.exists(dst) else {}
    need = [r for r in readouts if "s0_t_" + r not in have_]
    vneed = [v for v in views if "s0_G_" + v not in have_]
    if have_ and not need and not vneed:
        return dst
    sys.path.insert(0, ROOT + "/vendor/competition-main")
    from track2 import proteus_submission as sub
    X = data()
    br = sub.PopBranch(f"{T2}/teachers/{name}/{fold[5:]}.pt")
    ro = {r: Readout(f"{T2}/heads/{name}/{r}/{fold[5:]}.npz") for r in need if r != "net"}
    z = np.load(f"{DUMP}/{fold}/{mode}-{seed}.npz")
    out = dict(have_)
    for j in range(int(z["n_sessions"])):
        rows = z[f"s{j}_rows"]
        br.reset_state()
        for r in ro.values():
            r.reset()
        T = {r: [] for r in need}
        F = {v: [] for v in XV}
        FX = {v: [] for v in vneed}
        pop = []
        for i in rows:
            o = br.step_raw(X[i])
            if "net" in T:
                T["net"].append(o["fused"].astype(np.float64))
            for r, R in ro.items():
                T[r].append(R.step(br.feats))
            for v in vneed:
                FX[v].append(VIEWS[v][0](br.feats, br.S))
            if not have_:
                pop.append(np.stack([o[k] for k in ("osc", "sh", "slow", "fused")]))
                for v in XV:
                    F[v].append(br.feats[v])
        for r in need:
            out[f"s{j}_t_{r}"] = np.asarray(T[r])
        for v in vneed:
            out[f"s{j}_G_{v}"] = gram(np.asarray(FX[v]), VIEWS[v][1])
        if not have_:
            out[f"s{j}_rows"] = rows
            out[f"s{j}_pop"] = np.asarray(pop, np.float32)
            for v in XV:
                out[f"s{j}_G_{v}"] = gram(np.asarray(F[v]), CZ[v])
    out["n_sessions"] = z["n_sessions"]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez(dst + ".part.npz", **out)
    os.replace(dst + ".part.npz", dst)
    return dst


def passes(name, readouts=("net",), folds=FOLDS, orders=ALL, views=()):
    jobs = [(name, f, m, s, tuple(r for r in readouts if r[:2] not in ("f:", "m:", "x:", "h:")), tuple(views)) for f in folds for (m, s) in orders if have(f, m, s)]
    t0 = time.time()
    with Pool(PROCS) as pool:
        for _ in pool.imap_unordered(_pass, jobs, chunksize=1):
            pass
    print(f"[t2] passes {name} {list(readouts)}: {len(jobs)} in {time.time() - t0:.0f}s", flush=True)


def fused(pop, spec):
    """Another fusion of the stored stream posteriors (n, 4, 3) [osc, sh, slow, fused; seed means]:
    "f:<w_osc>,<w_sh>,<w_slow>[,<power>]" = weighted mean of the streams, then p ** power (renormalised by the engine)."""
    w = [float(a) for a in spec[2:].split(",")]
    p = sum(wi * pop[:, i].astype(np.float64) for i, wi in enumerate(w[:3])) / sum(w[:3])
    return p ** w[3] if len(w) > 3 else p


def substituted(fold, mode, seed, name, readout, views=True, post=True):
    """Engine inputs of a recorded pass with the teacher's posterior and / or its feature views replaced."""
    ss = sessions(fold, mode, seed, light=True)
    if name == "recorded":
        return ss
    z = np.load(f"{T2}/pass/{name}/{fold}/{mode}-{seed}.npz")
    out = []
    for j, s in enumerate(ss):
        assert (z[f"s{j}_rows"] == s["rows"]).all()
        G, T = dict(s["G"]), dict(s["teachers"])
        if views:
            G.update({k[len(f"s{j}_G_"):]: z[k] for k in z.files if k.startswith(f"s{j}_G_")})
        if post:
            if readout.startswith("f:"):
                T["t3"] = fused(z[f"s{j}_pop"], readout)
            elif readout.startswith("h:"):       # "h:<view>:<w>": the network's fused posterior (stream weights 2.5 in all) plus the
                from track2.pop_t2_views import HAND      # cross-person read-out of a fixed raw-window view with weight w
                _, hv, hw = readout.split(":")
                t0 = z[f"s{j}_t_net"] / z[f"s{j}_t_net"].sum(1, keepdims=True)
                T["t3"] = (2.5 * t0 + float(hw) * np.load(f"{HAND}/P_{hv}.npy", mmap_mode="r")[np.asarray(s["rows"])]) / (2.5 + float(hw))
            elif readout.startswith("x:"):       # "x:<teacher>": the posterior of ANOTHER teacher (its own network read-out)
                T["t3"] = np.load(f"{T2}/pass/{readout[2:]}/{fold}/{mode}-{seed}.npz")[f"s{j}_t_net"]
            elif readout.startswith("m:"):       # "m:<a>+<b>": mean of stored read-outs
                T["t3"] = np.mean([z[f"s{j}_t_{r}"] / z[f"s{j}_t_{r}"].sum(1, keepdims=True) for r in readout[2:].split("+")], 0)
            else:
                T["t3"] = z[f"s{j}_t_{readout}"]
        out.append(dict(s, G=G, teachers=T))
    return out


# ------------------------------------------------------------------ replay
def _job(j):
    from track2.insession_r11_engine import engine
    name, readout, design, part, fold, mode, seed = j
    ss = substituted(fold, mode, seed, name, readout, views=part in ("all", "views"), post=part in ("all", "post"))
    if "pz" in design:       # only for the recorded teacher (its member logits are part of the recording)
        ss = [dict(s, G=dict(s["G"], pz=gram(s["popz"].reshape(len(s["rows"]), -1), True))) for s in ss]
    if design.startswith("v26+2:") or design.startswith("v26o+2:"):
        # the feature views of a SECOND teacher (its recorded passes) as three more x views next to the first teacher's:
        # "v26+2:<teacher>[:<factor>]" (exponents = factor x the x24 exponents, default 0.5); "v26o+2:" = with true labels
        parts_ = design.split(":")
        t2n, fac = parts_[1], float(parts_[2]) if len(parts_) > 2 else 0.5
        nss = []
        for si, s_ in enumerate(ss):
            z2 = np.load(f"{T2}/pass/{t2n}/{fold}/{mode}-{seed}.npz")
            assert (z2[f"s{si}_rows"] == s_["rows"]).all()
            nss.append(dict(s_, G=dict(s_["G"], **{v + "2": z2[f"s{si}_G_{v}"] for v in XV})))
        ss = nss
        cfg = dict(V26, groups=[{**X24, **{v + "2": (l, fac * a) for v, (l, a) in X24.items()}}], pviews=XV + tuple(v + "2" for v in XV),
                   **(ORA if design.startswith("v26o") else {}))
    else:
        cfg = dict(DESIGNS[design])
    for v in cfg.pop("hand", ()):
        from track2.pop_t2_views import hand
        H = hand(v)
        ss = [dict(s, G=dict(s["G"], **{v: gram(H[np.sort(s["rows"])][np.argsort(np.argsort(s["rows"]))], True)})) for s in ss]
    outs = [engine(s, **cfg)[0] for s in ss]
    rows = np.concatenate([s["rows"] for s in ss])
    y = np.concatenate([s["y"] for s in ss])
    T = np.concatenate([np.asarray(s["teachers"]["t3"], float) for s in ss])
    seg = np.concatenate([np.full(len(s["rows"]), i) for i, s in enumerate(ss)])
    Tb = T / T.sum(1, keepdims=True)
    Tb = np.concatenate([Tb[seg == i] / Tb[seg == i].mean(0) for i in range(len(ss))])     # session-balanced (not causal)
    return json.dumps(list(j)), dict(score=score(rows, np.concatenate(outs))[0], t_raw=score(rows, T)[0], t_bal=score(rows, Tb)[0])


def load_store():
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try:
                d = json.loads(line)
                done[d["key"]] = d["res"]
            except Exception:
                pass
    return done


def key(name, readout, design, part, fold, mode, seed):
    return json.dumps([name, readout, design, part, fold, mode, seed])


def replay(cands, design="v26", folds=FOLDS, orders=ALL):
    """cands: list of (teacher, readout, part) with part = "all" | "post" (posterior only) | "views" (features only)."""
    done = load_store()
    todo = [(n, r, design, pt, f, m, s) for (n, r, pt) in cands for (m, s) in orders for f in folds
            if key(n, r, design, pt, f, m, s) not in done and have(f, m, s)]
    t0 = time.time()
    if todo:
        with Pool(PROCS) as pool, open(STORE, "a") as fh:
            for k, res in pool.imap_unordered(_job, todo, chunksize=2):
                fh.write(json.dumps(dict(key=k, res=res)) + "\n")
                fh.flush()
                done[k] = res
        print(f"[t2] replay {len(todo)} jobs, {time.time() - t0:.0f}s", flush=True)
    return done


def table(done, cand, design="v26", folds=FOLDS, orders=ORDERS, field="score"):
    n, r, pt = cand
    out = {}
    for kind, os_ in orders.items():
        per = np.array([[done[key(n, r, design, pt, f, m, s)][field] for f in folds] for (m, s) in os_])
        out[kind] = dict(mean=float(per.mean()), per=per.mean(0), draws=per.mean(1))
    return out


# fixed views computed from the raw window (track2/pop_t2_views.py), tested as a fifth CO-TAUGHT head ("c"), as a
# member of the x group with the state partialled out ("x"), and with true labels
for _v in ("traj", "trajm", "aec", "burst", "cfc", "psd", "evk", "ilag"):
    for _e in (0.15, 0.3):
        DESIGNS[f"v26+c:{_v}:{_e}"] = dict(V26, spec={**V22S, _v: (0.3, _e)}, hand=(_v,))
        DESIGNS[f"v26+x:{_v}:{_e}"] = dict(V26, groups=[{**X24, _v: (0.3, _e)}], pviews=XV + (_v,), hand=(_v,))
    DESIGNS[f"v26+c:{_v}-oracle"] = dict(V26, spec={**V22S, _v: (0.3, 0.3)}, hand=(_v,), **ORA)

REF = ("recorded", "net", "all")


def show(done, cands, design="v26", ref=REF, folds=FOLDS, per=True, ref_design="v26"):
    """Gains are against the RECORDED teacher under the v26 design, whatever the design of the candidates."""
    R = table(done, ref, ref_design, folds)
    kinds = list(ORDERS)
    kr = "random permutation"
    print("%-44s %s || gain vs %s: %s | up (random) | sd draws || teacher acc raw / session-balanced (random)" % (
        f"design {design}, ten strangers", " | ".join(k[:6] for k in kinds), ref[0], " | ".join(k[:6] for k in kinds)))
    res = {}
    for c in [ref] + [c for c in cands if c != ref]:
        dsg = ref_design if c == ref else design
        try:
            r = table(done, c, dsg, folds)
        except KeyError:
            continue
        a_raw, a_bal = table(done, c, dsg, folds, field="t_raw")[kr], table(done, c, dsg, folds, field="t_bal")[kr]
        dp, gd = r[kr]["per"] - R[kr]["per"], r[kr]["draws"] - R[kr]["draws"]
        lab = c[0] + ("" if c[1] == "net" else ":" + c[1]) + ("" if c[2] == "all" else " [" + c[2] + "]")
        print("%-44s %s || %s | %2d/%d | %.2f || %.1f / %.1f" % (
            lab[:44], " | ".join("%5.2f" % r[k]["mean"] for k in kinds), " | ".join("%+5.2f" % (r[k]["mean"] - R[k]["mean"]) for k in kinds),
            (dp > 0.05).sum(), len(dp), gd.std(ddof=1), a_raw["mean"], a_bal["mean"]), flush=True)
        if per:
            print("%44s per person (random) %s | teacher (bal) %s" % ("", " ".join("%+5.1f" % v for v in dp), " ".join("%4.0f" % v for v in a_bal["per"])))
        res[lab] = dict({k: dict(mean=r[k]["mean"], gain=r[k]["mean"] - R[k]["mean"], per=r[k]["per"].round(2).tolist(),
                                 sd_gain_draws=float((r[k]["draws"] - R[k]["draws"]).std(ddof=1)) if len(r[k]["draws"]) > 1 else None)
                         for k in kinds}, teacher_acc_raw=a_raw["per"].round(1).tolist(), teacher_acc_balanced=a_bal["per"].round(1).tolist())
    return res


def check(name="tri3-6"):
    """The old teacher recomputed here against the recording: posterior, stream posteriors and Gram matrices."""
    passes(name)
    worst = dict(t3=0.0, pop=0.0, **{v: 0.0 for v in XV})
    for f in FOLDS:
        for (m, s) in ALL:
            z = np.load(f"{T2}/pass/{name}/{f}/{m}-{s}.npz")
            for j, ses in enumerate(sessions(f, m, s, light=True)):
                worst["t3"] = max(worst["t3"], float(np.abs(z[f"s{j}_t_net"] - ses["teachers"]["t3"]).max()))
                for v in XV:
                    G0 = ses["G"][v]
                    worst[v] = max(worst[v], float(np.abs(z[f"s{j}_G_{v}"] - G0).max() / np.abs(G0).max()))
        print(f, "max |posterior - recorded| %.1e; Gram matrices, max relative difference: %s" % (worst["t3"], {v: "%.1e" % worst[v] for v in XV}), flush=True)
    done = replay([REF, (name, "net", "all")])
    show(done, [(name, "net", "all")])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        export(sys.argv[2], *sys.argv[3:])
    elif cmd == "check":
        check(*sys.argv[2:])
    elif cmd == "eval":       # eval <teacher> <run> [<run> ...]: fetch the fold blobs, export, passes, replay
        from track2.pop_t2_modal import fetch
        name, runs = sys.argv[2], sys.argv[3:]
        got = fetch(runs)
        assert all(v == len(PEOPLE) for v in got.values()), got
        if not all(os.path.exists(f"{T2}/teachers/{name}/{p}.pt") for p in PEOPLE):
            export(name, *runs)
        passes(name)
        cands = [(name, "net", pt) for pt in os.environ.get("T2_PARTS", "all").split(",")]
        replay([REF], "v26")
        for design in os.environ.get("T2_DESIGN", "v26").split(","):
            show(replay(cands, design), cands, design, per="NOPER" not in os.environ)
    elif cmd == "run":
        name, ros = sys.argv[2], sys.argv[3:] or ["net"]
        xv = [v for v in os.environ.get("T2_VIEWS", "").split(",") if v]
        passes(name, ros, views=xv)
        cands = [(name, r, pt) for r in ros for pt in os.environ.get("T2_PARTS", "all").split(",")]
        replay([REF], "v26")
        for design in os.environ.get("T2_DESIGN", "v26").split(","):
            show(replay(cands, design), cands, design, per="NOPER" not in os.environ)
