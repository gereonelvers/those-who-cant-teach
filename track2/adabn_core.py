"""Causal adaptation of the deep branches' normalisation statistics (AdaBN-style), GPU side.  Launcher track2/adabn_modal.py,
replay hook track2/adabn_prep.py, report track2/adabn_report.py -> reports/track2/norm-stats-adapt.md / .json.

What the four person-conditioned networks of o-v29k normalise with (track2/proteus_submission.py, PCond2Branch):
  input      one causal Euclidean alignment per stream shared by all four (A = k0 * prior + sum x x^T / T over windows 0..t including the
             current one, a = (A / n)^-1/2 x, per-window channel means removed); REVE additionally z-scores every channel of every window
             (to_reve) and has only LayerNorm / RMSNorm inside, i.e. no running statistics at all.
  BatchNorm  ShallowNet one (after the spatial conv), FBCNet one (after the per-band spatial conv), InceptionMI eight (six inception
             modules, two residual convs); all in eval mode with the training running statistics.
  dormant    the package already holds variants 'adabn' (S, F, I: running BN moments over windows 0..t shrunk to the training ones with
             weight adabn_k0 windows) and 'frc' (every network: the read-out input re-centred by the stream's running feature mean, prior
             frc_k0 windows); o-v29k ships all four networks 'plain'.

Arms (declared in reports/track2/norm-stats-adapt.md before any run):
  ctl   this module's branch with nothing changed (must equal the package window for window)
  A1    BN statistics of S, F, I replaced by the stream's own, computed layer by layer (each layer on the outputs of the already adapted
        layers before it, all three crops) from windows 0..t-1 at checkpoints t = 20, 40, 80, 160, then every 160; in force from window t
        to the next checkpoint; the training statistics before window 20.  REVE unchanged.
  A2    as A1 with mean and second moment mixed 0.5 training + 0.5 stream.
  A3    the package's own dormant 'adabn' on S, F, I (per window, current window included, prior weight adabn_k0).  REVE unchanged.
  A4    A3 + the package's dormant 'frc' on REVE (its LayerNorm network's only adaptable stream statistic).
The person evidence, gates and routing always come from the plain features (as the package's own adabn code does), so only the four
deep terms change; they enter the package blend linearly (p += w_k * term_k), which is what makes the replay substitution exact."""
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from track2 import r23b_core as c

OUT = "/ab"
ARMS = {"ctl": dict(mode="plain"), "A1": dict(mode="ckpt", alpha=1.0), "A2": dict(mode="ckpt", alpha=0.5),
        "A3": dict(mode="run"), "A4": dict(mode="run", frcR=True)}
BN_NETS = ("S", "F", "I")
CHUNK = 96          # crops per forward in the statistics passes
say = lambda *a: print("[adabn]", *a, flush=True)


def is_ck(t):
    return t in (20, 40, 80) or (t >= 160 and t % 160 == 0)


class _Stop(Exception):
    pass


RAW = {}


def prepare(mod):
    """r23b's recorder and memo (shared pure functions across the variants of one window), except that a call with a non-default
    BatchNorm is never memoised (it is variant specific and may update running statistics)."""
    raw = {n: getattr(mod, n) for n in ("shallow_features_bn", "fbcnet_features_bn", "inception_features_fused")}
    c.install(mod)
    memo = {n: getattr(mod, n) for n in raw}

    def fS(q, x, bn=None):
        return memo["shallow_features_bn"](q, x) if bn is None else raw["shallow_features_bn"](q, x, bn)

    def fF(q, x, spectra, bn=None):
        return memo["fbcnet_features_bn"](q, x, spectra) if bn is None else raw["fbcnet_features_bn"](q, x, spectra, bn)

    def fI(q, x, bn=None):
        return memo["inception_features_fused"](q, x) if bn is None else raw["inception_features_fused"](q, x, bn)
    mod.shallow_features_bn, mod.fbcnet_features_bn, mod.inception_features_fused = fS, fF, fI
    RAW[id(mod)] = raw
    return raw


def make_aq(mod):
    PQ = mod.PCond2Branch
    raw = RAW[id(mod)]

    class AQ(PQ):
        def setup(self, arm):
            o = ARMS[arm]
            self.arm, self.mode, self.alpha = arm, o["mode"], float(o.get("alpha", 1.0))
            if self.mode == "run":
                w2 = {k: dict(v) for k, v in self.w.obj.items()}
                for k in BN_NETS:
                    if k in w2:
                        w2[k]["variant"] = "adabn"
                if o.get("frcR"):
                    w2["R"]["variant"] = "frc"
                self.w = mod._Shared(w2)
            self.ck_s = 0.

        def reset_state(self):
            super().reset_state()
            self.hist, self.ck = [], {}

        def align(self, x):
            t = self.fn
            if getattr(self, "mode", "plain") == "ckpt" and is_ck(t) and len(self.hist) == t:
                t0 = time.perf_counter()
                with torch.inference_mode():
                    for k in BN_NETS:
                        if k in self.keys:
                            self.ck[k] = self._collect(k)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                self.ck_s += time.perf_counter() - t0
            a = super().align(x)
            if getattr(self, "mode", "plain") == "ckpt":
                self.hist.append(a)
            return a

        def _bn(self, k):
            if getattr(self, "mode", "plain") != "ckpt":
                return super()._bn(k)
            st = self.ck.get(k)
            if st is None:
                return None

            def bn(h, d, eps):
                mu, var = st[id(d)]
                return F.batch_norm(h, mu, var, d["bn_w"], d["bn_b"], False, 0.0, eps)
            return bn

        def _collect(self, k):
            """per BN layer of network k: (mean, var) for windows 0..t-1, layer by layer (a layer's statistics are taken on the outputs of
            the earlier layers normalised with their adapted statistics), pooled over the three crops; mixed with the training ones."""
            w = self.w.obj
            xa = torch.as_tensor(np.stack(self.hist)).to(self.device)
            crops = torch.cat([xa[..., o:o + self.crop] for o in self.offsets])
            T = crops.shape[-1]
            if k == "S":
                fwd = lambda x, bn: raw["shallow_features_bn"](w["S"]["q"], x, bn)
            elif k == "F":
                if T not in w["F"]["spectra"]:
                    w["F"]["spectra"][T] = [torch.fft.rfft(h, n=T + h.shape[-1] - 1) for h in w["F"]["q"]["fir"]]
                fwd = lambda x, bn: raw["fbcnet_features_bn"](w["F"]["q"], x, w["F"]["spectra"][T], bn)
            else:
                fwd = lambda x, bn: raw["inception_features_fused"](w["I"]["q"], x, bn)
            final, a = {}, self.alpha
            for _ in range(64):
                acc, tgt = {}, []

                def bn(h, d, eps):
                    key = id(d)
                    if key in final:
                        return F.batch_norm(h, final[key][0], final[key][1], d["bn_w"], d["bn_b"], False, 0.0, eps)
                    red = (0,) + tuple(range(2, h.dim()))
                    hd = h.double()
                    s1, s2, n = hd.sum(red), (hd * hd).sum(red), h.numel() // h.shape[1]
                    if key in acc:
                        p = acc[key]
                        acc[key] = (p[0] + s1, p[1] + s2, p[2] + n)
                    else:
                        acc[key] = (s1, s2, n)
                        tgt.append(d)
                    raise _Stop
                for i in range(0, len(crops), CHUNK):
                    try:
                        fwd(crops[i:i + CHUNK], bn)
                    except _Stop:
                        pass
                if not acc:
                    return final
                d = tgt[0]
                s1, s2, n = acc[id(d)]
                ms = s1 / n
                vs = (s2 / n - ms * ms).clamp_min(0)
                mu0, v0 = d["bn_mean"].double(), d["bn_var"].double()
                mu = (1 - a) * mu0 + a * ms
                var = ((1 - a) * (v0 + mu0 * mu0) + a * (vs + ms * ms) - mu * mu).clamp_min(0)
                final[id(d)] = (mu.float(), var.float())
            raise RuntimeError("more than 64 BatchNorm layers")

    return AQ


def new_q(AQ, Q0, arm):
    q = copy.copy(Q0)
    q.__dict__.pop("_r23b", None)
    q.__class__ = AQ
    q.setup(arm)
    q.reset_state()
    return q


def describe(mod, model, Q0):
    """what the package normalises with (for the report)."""
    w = Q0.w.obj
    nbn = {}
    for k in BN_NETS:
        cnt = []

        def bn(h, d, eps):
            cnt.append(int(h.shape[1]))
            return F.batch_norm(h, d["bn_mean"], d["bn_var"], d["bn_w"], d["bn_b"], False, 0.0, eps)
        x = torch.zeros(2, 41, Q0.crop, device=Q0.device)
        raw = RAW[id(mod)]
        with torch.inference_mode():
            if k == "S":
                raw["shallow_features_bn"](w["S"]["q"], x, bn)
            elif k == "F":
                T = x.shape[-1]
                sp = [torch.fft.rfft(h, n=T + h.shape[-1] - 1) for h in w["F"]["q"]["fir"]]
                raw["fbcnet_features_bn"](w["F"]["q"], x, sp, bn)
            else:
                raw["inception_features_fused"](w["I"]["q"], x, bn)
        nbn[k] = dict(layers=len(cnt), channels=cnt)
    cfg = model.cfg
    return dict(variants={k: w[k]["variant"] for k in Q0.keys}, bn_layers=nbn, adabn_k0=Q0.bn_k0, frc_k0=Q0.frc_k0, ea_k0=Q0.k0,
                weights={q: float(cfg.get(q, 0.)) for q in ("deep_w", "fbc_w", "reve_w", "inc_w")}, reweight=bool(cfg.get("pcond2_reweight")),
                rvh=bool(cfg.get("rvh")), bf16=bool(cfg.get("pcond2_bf16")), crops=list(Q0.offsets), reve_offsets=list(Q0.reve_offsets),
                mu_norm={k: float(w[k]["mu"].norm()) for k in Q0.keys}, seeds={k: int(w[k]["heads"]["gamma"].shape[0]) for k in Q0.keys})


# ------------------------------------------------------------------ strangers: the four deep terms per variant on the recorded passes
def fold_terms(fold, passes, arms=tuple(ARMS), limit=0, commit=None):
    """per recorded pass of the round-11 dump (/known/R11/dump/<fold>/<mode>-<seed>.npz): every stream delivered window by window through
    the fold's o-v29k person-conditioned branch, once per variant; output /ab/terms/<fold>/<mode>-<seed>.npz with s<j>_rows,
    s<j>_<variant>_<k> (k in S F I R; variant 'pkg' = the package's own class), s<j>_gsf, weights."""
    t00 = time.time()
    odir = f"{OUT}/terms{'-smoke' if limit else ''}/{fold}"
    os.makedirs(odir, exist_ok=True)
    todo = [p for p in passes if not os.path.exists(f"{odir}/{p[0]}-{p[1]}.npz")]
    if not todo:
        return dict(fold=fold, cached=len(passes))
    mod, model = c.load_package(fold)
    prepare(mod)
    AQ = make_aq(mod)
    Q0 = model.pcond2
    desc = describe(mod, model, Q0)
    bf16 = desc["bf16"]
    say(fold, json.dumps(desc))
    d, M = c.load_meta()
    X = d["X"]
    VARS = ["pkg"] + list(arms)
    proof, timing, tv = {}, {}, {v: 0. for v in VARS}
    ck_s = 0.
    nwin = 0
    for mode, seed in todo:
        t0 = time.time()
        z = np.load(f"{c.KNOWN}/R11/dump/{fold}/{mode}-{seed}.npz")
        res = dict(weights=json.dumps(desc["weights"]), reweight=np.array(int(desc["reweight"])))
        ns = int(z["n_sessions"])
        for j in range(ns):
            rows = z[f"s{j}_rows"].astype(int)
            if limit:
                rows = rows[:limit]
            Qs = {}
            for v in VARS:
                if v == "pkg":
                    q = copy.copy(Q0)
                    q.__dict__.pop("_r23b", None)
                    q.reset_state()
                else:
                    q = new_q(AQ, Q0, v)
                q.ext_gate = None
                Qs[v] = q
            n = len(rows)
            out = {v: np.zeros((4, n, 3)) for v in VARS}
            gsf = np.zeros(n)
            for a_, i in enumerate(rows):
                c.CUR["cache"] = {}
                raw_x = model._prepare(X[i:i + 1])[0]
                for v in VARS:
                    q = Qs[v]
                    tq = time.perf_counter()
                    with torch.inference_mode():
                        q.align(raw_x)
                        dS, dF = q.step_sf()
                        dR = q.step_reve(bf16)
                        dI = q.step_inc()
                    tv[v] += time.perf_counter() - tq
                    for kk, val in zip("SFIR", (dS, dF, dI, dR)):
                        out[v][kk_i(kk), a_] = np.asarray(val, np.float64)
                    if v == "pkg":
                        gsf[a_] = q.g_sf
                nwin += 1
            c.CUR["cache"] = {}
            res[f"s{j}_rows"] = rows
            res[f"s{j}_gsf"] = gsf
            for v in VARS:
                for kk in "SFIR":
                    res[f"s{j}_{v}_{kk}"] = out[v][kk_i(kk)]
                if v in Qs and hasattr(Qs[v], "ck_s"):
                    ck_s += Qs[v].ck_s
            for kk in "SFIR":
                rec = z[f"s{j}_br_{kk}"][:n]
                proof[f"{mode}-{seed}/s{j}/{kk}"] = dict(pkg_vs_record=float(np.abs(out["pkg"][kk_i(kk)] - rec).max()),
                                                         ctl_vs_pkg=float(np.abs(out["ctl"][kk_i(kk)] - out["pkg"][kk_i(kk)]).max()) if "ctl" in out else None,
                                                         moved={v: float(np.abs(out[v][kk_i(kk)] - out["pkg"][kk_i(kk)]).mean()) for v in VARS})
            del Qs
            torch.cuda.empty_cache()
        res["n_sessions"] = np.array(ns)
        tmp = f"{odir}/{mode}-{seed}.tmp.npz"
        np.savez(tmp, **res)
        os.replace(tmp, f"{odir}/{mode}-{seed}.npz")
        if commit is not None:
            commit()
        timing[f"{mode}-{seed}"] = round(time.time() - t0, 1)
        say(fold, mode, seed, f"{timing[f'{mode}-{seed}']}s", "max pkg vs record",
            max(v["pkg_vs_record"] for k, v in proof.items() if k.startswith(f"{mode}-{seed}/")))
    rep = dict(fold=fold, passes=[list(p) for p in todo], describe=desc, proof=proof, timing=timing, seconds=round(time.time() - t00, 1),
               per_variant_ms_per_window={v: round(1000 * t / max(nwin, 1), 2) for v, t in tv.items()}, ckpt_seconds=round(ck_s, 2), windows=nwin,
               gpu=torch.cuda.get_device_name(0))
    json.dump(rep, open(f"{odir}/report-{int(time.time())}.json", "w"), indent=1)
    if commit is not None:
        commit()
    return dict(fold=fold, seconds=rep["seconds"], timing=timing, per_variant_ms_per_window=rep["per_variant_ms_per_window"],
                proof_pkg_max=max(v["pkg_vs_record"] for v in proof.values()),
                proof_ctl_max=max((v["ctl_vs_pkg"] or 0.) for v in proof.values()), describe=desc)


def kk_i(k):
    return "SFIR".index(k)


# ------------------------------------------------------------------ returning sessions: the whole package streamed, variants in lock-step
def stream_session(split, person, session, passes, arms=tuple(ARMS), limit=0, commit=None):
    from track2 import pop_known_modal as km
    t0 = time.time()
    odir = f"{OUT}/ret{'-smoke' if limit else ''}/{split}__{person}-{session}"
    os.makedirs(odir, exist_ok=True)
    todo = [(m, s) for m, s in passes if not os.path.exists(f"{odir}/{m}-{s}.npz")]
    if not todo:
        return dict(split=split, person=person, session=session, cached=len(passes))
    mod, model = c.load_package(split)
    prepare(mod)
    AQ = make_aq(mod)
    Q0 = model.pcond2
    desc = describe(mod, model, Q0)
    VARS = ["pkg"] + list(arms)
    d, M = c.load_meta()
    X = d["X"]
    srows = np.flatnonzero((M["subject"] == person) & (M["session"] == session))
    res = []
    for mode, seed in todo:
        t1 = time.time()
        rows = km._make_order(d, srows, mode, seed)
        if limit:
            rows = rows[:limit]
        models = {}
        for nm in VARS:
            m = copy.deepcopy(model)
            if nm != "pkg":
                m.pcond2 = new_q(AQ, Q0, nm)
            m.reset_state()
            models[nm] = m
        n, nv = len(rows), len(VARS)
        rec = {q: np.zeros((nv, n, 3), np.float32) for q in ("P", "blend", "S", "F", "I", "R")}
        rec.update(known=np.zeros((nv, n), np.float32), g_sf=np.zeros((nv, n), np.float32))
        tv = np.zeros(nv)
        for a_, i in enumerate(rows):
            c.CUR["cache"] = {}
            c.CUR["run"] = int(M["run"][i])
            for vi, nm in enumerate(VARS):
                m = models[nm]
                tq = time.perf_counter()
                with torch.inference_mode():
                    p = m.decision(X[i:i + 1])[0]
                tv[vi] += time.perf_counter() - tq
                Q = m.pcond2
                rec["P"][vi, a_], rec["blend"][vi, a_] = p, m._r23b_blend
                for q in "SFIR":
                    rec[q][vi, a_] = Q._r23b[q]
                rec["known"][vi, a_], rec["g_sf"][vi, a_] = m._known, Q.g_sf
        c.CUR["cache"] = {}
        ck_s = {nm: round(float(getattr(models[nm].pcond2, "ck_s", 0.)), 2) for nm in VARS}
        chk = dict(found=False)
        fp = f"{c.KNOWN}/{split}/stream/{c.PKG}__{mode}.json"
        if os.path.exists(fp):
            ps = [x for x in json.load(open(fp))["passes"] if x.get("seed") == seed]
            if ps:
                ref = {}
                for x in ps:
                    ref.update(zip(x["rows"], x["P"]))
                if all(int(i) in ref for i in rows):
                    Pr = np.array([ref[int(i)] for i in rows])
                    chk = dict(found=True, max_abs_diff=float(np.abs(Pr - rec["P"][0]).max()), same_decision=float((Pr.argmax(1) == rec["P"][0].argmax(1)).mean()))
        y, bh = M["y"][rows], M["bh"][rows]
        sc = {nm: round(c.cell_score(rec["P"][vi].argmax(1), y, bh), 3) for vi, nm in enumerate(VARS)}
        deep = {nm: round(c.cell_score(sum(desc["weights"][q] * rec[k][vi] for k, q in zip("SFRI", ("deep_w", "fbc_w", "reve_w", "inc_w"))).argmax(1), y, bh), 3)
                for vi, nm in enumerate(VARS)}
        tmp = f"{odir}/{mode}-{seed}.tmp.npz"
        np.savez_compressed(tmp, rows=rows, y=y, bh=bh, variants=np.array(VARS), check=json.dumps(chk), **rec)
        os.replace(tmp, f"{odir}/{mode}-{seed}.npz")
        r = dict(mode=mode, seed=seed, n=n, seconds=round(time.time() - t1, 1), check=chk, final=sc, deep=deep,
                 ctl_vs_pkg=float(np.abs(rec["P"][VARS.index("ctl")] - rec["P"][0]).max()) if "ctl" in VARS else None,
                 ctl_same=float((rec["P"][VARS.index("ctl")].argmax(1) == rec["P"][0].argmax(1)).mean()) if "ctl" in VARS else None,
                 ms_per_window={nm: round(1000 * float(t) / n, 1) for nm, t in zip(VARS, tv)}, ckpt_seconds=ck_s)
        say(f"{split} {person} s{session} {mode}-{seed}: {json.dumps(r)}")
        res.append(r)
        del models
        if commit is not None:
            commit()
    out = dict(split=split, person=person, session=session, variants=VARS, passes=res, describe=desc, seconds=round(time.time() - t0, 1),
               gpu=torch.cuda.get_device_name(0))
    json.dump(out, open(f"{odir}/summary-{int(time.time())}.json", "w"), indent=1)
    if commit is not None:
        commit()
    return out
