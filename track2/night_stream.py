"""Standalone night pipeline: the causal in-stream learner, run on stored embeddings (track2/night_core.py).

For window t (count n = t + 1) the learner sees the embeddings of windows 0..t only (buffer refreshed at the checkpoints of
night_core.CK with the alignment reference of that moment) and no labels.

  static     session-centred head of every encoder on the buffer, log-posteriors averaged over encoders;
  learner    one ridge read-out per classical view (track2/night_feats.py), fitted on the buffer's soft labels R, which
             start from the static posterior; every buffered window is scored by read-outs fitted without it (exact
             leave-one-out), the views' scores are added to the static log-posterior, classes are balanced over the
             buffer, R is updated, a few rounds per refit;
  answer     the newest window's row.

  .venv/bin/python -m track2.night_stream --tags a0 --seeds 0,1
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

PEOPLE = [f"P{i:02d}" for i in range(1, 11)]
CK_STREAM = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160]      # the buffer is re-embedded when it reaches these sizes
DATA = os.environ.get("NIGHT_DATA", "data/track2/official/proteus_windows_uv.npz")
CACHE = os.environ.get("NIGHT_CACHE", ".cache/track2/night")
RUNS = os.environ.get("NIGHT_RUNS", "/tmp/night/runs")
_D = None


def data():
    global _D
    if _D is None:
        d = np.load(DATA)
        subj = np.array([s.split("/")[-1] for s in d["subject"]])
        _D = dict(y=d["y"], subj=subj, sid=np.array([a + "|" + b for a, b in zip(subj, d["session"].astype(str))]),
                  ctx=np.where(np.char.endswith(d["task"], "BH"), "BH", "Graz"))
    return _D


def bacc(y, p):
    return 100 * np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


def score(pred_by_row):
    """pred_by_row: dict row -> predicted class (one pass over every stream). Returns cell mean, person mean, per person."""
    D = data()
    rows = np.array(sorted(pred_by_row))
    pred = np.array([pred_by_row[r] for r in rows])
    cells = {}
    for s in np.unique(D["sid"][rows]):
        for c in ("Graz", "BH"):
            m = (D["sid"][rows] == s) & (D["ctx"][rows] == c)
            cells[f"{s}|{c}"] = bacc(D["y"][rows][m], pred[m])
    per = {p: float(np.mean([v for k, v in cells.items() if k.startswith(p)])) for p in sorted({k[:3] for k in cells})}
    return float(np.mean(list(cells.values()))), float(np.mean(list(per.values()))), per


def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def sm(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def load_views(tags, seeds, person, cache={}):
    """List of (npz dict, head W, head b) for one held-out person."""
    out = []
    for tag in tags:
        for s in seeds:
            f = f"{RUNS}/{tag}/{person}_s{s}.npz"
            if not os.path.exists(f):
                continue
            if f not in cache:
                z = np.load(f)
                cache[f] = {k: z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k] for k in z.files}
            out.append(cache[f])
    return out


LAM = dict(bp=0.3, dc=0.3, slow=1.0, bpt=1.0, psd=1.0, ts=1.0, emb=0.3, pemb=0.3, hf=0.3)
_F = None
_S = None


def statics():
    global _S
    if _S is None:
        _S = dict(np.load(f"{CACHE}/static.npz"))
    return _S


def feats():
    global _F
    if _F is None:
        _F = dict(np.load(f"{CACHE}/views.npz"))
    return _F


def prior_map(St, pri, k, person, z):
    if pri and f"{k}/{person}/M" in St:
        return z @ St[f"{k}/{person}/M"]
    if pri and f"{k}/{person}/Mdiag" in St:
        return z * St[f"{k}/{person}/Mdiag"]
    return z


def refresh_due(n):
    """The read-outs are refitted at every window early on and at a thinning rate later (cost only)."""
    return n <= 32 or (n <= 64 and n % 2 == 0) or (n <= 128 and n % 4 == 0) or n % 8 == 0


def teacher(views, key, n, c, ke=0.0):
    """Static log-posterior of the first n windows of the stream: session-centred heads, averaged over encoders. With ke
    the centre of the first windows is shrunk towards the training people's mean embedding."""
    ls, embs = 0, []
    for v in views:
        B = v[key + "/e1"][:n].copy()
        if c:
            B[:c] = v[key + f"/ck{c}"]
        mu = B.mean(0)
        if ke and "emb_mean" in v:
            mu = (n * mu + ke * v["emb_mean"]) / (n + ke)
        ls = ls + lsm((B - mu) @ v["head_w"].T + v["head_b"])
        embs.append(B)
    return ls / len(views), embs


def stream(views, key, prm):
    """One stream. Returns rows, static probabilities (T, 3), learner probabilities (T, 3).

    Learner: one ridge read-out per view, fitted on the buffer's current soft labels R; every buffered window is scored by
    the read-outs fitted WITHOUT it (exact leave-one-out), the scores of the views are added to the static log-posterior,
    the classes are balanced over the buffer, and R is updated; a few rounds per refit. The newest window's row is the
    answer."""
    rows = views[0][key + "/rows"]
    T = len(rows)
    cks = sorted(int(k.split("/ck")[1]) for k in views[0] if k.startswith(key + "/ck") and k.split("/ck")[1].isdigit())
    a, b, n0, iters, rho = prm.get("a", 1.0), prm.get("b", 3.0), prm.get("n0", 20.0), prm.get("iters", 4), prm.get("rho", 1.0)
    sharp, nmin, vnames = prm.get("sharp", 2.0), prm.get("nmin", 6), prm.get("views", ["bp", "dc", "bpt"])
    lamf = dict(LAM, **prm.get("lam", {}))
    Fv = {k: feats()[k][rows] for k in vnames if k != "emb"}
    person = prm.get("_fold", key[:3])
    cnames, wc, wd, kv = prm.get("cviews", []), prm.get("wc", 1.0), prm.get("wd", 1.0), prm.get("kv", 4.0)
    Fc = {k: feats()[k[:-2] if k.endswith("_1") else k][rows] for k in cnames}
    St = statics()
    pri = prm.get("pri", 0)
    cross = prm.get("cross", 0)
    spec, kdiv = prm.get("spec", 0), prm.get("kdiv", 8)
    gmm, ag, gshr = prm.get("gmm", 0), prm.get("ag", 0.4), prm.get("gshr", 0.1)
    km, nu, lam_nu = prm.get("km", 0.0), prm.get("nu", 0.0), prm.get("lam_nu", 1.0)
    Fnu = feats()["hf"][rows] if nu else None
    R = np.zeros((T, 3))
    Pst, Pad = np.zeros((T, 3)), np.zeros((T, 3))
    fit = None
    for t in range(T):
        n = t + 1
        c = max([k for k in cks if k <= n], default=0)
        ls, embs = teacher(views, key, n, c, prm.get("ke", 0.0))
        ls = wd * ls
        lsv = {}
        for k in cnames:                                   # cross-person linear read-outs of the classical views
            Fk = Fc[k][:n]
            sd = (np.sqrt(St[f"{k}/{person}/var"]) if k.endswith("_1") else np.sqrt((n * Fk.var(0) + kv * St[f"{k}/{person}/var"]) / (n + kv))) + 1e-6
            mu = (n * Fk.mean(0) + km * St[f"{k}/{person}/mean"]) / (n + km)
            lsv[k] = wc * lsm(((Fk - mu) / sd) @ St[f"{k}/{person}/W"].T + St[f"{k}/{person}/b"])
            ls = ls + lsv[k]
        Pst[t] = sm(ls[t])
        R[t] = sm(sharp * ls[t])
        if n < nmin or not vnames:
            Pad[t] = Pst[t]
            continue
        w = b * n / (n + n0)
        if refresh_due(n) or fit is None or prm.get("always", 0):
            Hs, fit = [], dict(views=[], n=n)
            for k in vnames:
                Fk = np.concatenate(embs, 1) if k == "emb" else Fv[k][:n]
                mu, sd = Fk.mean(0), Fk.std(0) + 1e-6
                Z = (Fk - mu) / sd
                if pri and f"{k}/{person}/M" in St:            # population prior of the read-out weights (night_static)
                    Z = Z @ St[f"{k}/{person}/M"]
                elif pri and f"{k}/{person}/Mdiag" in St:
                    Z = Z * St[f"{k}/{person}/Mdiag"]
                K = Z @ Z.T
                lam = lamf[k] * np.trace(K) / n
                ev, U = np.linalg.eigh(K)
                ev = np.maximum(ev, 0)
                Hs.append((U * (ev / (ev + lam))) @ U.T + 1.0 / n)
                fit["views"].append((k, mu, sd, Z, (U / (ev + lam)) @ U.T))
            if spec:
                # consensus embedding of the session: leading eigenvectors of the summed smoothers of all views (the
                # directions in window space that every view can predict); the read-out lives in this small space
                M = sum(Hs) - len(Hs) / n
                evM, UM = np.linalg.eigh(M)
                kk = int(max(2, min(spec, n // kdiv)))
                E, evE = UM[:, ::-1][:, :kk], evM[::-1][:kk]
                fit["E"], fit["evE"] = E, evE
                Hs = [E @ E.T + 1.0 / n]
            hd = [np.diag(Hm)[:, None] for Hm in Hs]

            Hnu = None
            if nu:                                         # smoother in the recording-state view (class-agnostic)
                Zn = Fnu[:n] - Fnu[:n].mean(0)
                Zn = Zn / (Zn.std(0) + 1e-6)
                Kn = Zn @ Zn.T
                evn, Un = np.linalg.eigh(Kn)
                evn = np.maximum(evn, 0)
                Hnu = (Un * (evn / (evn + lam_nu * np.trace(Kn) / n))) @ Un.T

            def balance(L):
                """Class offsets: global balance over the buffer (3,), plus, with nu, a per-window term that removes what
                the recording-state view predicts about the labels (the cues are independent of the recording state)."""
                off = np.zeros(3)
                for _ in range(5 if rho else 0):
                    off = off + rho * n / (n + n0) * np.log(sm(L - off).mean(0) * 3 + 1e-9)
                fit["off"] = off
                if Hnu is None:
                    return off
                P = sm(L - off)
                dev = Hnu @ (P - P.mean(0))               # state-predictable deviation from the buffer's class shares
                return off + nu * n / (n + n0) * np.log(np.clip(1.0 / 3 + dev, 0.05, 0.9) * 3)
            if gmm:
                # Gaussian mixture in the consensus embedding: three class Gaussians with one shared covariance, EM from
                # the static posterior (which stays in as a prior with weight ag), classes balanced over the buffer.
                # Unlike the read-outs this uses the cluster shape of the session, not only the teacher's labels.
                Eg = fit["E"] * np.sqrt(n)
                kk = Eg.shape[1]
                Rn = sm(ls) if prm.get("gcold", 1) else R[:n].copy()
                for it in range(prm.get("giters", 30)):
                    Nk = Rn.sum(0) + 1e-6
                    mu_g = (Rn.T @ Eg) / Nk[:, None]
                    Sw = sum((Rn[:, c0, None] * (Eg - mu_g[c0])).T @ (Eg - mu_g[c0]) for c0 in range(3)) / n
                    Sw = (1 - gshr) * Sw + gshr * np.trace(Sw) / kk * np.eye(kk)
                    Si = np.linalg.inv(Sw)
                    dg = np.stack([np.einsum("nd,de,ne->n", Eg - mu_g[c0], Si, Eg - mu_g[c0]) for c0 in range(3)], 1)
                    L = ag * ls - 0.5 * dg
                    off = balance(L)
                    L = L - off
                    Rn = sm(L)
                R[:n] = Rn
                Pad[t] = Rn[t]
                fit.update(gm=(mu_g, Si, np.sqrt(n)), off=off if np.ndim(off) == 1 else fit["off"])
                continue
            if cross:
                # cross-view rounds: the read-out of view v is taught by everything EXCEPT view v (its own cross-person
                # read-out and its own in-session read-out), so an error cannot confirm itself inside one view
                Sv = [np.zeros((n, 3)) for _ in Hs]
                Tv = [None] * len(Hs)
                for it in range(iters):
                    tot = a * ls + w * sum(Sv)
                    for i, k in enumerate(vnames):
                        Lv = tot - w * Sv[i] - (a * lsv[k] if k in lsv else 0)
                        Tv[i] = sm(sharp * (Lv - balance(Lv)))
                    for i, Hm in enumerate(Hs):
                        Sv[i] = (Hm @ Tv[i] - hd[i] * Tv[i]) / (1 - hd[i])
                L = a * ls + w * sum(Sv)
                off = balance(L)
                L = L - off
                Rn = sm(sharp * L)
                fit["Tc"] = [T_ - T_.mean(0) for T_ in Tv]
                fit["Tm"] = [T_.mean(0) for T_ in Tv]
            else:
                Rn = sm(sharp * ls) if prm.get("cold", 0) else R[:n].copy()
                for it in range(iters):
                    S = 0
                    for Hm, h in zip(Hs, hd):
                        S = S + (Hm @ Rn - h * Rn) / (1 - h)
                    L = a * ls + w * S
                    off = balance(L)
                    L = L - off
                    Rn = sm(sharp * L)
                fit["Tc"] = [Rn - Rn.mean(0)] * len(Hs)
                fit["Tm"] = [Rn.mean(0)] * len(Hs)
            R[:n] = Rn
            Pad[t] = sm(L)[t]
            if "dbg" in prm:
                prm["dbg"].setdefault(key, {})[t] = (S[t] if not cross else sum(Sv)[t])
        else:                                              # between refits: the stored read-outs score the new window
            S = 0
            if gmm:
                mrow = 0
                for k, mu, sd, Z, G in fit["views"]:
                    mrow = mrow + (Z @ prior_map(St, pri, k, person, (Fv[k][t] - mu) / sd)) @ G
                mu_g, Si, sq = fit["gm"]
                e_new = (mrow @ fit["E"]) / fit["evE"] * sq
                dg = np.array([(e_new - mu_g[c0]) @ Si @ (e_new - mu_g[c0]) for c0 in range(3)])
                L = ag * ls[t] - 0.5 * dg - fit["off"]
                Pad[t] = sm(L)
                R[t] = Pad[t]
                continue
            if spec:
                mrow = 0
                for k, mu, sd, Z, G in fit["views"]:
                    fk = np.concatenate([e[t] for e in embs]) if k == "emb" else Fv[k][t]
                    mrow = mrow + (Z @ prior_map(St, pri, k, person, (fk - mu) / sd)) @ G
                e_new = (mrow @ fit["E"]) / fit["evE"]              # Nystrom extension of the embedding
                S = fit["Tm"][0] + e_new @ (fit["E"].T @ fit["Tc"][0])
            for (k, mu, sd, Z, G), Tc, Tm in zip(fit["views"] if not spec else [], fit["Tc"], fit["Tm"]):
                fk = np.concatenate([e[t] for e in embs]) if k == "emb" else Fv[k][t]
                kz = Z @ prior_map(St, pri, k, person, (fk - mu) / sd)
                S = S + Tm + kz @ G @ Tc
            L = a * ls[t] + w * S - fit["off"]
            Pad[t] = sm(L)
            if "dbg" in prm:
                prm["dbg"].setdefault(key, {})[t] = S
            R[t] = sm(sharp * L)
    return rows, Pst, Pad


def half_teacher(hviews, key, n, c, h):
    """Static log-posterior of the first n windows from the half-window encoders applied to half h ("a" or "b")."""
    ls = 0
    for v in hviews:
        B = v[key + "/e1" + h][:n].copy()
        if c:
            B[:c] = v[key + f"/ck{c}{h}"]
        ls = ls + lsm((B - B.mean(0)) @ v["head_w"].T + v["head_b"])
    return ls / len(hviews)


def stream_co(views, hviews, key, prm):
    """Cross-half learner. Every window is split into its first and last two seconds. The read-outs on the views of one
    half are taught ONLY by what the other half says (the half-window encoders on the other half, times the read-outs
    on the other half), so that an error caused by the noise of one half cannot be learned from the same samples.
    The answer multiplies the full-window static part with the read-outs of both halves."""
    rows = views[0][key + "/rows"]
    T = len(rows)
    cks = sorted(int(k.split("/ck")[1]) for k in views[0] if k.startswith(key + "/ck") and k.split("/ck")[1].isdigit())
    a, b, n0, iters, rho = prm.get("a", 1.0), prm.get("b", 3.0), prm.get("n0", 20.0), prm.get("iters", 4), prm.get("rho", 1.0)
    sharp, nmin, vn = prm.get("sharp", 2.0), prm.get("nmin", 6), prm.get("hv", ["bp", "bpt", "dc", "slow"])
    ah, af, tfull = prm.get("ah", 1.0), prm.get("af", 0.0), prm.get("tfull", 0.0)
    lamf = dict(LAM, **prm.get("lam", {}))
    person = prm.get("_fold", key[:3])
    cnames, wc, wd, kv, km = prm.get("cviews", []), prm.get("wc", 1.0), prm.get("wd", 1.0), prm.get("kv", 4.0), prm.get("km", 0.0)
    Fc = {k: feats()[k[:-2] if k.endswith("_1") else k][rows] for k in cnames}
    St = statics()
    Fv = {h: {k: feats()[f"{k}_{h}"][rows] for k in vn} for h in "ab"}
    Pst, Pad = np.zeros((T, 3)), np.zeros((T, 3))
    fit = None
    for t in range(T):
        n = t + 1
        c = max([k for k in cks if k <= n], default=0)
        ls, _ = teacher(views, key, n, c, prm.get("ke", 0.0))
        ls = wd * ls
        for k in cnames:
            Fk = Fc[k][:n]
            sd = (np.sqrt(St[f"{k}/{person}/var"]) if k.endswith("_1") else np.sqrt((n * Fk.var(0) + kv * St[f"{k}/{person}/var"]) / (n + kv))) + 1e-6
            mu = (n * Fk.mean(0) + km * St[f"{k}/{person}/mean"]) / (n + km)
            ls = ls + wc * lsm(((Fk - mu) / sd) @ St[f"{k}/{person}/W"].T + St[f"{k}/{person}/b"])
        lh = {h: half_teacher(hviews[h] if isinstance(hviews, dict) else hviews, key, n, c, h) for h in "ab"}
        Pst[t] = sm(ls[t])
        if n < nmin:
            Pad[t] = Pst[t]
            continue
        w = b * n / (n + n0)

        def balance(L):
            off = np.zeros(3)
            for _ in range(5 if rho else 0):
                off = off + rho * n / (n + n0) * np.log(sm(L - off).mean(0) * 3 + 1e-9)
            return off
        if refresh_due(n) or fit is None or prm.get("always", 0):
            fit = dict(v={}, Tc={}, Tm={})
            Hs = {}
            for h in "ab":
                Hs[h], fit["v"][h] = [], []
                for k in vn:
                    Fk = Fv[h][k][:n]
                    mu, sd = Fk.mean(0), Fk.std(0) + 1e-6
                    Z = (Fk - mu) / sd
                    K = Z @ Z.T
                    lam = prm.get("hlam", 1.0) * lamf[k] * np.trace(K) / n
                    ev, U = np.linalg.eigh(K)
                    ev = np.maximum(ev, 0)
                    Hs[h].append((U * (ev / (ev + lam))) @ U.T + 1.0 / n)
                    fit["v"][h].append((k, mu, sd, Z, (U / (ev + lam)) @ U.T))
            S = {"a": np.zeros((n, 3)), "b": np.zeros((n, 3))}
            Tg = {}
            for it in range(iters):
                for h, o in (("b", "a"), ("a", "b")):          # read-outs on half h, taught by half o
                    Lt = ah * lh[o] + prm.get("ws", 1.0) * w * S[o] + tfull * ls
                    Tg[h] = sm(sharp * (Lt - balance(Lt)))
                    S[h] = sum((Hm @ Tg[h] - np.diag(Hm)[:, None] * Tg[h]) / (1 - np.diag(Hm)[:, None]) for Hm in Hs[h])
            L = a * ls + af * (lh["a"] + lh["b"]) + w * (S["a"] + S["b"])
            off = balance(L)
            Pad[t] = sm(L - off)[t]
            fit["off"] = off
            for h in "ab":
                fit["Tc"][h], fit["Tm"][h] = Tg[h] - Tg[h].mean(0), Tg[h].mean(0)
        else:
            Sn = 0
            for h in "ab":
                for k, mu, sd, Z, G in fit["v"][h]:
                    kz = Z @ ((Fv[h][k][t] - mu) / sd)
                    Sn = Sn + fit["Tm"][h] + kz @ G @ fit["Tc"][h]
            L = a * ls[t] + af * (lh["a"][t] + lh["b"][t]) + w * Sn - fit["off"]
            Pad[t] = sm(L)
    return rows, Pst, Pad


def buffer_emb(vs, key, n, c):
    """Buffer embeddings (first n windows, refreshed at checkpoint c) of a list of encoders, concatenated."""
    out = []
    for v in vs:
        B = v[key + "/e1"][:n].copy()
        if c:
            B[:c] = v[key + f"/ck{c}"]
        out.append(B)
    return np.concatenate(out, 1)


def masked_teacher(views, key, n, c, j):
    """Static log-posterior of the first n windows from the encoders with second j of every window left out."""
    ls = 0
    for v in views:
        B = v[key + f"/e1m{j}"][:n].copy()
        if c:
            B[:c] = v[key + f"/ck{c}m{j}"]
        ls = ls + lsm((B - B.mean(0)) @ v["head_w"].T + v["head_b"])
    return ls / len(views)


def stream_k(views, mviews, key, prm):
    """Leave-one-second-out learner (cross-fitting in time). The window is cut into its four seconds. The read-outs on
    the views of second j are taught only by evidence that does not contain second j: the encoders applied to the
    window with second j replaced (trained that way, run `m1`), times the read-outs of the other three seconds.
    A read-out therefore never shares a sample with its teacher, while the teacher keeps three quarters of the window.
    The answer multiplies the full static part with the read-outs of all four seconds."""
    rows = views[0][key + "/rows"]
    T = len(rows)
    cks = sorted(int(k.split("/ck")[1]) for k in views[0] if k.startswith(key + "/ck") and "m" not in k.split("/ck")[1])
    a, b, n0, iters, rho = prm.get("a", 1.0), prm.get("b", 3.0), prm.get("n0", 20.0), prm.get("iters", 3), prm.get("rho", 1.0)
    sharp, nmin, vn = prm.get("sharp", 2.0), prm.get("nmin", 6), prm.get("kv_views", ["bp", "bpt", "dc", "slow"])
    ah, ws, tfull, hlam = prm.get("ah", 1.0), prm.get("ws", 1.0), prm.get("tfull", 0.0), prm.get("hlam", 1.0)
    fullv = prm.get("fullv", [])                      # optional whole-window views taught by the product of everything
    lamf = dict(LAM, **prm.get("lam", {}))
    person = prm.get("_fold", key[:3])
    cnames, wc, wd, kv, km = prm.get("cviews", []), prm.get("wc", 1.0), prm.get("wd", 1.0), prm.get("kv", 4.0), prm.get("km", 0.0)
    Fc = {k: feats()[k[:-2] if k.endswith("_1") else k][rows] for k in cnames}
    St = statics()
    Fv = {j: {k: feats()[f"{k}_s{j}"][rows] for k in vn} for j in range(4)}
    Ff = {k: feats()[k][rows] for k in fullv if k != "emb"}
    Pst, Pad = np.zeros((T, 3)), np.zeros((T, 3))
    fit = None
    for t in range(T):
        n = t + 1
        c = max([k for k in cks if k <= n], default=0)
        ls, embs = teacher(views, key, n, c, prm.get("ke", 0.0))
        ls = wd * ls
        for k in cnames:
            Fk = Fc[k][:n]
            sd = (np.sqrt(St[f"{k}/{person}/var"]) if k.endswith("_1") else np.sqrt((n * Fk.var(0) + kv * St[f"{k}/{person}/var"]) / (n + kv))) + 1e-6
            mu = (n * Fk.mean(0) + km * St[f"{k}/{person}/mean"]) / (n + km)
            ls = ls + wc * lsm(((Fk - mu) / sd) @ St[f"{k}/{person}/W"].T + St[f"{k}/{person}/b"])
        lm = [masked_teacher(mviews, key, n, c, j) for j in range(4)]
        Pst[t] = sm(ls[t])
        if n < nmin:
            Pad[t] = Pst[t]
            continue
        w = b * n / (n + n0)

        def balance(L):
            off = np.zeros(3)
            for _ in range(5 if rho else 0):
                off = off + rho * n / (n + n0) * np.log(sm(L - off).mean(0) * 3 + 1e-9)
            return off

        def hatfit(Fk, lam_k):
            mu, sd = Fk.mean(0), Fk.std(0) + 1e-6
            Z = (Fk - mu) / sd
            K = Z @ Z.T
            lam = lam_k * np.trace(K) / n
            ev, U = np.linalg.eigh(K)
            ev = np.maximum(ev, 0)
            return (U * (ev / (ev + lam))) @ U.T + 1.0 / n, (mu, sd, Z, (U / (ev + lam)) @ U.T)
        loo = lambda Hm, Tg: (Hm @ Tg - np.diag(Hm)[:, None] * Tg) / (1 - np.diag(Hm)[:, None])
        if refresh_due(n) or fit is None or prm.get("always", 0):
            fit = dict(v={}, f={}, Tc={}, Tm={})
            Hs, Hf = {}, {}
            for j in range(4):
                Hs[j], fit["v"][j] = [], []
                for k in vn:
                    Hm, pack = hatfit(Fv[j][k][:n], hlam * lamf[k])
                    Hs[j].append(Hm)
                    fit["v"][j].append((k,) + pack)
            for k in fullv:
                Hf[k], pack = hatfit(np.concatenate(embs, 1) if k == "emb" else Ff[k][:n], lamf[k])
                fit["f"][k] = pack
            S = [np.zeros((n, 3)) for _ in range(4)]
            Sf = np.zeros((n, 3))
            Tg = [None] * 4
            for it in range(iters):
                for j in range(4):                         # second j: teacher without second j, read-outs of the others
                    Lt = ah * lm[j] + ws * w * sum(S[i] for i in range(4) if i != j) / 3 * 4 + tfull * ls
                    Tg[j] = sm(sharp * (Lt - balance(Lt)))
                    S[j] = sum(loo(Hm, Tg[j]) for Hm in Hs[j])
                if fullv:
                    Lt = a * ls + w * (sum(S) + Sf)
                    Tf = sm(sharp * (Lt - balance(Lt)))
                    Sf = sum(loo(Hf[k], Tf) for k in fullv)
            L = a * ls + w * (sum(S) + Sf)
            off = balance(L)
            Pad[t] = sm(L - off)[t]
            fit["off"] = off
            for j in range(4):
                fit["Tc"][j], fit["Tm"][j] = Tg[j] - Tg[j].mean(0), Tg[j].mean(0)
            if fullv:
                fit["Tfc"], fit["Tfm"] = Tf - Tf.mean(0), Tf.mean(0)
        else:
            Sn = 0
            for j in range(4):
                for k, mu, sd, Z, G in fit["v"][j]:
                    Sn = Sn + fit["Tm"][j] + (Z @ ((Fv[j][k][t] - mu) / sd)) @ G @ fit["Tc"][j]
            for k in fullv:
                mu, sd, Z, G = fit["f"][k]
                fk = np.concatenate([e[t] for e in embs]) if k == "emb" else Ff[k][t]
                Sn = Sn + fit["Tfm"] + (Z @ ((fk - mu) / sd)) @ G @ fit["Tfc"]
            Pad[t] = sm(a * ls[t] + w * Sn - fit["off"])
    return rows, Pst, Pad


def _h_gen(views, key, prm, eviews=None, live=None):
    """Generator form (one step per delivered window; yields after every answer). Hybrid learner: (1) the leave-one-out read-out rounds of stream() on the views prm["views"]; (2) a Gaussian
    mixture (three classes, shared covariance) in the consensus embedding of the views prm["gviews"], started from and
    tied to the result of (1). Step (2) uses the shape of the session's cloud, which the read-outs do not."""
    # live: None for stored streams; for the streaming reference (track2/night_ref.py) a dict of pre-allocated arrays
    # that the caller fills window by window before every step: T, F (view name -> array), statics, out (Pst, Pad)
    rows = views[0][key + "/rows"] if live is None else np.arange(live["T"])
    T = len(rows)
    cks = list(CK_STREAM)
    feat = (lambda k: feats()[k][rows]) if live is None else (lambda k: live["F"][k])
    a, b, n0, iters, rho = prm.get("a", 1.0), prm.get("b", 3.0), prm.get("n0", 20.0), prm.get("iters", 4), prm.get("rho", 1.0)
    sharp, nmin = prm.get("sharp", 2.0), prm.get("nmin", 6)
    rv, gv = prm.get("views", ["bp", "dc", "bpt", "slow", "emb"]), prm.get("gviews", ["bp", "dc", "bpt", "psd", "slow", "ts"])
    spec, kdiv, gw, ng, hw, gshr, giters, fb = (prm.get("spec", 14), prm.get("kdiv", 8), prm.get("gw", 1.0), prm.get("ng", 60.0),
                                                prm.get("hw", 0.4), prm.get("gshr", 0.1), prm.get("giters", 20), prm.get("fb", 0))
    lamf = dict(LAM, **prm.get("lam", {}))
    allv = list(dict.fromkeys(rv + gv))
    Fv = {k: feat(k) for k in allv if k not in ("emb", "pemb")}
    person = prm.get("_fold", key[:3])
    cnames, wc, wd, kv, km = prm.get("cviews", []), prm.get("wc", 1.0), prm.get("wd", 1.0), prm.get("kv", 4.0), prm.get("km", 0.0)
    Fc = {k: feat(k[:-2] if k.endswith("_1") else k) for k in cnames}
    gb, gb_div, gb_n0, biters = prm.get("gb", 0), prm.get("gb_div", 20), prm.get("gb_n0", 10.0), prm.get("biters", 5)
    gc, gc_n0 = prm.get("gc", 0), prm.get("gc_n0", 5.0)
    Fstate = (feat("state") if live is not None else feat("state").astype(np.float64)) if gb else None
    run_true = np.load(DATA)["run"].astype(int)[rows] if prm.get("gb_oracle", 0) else None
    grp = None
    fnames, wf = prm.get("fviews", []), prm.get("wf", 1.0)
    Ff = {k: feat(k[:-2] if k.endswith("_1") else k) for k in fnames}
    St = statics() if live is None else live["statics"]
    R = np.zeros((T, 3))
    Pst, Pad = (np.zeros((T, 3)), np.zeros((T, 3))) if live is None else (live["Pst"], live["Pad"])
    fit = None
    comp = prm["comp_out"].setdefault(f'{prm.get("_fold", key[:3])}:{key}', []) if "comp_out" in prm else None
    for t in range(T):
        if t:
            yield t - 1                                    # step t - 1 is answered; the caller now supplies window t
        n = t + 1
        c = max([k for k in cks if k <= n], default=0)
        ls, embs = teacher(views, key, n, c, prm.get("ke", 0.0))
        cmp = {"deep": ls[t].copy()}                       # components of this window's answer (for the stacker)
        ls = wd * ls
        for k in cnames:
            Fk = Fc[k][:n]
            sd = (np.sqrt(St[f"{k}/{person}/var"]) if k.endswith("_1") else np.sqrt((n * Fk.var(0) + kv * St[f"{k}/{person}/var"]) / (n + kv))) + 1e-6
            mu = (n * Fk.mean(0) + km * St[f"{k}/{person}/mean"]) / (n + km)
            lk = lsm(((Fk - mu) / sd) @ St[f"{k}/{person}/W"].T + St[f"{k}/{person}/b"])
            cmp["lr_" + k] = lk[t]
            ls = ls + wc * lk
        lf = 0                                             # read-outs that enter the ANSWER only, never the targets
        for k in fnames:
            Fk = Ff[k][:n]
            sd = (np.sqrt(St[f"{k}/{person}/var"]) if k.endswith("_1") else np.sqrt((n * Fk.var(0) + kv * St[f"{k}/{person}/var"]) / (n + kv))) + 1e-6
            mu = (n * Fk[:n].mean(0) + km * St[f"{k}/{person}/mean"]) / (n + km)
            cmp["lr_" + k] = lsm(((Fk[t] - mu) / sd) @ St[f"{k}/{person}/W"].T + St[f"{k}/{person}/b"])
            lf = lf + wf * cmp["lr_" + k]
        if comp is not None:
            comp.append((n, cmp))
        Pst[t] = sm(ls[t] + lf)
        R[t] = sm(sharp * ls[t])
        if n < nmin:
            Pad[t] = Pst[t]
            continue
        w = b * n / (n + n0)
        gwn = gw * min(1.0, n / ng)
        lfa = a * lf
        dyn = {"emb": np.concatenate(embs, 1)}
        if eviews:
            dyn["pemb"] = buffer_emb(eviews, key, n, c)

        def balance(L):
            """Class offsets. Without groups: one offset per class over the buffer. With groups (gb): every group of
            windows that the recording-state view puts together (a stand-in for the run, in which the cues are balanced
            by design) is balanced on its own, shrunk by its size."""
            if L.ndim == 1 or grp is None:
                off = np.zeros(3)
                for _ in range(biters if rho else 0):
                    off = off + rho * n / (n + n0) * np.log(sm(L - off).mean(0) * 3 + 1e-9)
                return off
            off = np.zeros_like(L)
            for _ in range(biters):
                P = sm(L - off)
                for g0 in range(grp["K"]):
                    m0 = grp["lab"] == g0
                    off[m0] += rho * m0.sum() / (m0.sum() + gb_n0) * np.log(P[m0].mean(0) * 3 + 1e-9)
            return off
        if refresh_due(n) or fit is None or prm.get("always", 0):
            fit = dict(v={})
            Hs = {}
            grp = None
            if prm.get("gb_oracle", 0):                    # DIAGNOSTIC ONLY: the true run of every window as the grouping
                ur, lab = np.unique(run_true[:n], return_inverse=True)
                grp = dict(K=len(ur), lab=lab, oracle=ur)
            elif gb and n >= 2 * gb_div:                   # group the buffer by recording state (Ward on 20 components)
                Zs = Fstate[:n] - Fstate[:n].mean(0)
                Us, Ss, Vts = np.linalg.svd(Zs, full_matrices=False)
                Zp = Us[:, :20] * Ss[:20]
                Kg = int(min(gb, n // gb_div))
                if prm.get("gb_spec", 0):                  # spectral clustering of the mutual nearest-neighbour graph
                    from sklearn.cluster import KMeans
                    Gs = Zs @ Zs.T
                    dgs = np.diag(Gs)
                    Dm = dgs[:, None] + dgs[None] - 2 * Gs
                    np.fill_diagonal(Dm, np.inf)
                    idx = np.argsort(Dm, 1)[:, :int(prm["gb_spec"])]
                    A = np.zeros((n, n))
                    A[np.arange(n)[:, None], idx] = 1
                    A = np.maximum(A, A.T)
                    dA = A.sum(1)
                    evs, Usp = np.linalg.eigh(A / np.sqrt(dA[:, None] * dA[None]))
                    Emb = Usp[:, -Kg:]
                    Emb = Emb / (np.linalg.norm(Emb, axis=1, keepdims=True) + 1e-9)
                    lab = KMeans(Kg, n_init=3, random_state=0).fit_predict(Emb)
                else:
                    from scipy.cluster.hierarchy import fcluster, linkage
                    lab = fcluster(linkage(Zp, "ward"), Kg, "maxclust") - 1
                grp = dict(K=Kg, lab=lab, mu=Fstate[:n].mean(0), V=Vts[:20], cen=np.stack([Zp[lab == g0].mean(0) for g0 in range(Kg)]))
            for k in allv:
                Fk = dyn[k] if k in dyn else Fv[k][:n]
                mu = Fk.mean(0)
                if gc and grp is not None and "oracle" not in grp:
                    # centre every run group on its own mean (shrunk towards the buffer mean by its size): the offset a
                    # run adds to the features is not class information and otherwise fills the read-outs' capacity
                    cnt = np.bincount(grp["lab"], minlength=grp["K"])[:, None]
                    Mg = np.stack([Fk[grp["lab"] == g0].sum(0) for g0 in range(grp["K"])])
                    mu = (Mg + gc_n0 * mu[None]) / (cnt + gc_n0)
                    Zc = Fk - mu[grp["lab"]]
                else:
                    Zc = Fk - mu
                sd = Zc.std(0) + 1e-6
                Z = Zc / sd
                K = Z @ Z.T
                ev, U = np.linalg.eigh(K)
                ev = np.maximum(ev, 0)
                lam = lamf[k] * np.trace(K) / n
                Hs[k] = (U * (ev / (ev + lam))) @ U.T
                fit["v"][k] = (mu, sd, Z, (U / (ev + lam)) @ U.T)
            Rn = R[:n].copy()
            hd = {k: np.diag(Hs[k])[:, None] + 1.0 / n for k in rv}
            vw = prm.get("vw", {})
            for it in range(iters):
                Sk = {k: (Hs[k] @ Rn + Rn.mean(0) - hd[k] * Rn) / (1 - hd[k]) for k in rv}
                S = sum(vw.get(k, 1.0) * Sk[k] for k in rv)
                L = a * ls + w * S
                off = balance(L)
                L = L - off
                Rn = sm(sharp * L)
            for k in rv:
                cmp["S_" + k] = Sk[k][t]
            cmp["off"] = -(off if off.ndim == 1 else off[t])
            if grp is not None:                            # per-group offsets for the windows that arrive before the next refit
                grp["off"] = np.stack([off[grp["lab"] == g0].mean(0) for g0 in range(grp["K"])])
            fit.update(off=off, Tc=Rn - Rn.mean(0), Tm=Rn.mean(0), grp=grp)
            R[:n] = Rn
            kk = int(min(spec, n // kdiv))
            if kk >= 3 and gwn > 0:
                gvw = prm.get("gvw", {})
                evM, UM = np.linalg.eigh(sum(gvw.get(k, 1.0) * Hs[k] for k in gv))
                E, evE = UM[:, ::-1][:, :kk], evM[::-1][:kk]
                Eg = E * np.sqrt(n)
                gind, ag = prm.get("gind", 0), prm.get("ag", 0.4)
                Rg = sm(ls) if gind else sm(L)
                for it in range(giters):
                    Nk = Rg.sum(0) + 1e-6
                    mu_g = (Rg.T @ Eg) / Nk[:, None]
                    Sw = sum((Rg[:, c0, None] * (Eg - mu_g[c0])).T @ (Eg - mu_g[c0]) for c0 in range(3)) / n
                    Sw = (1 - gshr) * Sw + gshr * np.trace(Sw) / kk * np.eye(kk)
                    Si = np.linalg.inv(Sw)
                    dg = np.stack([np.einsum("nd,de,ne->n", Eg - mu_g[c0], Si, Eg - mu_g[c0]) for c0 in range(3)], 1)
                    # gind: the mixture is fitted on its own (static prior only) and multiplied with the read-outs at the
                    # end, so that it counts where the session has clear clusters and stays quiet where it has none
                    Lg = (ag * ls - 0.5 * dg) if gind else (hw * L - 0.5 * gwn * dg)
                    offg = balance(Lg)
                    Rg = sm(Lg - offg)
                if gind:
                    # gate: the mixture is believed only where its labelling of the buffer largely agrees with the
                    # read-outs' (where the two disagree widely the mixture has found some other structure)
                    agree = float(np.mean(Rg.argmax(1) == L.argmax(1)))
                    gwn = gwn * float(np.clip((agree - prm.get("glo", 0.7)) / prm.get("gwd", 0.15), 0, 1)) if prm.get("gate", 0) else gwn
                    Lg = hw * L - 0.5 * gwn * dg
                    offg = balance(Lg)
                    Rg = sm(Lg - offg)
                Pad[t] = sm(np.log(Rg[t] + 1e-12) + hw * lfa)
                cmp["g"], cmp["offg"] = -0.5 * dg[t], -(offg if offg.ndim == 1 else offg[t])
                if grp is not None:
                    grp["offg"] = np.stack([offg[grp["lab"] == g0].mean(0) for g0 in range(grp["K"])])
                fit.update(gm=(mu_g, Si, np.sqrt(n), E, evE, offg), gwn=gwn)
                if fb:                                     # the mixture's labels teach the read-outs at the next refit
                    R[:n] = sm(sharp * np.log(Rg + 1e-9)) if fb > 1 else Rg
            else:
                Pad[t] = sm(L[t] + lfa)
        else:
            grp = fit.get("grp")
            if grp is not None and "oracle" in grp:
                hit = np.flatnonzero(grp["oracle"] == run_true[t])
                off_t = grp["off"][hit[0]] if len(hit) else fit["off"].mean(0)
                g_new = int(hit[0]) if len(hit) else 0
            elif grp is not None:                          # nearest group of the new window in the state view
                g_new = int(np.argmin((((Fstate[t] - grp["mu"]) @ grp["V"].T)[None] - grp["cen"]) ** 2 @ np.ones(grp["cen"].shape[1])))
                off_t = grp["off"][g_new]
            else:
                off_t = fit["off"]
            cen_of = lambda mu: mu[g_new] if mu.ndim == 2 else mu
            S = 0
            vw = prm.get("vw", {})
            for k in rv:
                mu, sd, Z, G = fit["v"][k]
                fk = dyn[k][t] if k in dyn else Fv[k][t]
                cmp["S_" + k] = fit["Tm"] + (Z @ ((fk - cen_of(mu)) / sd)) @ G @ fit["Tc"]
                S = S + vw.get(k, 1.0) * cmp["S_" + k]
            cmp["off"] = -off_t
            L = a * ls[t] + w * S - off_t
            R[t] = sm(sharp * L)
            if "gm" in fit:
                mu_g, Si, sq, E, evE, offg = fit["gm"]
                mrow = 0
                for k in gv:
                    mu, sd, Z, G = fit["v"][k]
                    fk = dyn[k][t] if k in dyn else Fv[k][t]
                    mrow = mrow + prm.get("gvw", {}).get(k, 1.0) * (Z @ ((fk - cen_of(mu)) / sd)) @ G
                e_new = (mrow @ E) / evE * sq
                dg = np.array([(e_new - mu_g[c0]) @ Si @ (e_new - mu_g[c0]) for c0 in range(3)])
                offg_t = grp["offg"][g_new] if grp is not None and "offg" in grp else offg
                Pad[t] = sm(hw * (L + lfa) - 0.5 * fit["gwn"] * dg - offg_t)
                cmp["g"], cmp["offg"] = -0.5 * dg, -offg_t
            else:
                Pad[t] = sm(L + lfa)
    yield T - 1
    return rows, Pst, Pad


def stream_h(views, key, prm, eviews=None):
    """Stored-stream form of the hybrid learner (see _h_gen): returns rows, static probabilities, learner probabilities."""
    g = _h_gen(views, key, prm, eviews)
    while True:
        try:
            next(g)
        except StopIteration as e:
            return e.value


def run(tags, seeds, prm, orders, people=PEOPLE, keep=None):
    """Every stream of every held-out person under the given orders. Returns {order: (static score, learner score)}."""
    D = data()
    res = {}
    for o in orders:
        ps, pa = {}, {}
        for p in people:
            prm = dict(prm, _fold=p)
            views = load_views(tags, seeds, p)
            hviews = load_views(prm["htags"], prm.get("hseeds", seeds), p) if prm.get("htags") else None
            if prm.get("htags_a"):
                hviews = {h: load_views(prm["htags_" + h], prm.get("hseeds", seeds), p) for h in "ab"}
            for sid in sorted({k.split("/")[0] for k in views[0] if k.endswith("/rows")}):
                if prm.get("mtags"):
                    rows, Pst, Pad = stream_k(views, load_views(prm["mtags"], prm.get("mseeds", seeds), p), f"{sid}/{o}", prm)
                elif prm.get("hyb"):
                    eviews = load_views(prm["etags"], prm.get("eseeds", seeds), p) if prm.get("etags") else None
                    rows, Pst, Pad = stream_h(views, f"{sid}/{o}", prm, eviews)
                else:
                    rows, Pst, Pad = stream_co(views, hviews, f"{sid}/{o}", prm) if hviews else stream(views, f"{sid}/{o}", prm)
                ps.update(zip(rows.tolist(), Pst.argmax(1).tolist()))
                pa.update(zip(rows.tolist(), Pad.argmax(1).tolist()))
                if keep is not None:
                    keep[(sid, o)] = (rows, Pst, Pad)
        res[o] = (score(ps), score(pa))
    return res


def dump(tags, seeds, prm, order, people=PEOPLE):
    """Per-window probabilities of one order (plain types): {"rows": [...], "static": [[..3]], "learner": [[..3]]}; with
    prm["comp"] also the components of every answer (hybrid learner): {"n": [...], "comp": {name: [[..3]]}}."""
    keep = {}
    prm = dict(prm)
    if prm.pop("comp", 0):
        prm["comp_out"] = {}
    for p in people:                                   # one fold at a time: a session can be in several recognised folds
        kp = {}
        run(tags, seeds, prm, [order], people=[p], keep=kp)
        keep.update({(p, k): v for k, v in kp.items()})
    rows = np.concatenate([v[0] for v in keep.values()])
    out = dict(order=order, rows=rows.tolist(), static=np.round(np.concatenate([v[1] for v in keep.values()]), 5).tolist(),
               learner=np.round(np.concatenate([v[2] for v in keep.values()]), 5).tolist())
    out["fold"] = [k[0] for k, v in keep.items() for _ in range(len(v[0]))]
    if "comp_out" in prm:
        recs = [r for (f0, (sid, o)) in keep for r in prm["comp_out"][f"{f0}:{sid}/{o}"]]
        names = sorted({k for _, c in recs for k in c})
        out["n"] = [int(n) for n, _ in recs]
        out["comp"] = {k: np.round(np.array([c.get(k, np.zeros(3)) for _, c in recs]), 4).tolist() for k in names}
    return out


def show(name, res):
    for o, (s, a) in res.items():
        print(f"{name:28s} {o:9s} static cell {s[0]:5.1f} person {s[1]:5.1f} | learner cell {a[0]:5.1f} person {a[1]:5.1f} | "
              + " ".join(f"{a[2][p]:.0f}" for p in sorted(a[2])), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="a0")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--orders", default="chrono0,shuffle0,shuffle1")
    ap.add_argument("--prm", default="{}")
    ap.add_argument("--grid", default="")
    a = ap.parse_args()
    tags, seeds, orders = a.tags.split(","), [int(s) for s in a.seeds.split(",")], a.orders.split(",")
    base = json.loads(a.prm)
    if a.grid:
        g = json.loads(a.grid)
        for combo in itertools.product(*g.values()):
            prm = dict(base, **dict(zip(g, combo)))
            show(json.dumps(dict(zip(g, combo))), run(tags, seeds, prm, orders))
    else:
        show(json.dumps(base), run(tags, seeds, base, orders))
