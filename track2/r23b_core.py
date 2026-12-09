"""Round 23, steps B and C: the bound for the PERSONAL read-outs of the person-conditioned networks (GPU side; launcher track2/r23b_modal.py).

For a recognised split (S1k2, S1k3, K3-s2, K3-s3, K3-s13; volume pnpl-track2-known) and one of its returning test sessions of P04 / P10:

fit_pool     keeps the split's trained networks frozen (the trunks, the shared read-out and every other person's parameters, exactly as they
             are inside the split's real package /<split>/pkg/o-v29k.zip : pcond.pt) and refits only the test person's own parameters of
             ShallowNet, FBCNet, InceptionMI and REVE-LoRA (per seed: FiLM scale gamma and shift beta, read-out delta dW, db), from zero, with
             the shipped recipe of track2/pcond_core.py / v15_core.py as far as it concerns one person:
               the same optimiser (AdamW, the branch's learning rate and weight decay), the same one-cycle schedule over the same number of
               steps as the split's joint training (epochs x ceil(N / batch), N the split's training rows, doubled for the permuted-alignment
               networks), every window of the person once per epoch at a random step (so a step sees the two or three windows of the person a
               joint batch holds), the loss of the joint training restricted to the person: (0.5 / batch) x class-weighted, label-smoothed
               cross-entropy of the personal read-out + lam x ||(gamma, beta, dW, db)||^2 (lam 1e-3), per-epoch session augmentation, random
               crops, amplitude x U(0.8, 1.2), 10 % channel drop, mixup with probability 0.5 per step (partner: the person's other session
               stream), dropout in front of the read-out where the network has it (ShallowNet 0.5, REVE 0.3).
             Differences from the joint training, all forced by the frozen trunk: BatchNorm uses its running statistics (as at inference),
             the shared parts do not move, REVE's gradient clipping (joint over LoRA and head) is not applied.  The person classifier's row
             is NOT refitted (it needs every other person's windows in each step); the streams bound its effect instead (variant B3o).
             Variants, all trained together on shared forward passes (independent parameters, one optimiser, element-wise Adam):
               B1    released session(s), shipped recipe (control)          B1h / B1d / B1q / B1w  the same with lam x 0.5 / x 2 / x 0.1 / x 10
               C13 / C23   a random third / two thirds of the windows of each released session (nested)
               B2_r  the test session without run r (five runs)             B3_r  released session(s) + the test session without run r
             The test session's windows are aligned as training windows are (causal EA in recording order, and for the permuted-alignment
             networks a second time under a random permutation).
stream_session  streams the real package o-v29k on the test session, one window at a time, in the delivery orders of the recorded passes,
             once per variant in lock-step: 'pkg' (the package as it is; must equal the recorded stream), B1, B1x (B1 of the person's other
             test session's fit = an independent refit), B1h, B1d, C13, C23 and the cross-fitted B2, B3: six copies of the person-conditioned
             branch, one per held-out run, all advanced with every window; a window's deep terms, gate and person evidence are taken from
             the copy that never saw the labels of the window's run.  B3o = B3 with certain deep recognition (bound of the classifier row).
             Everything else is the package's own code and state; variant-independent pure functions (classical views, trunk features,
             teacher network, covariances) are computed once per window and shared between the variants (memo keyed by their inputs).
"""
import copy
import glob
import importlib.util
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA = "/data/proteus_windows_uv.npz"
KNOWN, OUT = "/known", "/r23b"
HELD = {"S1k2": ("2", "3"), "S1k3": ("3",), "K3-s2": ("1", "3"), "K3-s3": ("1", "2"), "K3-s13": ("2",)}
PEOPLE2 = ("P04", "P10")
PKG = "o-v29k"
PC = dict(lam=1e-3, w_shared=0.5, aug_gain=0.15, aug_mix=0.1)
NET = {"S": dict(lr=6e-4, wd=1e-2, batch=64, epochs=120, drop=0.5), "F": dict(lr=1e-3, wd=1e-2, batch=64, epochs=120, drop=0.),
       "I": dict(lr=1e-3, wd=1e-2, batch=64, epochs=120, drop=0.), "R": dict(lr=1e-3, wd=0.05, batch=32, epochs=30, drop=0.3)}
COMMON = dict(mixup=0.5, mix_alpha=0.4, ch_drop=0.1, amp=(0.8, 1.2), smooth=0.1)
PNAMES = ("gamma", "beta", "dW", "db")
say = lambda *a: print("[r23b]", *a, flush=True)


# ------------------------------------------------------------------ package and data
def load_package(split, variant=PKG):
    os.environ["PNPL_BUDGET_OFF"] = "1"
    if "/harness" not in sys.path:
        sys.path.insert(0, "/harness")
    tmp = Path(tempfile.mkdtemp())
    zipfile.ZipFile(f"{KNOWN}/{split}/pkg/{variant}.zip").extractall(tmp)
    spec = importlib.util.spec_from_file_location("pkg_r23b", tmp / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = np.load(DATA)
    meta = dict(sfreq=120., n_classes=3, device="cuda", ch_names=[str(c) for c in d["ch_names"]], n_chans=41, n_times=480, submission_dir=tmp)
    model = mod.Solver.__new__(mod.Solver).load_model(meta)
    return mod, model


def load_meta():
    d = np.load(DATA)
    m = dict(subject=np.array([s.split("/")[-1] for s in d["subject"]]), session=d["session"].astype(str), task=d["task"].astype(str),
             run=d["run"].astype(int), start=d["start"].astype(float), y=d["y"].astype(int))
    m["bh"] = np.array([t.endswith("BH") for t in m["task"]])
    return d, m


def source(split, Q):
    """which training of the split's person-conditioned networks the package holds (v15pe = both alignments, or v15)."""
    g = Q.w.obj["I"]["heads"]["gamma"].float().cpu()
    res = {}
    for sub in ("v15pe", "v15"):
        fs = sorted(glob.glob(f"{KNOWN}/{split}/{sub}/inceptionmi-s*.pt"))
        if not fs:
            continue
        b = torch.load(fs[0], map_location="cpu", weights_only=False)
        g0 = b["states"][0]["final_layer.gamma"].float()
        res[sub] = dict(diff=float((g - g0[None]).abs().amax(dim=(1, 2)).min()), n_train=int(b["n_train"]), perm_ea=bool(b.get("perm_ea")),
                        pc={k: float(v) for k, v in b["pc"].items()}, lr=float(b["cfg"]["lr"]), wd=float(b["cfg"]["wd"]), batch=int(b["cfg"]["batch"]),
                        epochs=int(b["cfg"]["epochs"]))
    match = [s for s, r in res.items() if r["diff"] < 1e-6]
    assert len(match) == 1, res
    r = dict(res[match[0]], folder=match[0])
    assert abs(r["pc"]["lam"] - PC["lam"]) < 1e-12 and r["lr"] == NET["I"]["lr"] and r["epochs"] == NET["I"]["epochs"] and r["batch"] == NET["I"]["batch"], r
    return r


def _doubled_meta(meta, seed=12345):
    """track2/pop_known_permea.doubled for the bookkeeping only: every row twice, the second time in a pseudo-session '<session>p' with
    random onsets (so the causal EA runs through it in a random order)."""
    rng = np.random.default_rng(seed)
    n = len(meta["y"])
    m2 = {}
    for k, v in meta.items():
        v = np.asarray(v)
        if k == "session":
            m2[k] = np.concatenate([v.astype("U8"), np.char.add(v.astype("U8"), "p")])
        elif k == "start":
            m2[k] = np.concatenate([v, rng.random(len(v))])
        elif k == "run":
            m2[k] = np.concatenate([v, np.zeros_like(v)])
        else:
            m2[k] = np.concatenate([v, v])
    return m2, np.concatenate([np.arange(n), np.arange(n)])


def build_pool(split, person, session, Q, src, seed):
    from track2.deep_common import causal_ea, covs
    d, M = load_meta()
    X = d["X"]
    held = np.isin(M["subject"], PEOPLE2) & np.isin(M["session"], HELD[split])
    tr = np.flatnonzero(~held)
    assert len(tr) == src["n_train"], (len(tr), src["n_train"])
    te = np.flatnonzero((M["subject"] == person) & (M["session"] == session))
    assert held[te].all() and len(te) > 100
    prior, k0 = np.asarray(Q.prior, np.float64), float(Q.k0)
    Xtr = np.asarray(X[tr], np.float64)
    Xtr = Xtr - Xtr.mean(-1, keepdims=True)
    prior_err = float(np.abs(covs(Xtr).mean(0) - prior).max() / np.abs(prior).max())
    del Xtr
    assert prior_err < 1e-5, prior_err
    keys = ("subject", "session", "run", "start", "y")
    parts = []
    for rows, sd, is_test in ((tr, 12345, False), (te, 777 + seed, True)):
        m = {k: M[k][rows] for k in keys}
        if src["perm_ea"]:
            m, back = _doubled_meta(m, sd)
        else:
            m, back = dict(m, session=m["session"].astype("U8")), np.arange(len(rows))
        sel = np.flatnonzero(m["subject"] == person)
        g = rows[back[sel]]
        parts.append(dict(meta={k: m[k][sel] for k in keys}, wid=g, run=M["run"][g], sess=M["session"][g], is_test=np.full(len(sel), is_test), bh=M["bh"][g]))
    meta = {k: np.concatenate([p["meta"][k] for p in parts]) for k in keys}
    wid, run, sess, is_test, bh = (np.concatenate([p[k] for p in parts]) for k in ("wid", "run", "sess", "is_test", "bh"))
    Xp = np.asarray(X[wid], np.float64)
    Xp = Xp - Xp.mean(-1, keepdims=True)
    A = causal_ea(Xp, covs(Xp), meta, np.arange(len(wid)), prior, k0=k0)
    stream = np.unique(meta["session"], return_inverse=True)[1]
    rng = np.random.default_rng(1000 + seed)
    level = np.full(len(wid), 2)
    for s in np.unique(sess[~is_test]):
        w = np.unique(wid[(sess == s) & ~is_test])
        w = rng.permutation(w)
        n3 = int(round(len(w) / 3))
        level[np.isin(wid, w[:n3])] = 0
        level[np.isin(wid, w[n3:2 * n3])] = 1
    level[is_test] = 2
    ytr = M["y"][tr]
    cw = len(ytr) / (3 * np.bincount(ytr, minlength=3))
    plain = meta["session"] == sess            # the recording-order alignment (not a pseudo-session)
    return dict(A=A.astype(np.float32), y=meta["y"], stream=stream, is_test=is_test, run=run, wid=wid, level=level, bh=bh, plain=plain, sess=sess,
                start=M["start"][wid], cw=cw, prior_err=prior_err, n_train=len(tr), released=sorted(set(sess[~is_test].tolist())))


def feature_fns(mod, Q):
    w = Q.w.obj

    def fS(x):
        return mod.shallow_features_bn(w["S"]["q"], x, None)

    def fF(x):
        T = x.shape[-1]
        if T not in w["F"]["spectra"]:
            w["F"]["spectra"][T] = [torch.fft.rfft(h, n=T + h.shape[-1] - 1) for h in w["F"]["q"]["fir"]]
        return mod.fbcnet_features_bn(w["F"]["q"], x, w["F"]["spectra"][T], None)[..., None]

    def fI(x):
        return mod.inception_features_fused(w["I"]["q"], x, None)[..., None]

    def fR(x):
        r, L = w["R"]["reve"], w["R"]["L"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = mod.reve_pcond_features(L, mod.reve_features_multi(r.base, x, r.pos, L, r.scale))
        return f.float()[..., None]

    return {"S": fS, "F": fF, "I": fI, "R": fR}


def chunked(fn, x, n=24):
    return torch.cat([fn(x[s:s + n]) for s in range(0, len(x), n)]) if len(x) > n else fn(x)


def pers_logits(f, W, b, g, bt, dW, db):
    """f (n, S, C, R); g, bt (V, S, C); dW (V, S, 3, C, R); db (V, S, 3) -> personal read-out logits (n, V, S, 3) (PCondHead._pers)."""
    fp = f[:, None] * (1 + g)[None, ..., None] + bt[None, ..., None]
    return torch.einsum("nvscr,vskcr->nvsk", fp, W[None] + dW) + b[None, None] + db[None]


# ------------------------------------------------------------------ refit of one network's personal parameters
def train_net(k, feat, heads, pool, variants, member, cands, steps_per, seed, scale, mod):
    cfg = NET[k]
    dev = heads["W"].device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    W, b = heads["W"].float(), heads["b"].float()
    S, _, C, R = W.shape
    V = len(variants)
    P = {n: torch.zeros(sh, device=dev, requires_grad=True) for n, sh in (("gamma", (V, S, C)), ("beta", (V, S, C)), ("dW", (V, S, 3, C, R)), ("db", (V, S, 3)))}
    opt = torch.optim.AdamW(list(P.values()), lr=cfg["lr"], weight_decay=cfg["wd"])
    E = max(1, int(round(cfg["epochs"] * scale)))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=E * steps_per, pct_start=0.1)
    lamv = torch.tensor([PC["lam"] * v["lam"] for v in variants], device=dev, dtype=torch.float32)
    uses = np.array([v["ver"] for v in variants])
    A = torch.as_tensor(pool["A"], device=dev)
    n_pool, nC = A.shape[0], A.shape[1]
    st = torch.as_tensor(pool["stream"], device=dev)
    nS = int(pool["stream"].max()) + 1
    Y1 = F.one_hot(torch.as_tensor(pool["y"], device=dev), 3).float() * (1 - COMMON["smooth"]) + COMMON["smooth"] / 3
    cw = torch.as_tensor(pool["cw"], device=dev, dtype=torch.float32)
    is_test = pool["is_test"]
    T, crop = (800, int(mod.REVE_CROP)) if k == "R" else (A.shape[-1], 440)
    ar = torch.arange(crop, device=dev)
    eye = torch.eye(nC, device=dev)
    elig = (~is_test, is_test, np.ones(n_pool, bool))
    wp = (1. - PC["w_shared"]) / cfg["batch"]
    t0, last, n_items = time.time(), None, 0

    def inp(rows, Ms):
        r = torch.as_tensor(rows, device=dev)
        x = torch.bmm(Ms[st[r]], A[r])
        if k == "R":
            x = mod.to_reve(x)
        off = torch.as_tensor(rng.integers(0, T - crop + 1, size=len(rows)), device=dev)
        return torch.gather(x, 2, (off[:, None, None] + ar[None, None, :]).expand(-1, nC, -1))

    for ep in range(E):
        g = torch.exp(PC["aug_gain"] * torch.randn(nS, nC, 1, device=dev))
        Ms = g * (eye + PC["aug_mix"] * torch.randn(nS, nC, nC, device=dev) / np.sqrt(nC))
        step_of = rng.integers(0, steps_per, n_pool)
        order = np.argsort(step_of, kind="stable")
        bounds = np.searchsorted(step_of[order], np.arange(steps_per + 1))
        for s in range(steps_per):
            rows = order[bounds[s]:bounds[s + 1]]
            loss = (lamv[:, None] * sum((P[n] ** 2).flatten(2).sum(-1) for n in PNAMES)).sum()
            if len(rows):
                if rng.random() < COMMON["mixup"]:
                    lam = float(rng.beta(COMMON["mix_alpha"], COMMON["mix_alpha"]))
                    I, J, ver = [], [], []
                    for code in range(3):
                        for i in rows[elig[code][rows]]:
                            c = cands[code][i]
                            I.append(i)
                            J.append(c[rng.integers(len(c))])
                            ver.append(code)
                    I, J, ver = np.array(I), np.array(J), np.array(ver)
                    mask = (uses[None, :] == ver[:, None]) & member[:, I].T & member[:, J].T
                    keep = mask.any(1)
                    I, J, mask = I[keep], J[keep], mask[keep]
                    if len(I):
                        x = lam * inp(I, Ms) + (1 - lam) * inp(J, Ms)
                        y = lam * Y1[torch.as_tensor(I, device=dev)] + (1 - lam) * Y1[torch.as_tensor(J, device=dev)]
                else:
                    I = rows
                    mask = member[:, I].T
                    keep = mask.any(1)
                    I, mask = I[keep], mask[keep]
                    if len(I):
                        x, y = inp(I, Ms), Y1[torch.as_tensor(I, device=dev)]
                if len(I):
                    lo, hi = COMMON["amp"]
                    x = x * torch.empty(len(I), 1, 1, device=dev).uniform_(lo, hi)
                    x = x * (torch.rand(len(I), nC, 1, device=dev) > COMMON["ch_drop"]).float()
                    with torch.no_grad():
                        f = chunked(feat, x).float()
                        if cfg["drop"] > 0:
                            f = F.dropout(f, cfg["drop"], training=True)
                    lg = pers_logits(f, W, b, P["gamma"], P["beta"], P["dW"], P["db"])
                    ce = -(F.log_softmax(lg, -1) * (y * cw)[:, None, None, :]).sum(-1)
                    fit = wp * (ce * torch.as_tensor(mask, device=dev)[:, :, None]).sum()
                    loss = loss + fit
                    last = fit.item() / (V * S)
                    n_items += len(I)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
        if ep in (0, E // 4, E // 2, E - 1):
            say(f"  {k} epoch {ep + 1}/{E} fit term {last} |dW| B1 {float(P['dW'][0].flatten(1).norm(dim=1).mean()):.4f} items {n_items} {time.time() - t0:.0f}s")
    out = {n: P[n].detach().cpu() for n in PNAMES}
    return out, dict(seconds=round(time.time() - t0, 1), epochs=E, steps=E * steps_per, items=n_items)


def cell_score(pred, y, bh):
    cs = []
    for c in (False, True):
        m = bh == c
        if m.any():
            cs.append(np.mean([(pred[m & (y == q)] == q).mean() for q in np.unique(y[m])]))
    return 100 * float(np.mean(cs))


def offline_eval(mod, Q, feats, j, pool, params, variants, runs, weights):
    """personal read-outs alone on the test session, recording-order alignment, plain features, no stream state: seed mean of the softmax of the
    crop-mean logits per network; 'sum' = the four networks with the package's blend weights.  A quick look, not the replay."""
    dev = Q.device
    rows = np.flatnonzero(pool["is_test"] & pool["plain"])
    rows = rows[np.lexsort((pool["start"][rows], pool["run"][rows]))]
    y, bh, run = pool["y"][rows], pool["bh"][rows], pool["run"][rows]
    A = torch.as_tensor(pool["A"][rows], device=dev)
    names = [v["name"] for v in variants]
    Pk = {}
    with torch.inference_mode():
        for k, feat in feats.items():
            H = Q.w.obj[k]["heads"]
            W, b = H["W"].float(), H["b"].float()
            S, _, C, R = W.shape
            ship = [H[n][:, j][None].float() for n in PNAMES]
            ship[2] = ship[2].reshape(1, S, 3, C, R)
            par = [params[k][n].to(dev) for n in PNAMES]
            if k == "R":
                xs, offs, crop = mod.to_reve(A), Q.reve_offsets, int(mod.REVE_CROP)
            else:
                xs, offs, crop = A, Q.offsets, Q.crop
            Ls, Lv, Lsh = 0., 0., 0.
            for o in offs:
                f = chunked(feat, xs[..., o:o + crop]).float()
                Ls = Ls + pers_logits(f, W, b, *ship)
                Lv = Lv + torch.cat([pers_logits(f[s:s + 16], W, b, *par) for s in range(0, len(f), 16)])
                Lsh = Lsh + torch.einsum("nscr,skcr->nsk", f, W) + b[None]
            pr = lambda L: torch.softmax(L / len(offs), -1).mean(-2).cpu().numpy()
            pv = pr(Lv)
            d = {"shipped": pr(Ls)[:, 0], "shared": pr(Lsh)}
            for i, nm in enumerate(names):
                if not nm.startswith(("B2_", "B3_")):
                    d[nm] = pv[:, i]
            for pre in ("B2", "B3"):
                d[pre] = np.stack([pv[n, names.index(f"{pre}_{run[n]}")] for n in range(len(rows))])
            Pk[k] = d
    out = {}
    wk = dict(S=weights["deep_w"], F=weights["fbc_w"], R=weights["reve_w"], I=weights["inc_w"])
    for nm in Pk["S"]:
        out[nm] = {k: round(cell_score(Pk[k][nm].argmax(1), y, bh), 2) for k in Pk}
        out[nm]["sum"] = round(cell_score(sum(wk[k] * Pk[k][nm] for k in Pk).argmax(1), y, bh), 2)
    agree = {k: round(float((Pk[k]["B1"].argmax(1) == Pk[k]["shipped"].argmax(1)).mean()), 4) for k in Pk}
    agree["sum"] = round(float((sum(wk[k] * Pk[k]["B1"] for k in Pk).argmax(1) == sum(wk[k] * Pk[k]["shipped"] for k in Pk).argmax(1)).mean()), 4)
    return dict(score=out, B1_same_decision_as_shipped=agree, n=len(rows))


def fit_pool(split, person, session, scale=1.0, tag="fit", nets="SFIR"):
    t0 = time.time()
    path = f"{OUT}/{tag}/{split}__{person}-{session}.pt"
    if os.path.exists(path) and os.path.exists(path[:-3] + ".json"):
        return json.load(open(path[:-3] + ".json"))
    torch.backends.cudnn.benchmark = False      # the number of windows per step varies: no per-shape tuning
    seed = 100 * list(HELD).index(split) + 10 * PEOPLE2.index(person) + int(session)
    mod, model = load_package(split)
    Q = model.pcond2
    src = source(split, Q)
    people = [str(p).split("/")[-1] for p in Q.people]
    j = people.index(person)
    assert all(Q.w.obj[k]["variant"] == "plain" for k in Q.keys), {k: Q.w.obj[k]["variant"] for k in Q.keys}     # features at inference = the plain features fitted on
    pool = build_pool(split, person, session, Q, src, seed)
    is_test, run, level, stream = pool["is_test"], pool["run"], pool["level"], pool["stream"]
    runs = sorted(set(run[is_test].tolist()))
    variants = [dict(name="B1", ver=0, lam=1.), dict(name="B1h", ver=0, lam=.5), dict(name="B1d", ver=0, lam=2.), dict(name="B1q", ver=0, lam=.1),
                dict(name="B1w", ver=0, lam=10.), dict(name="C13", ver=0, lam=1., level=0), dict(name="C23", ver=0, lam=1., level=1)]
    variants += [dict(name=f"B2_{r}", ver=1, lam=1., out=r) for r in runs] + [dict(name=f"B3_{r}", ver=2, lam=1., out=r) for r in runs]
    member = np.zeros((len(variants), len(run)), bool)
    for i, v in enumerate(variants):
        if v["ver"] == 0:
            member[i] = ~is_test & (level <= v.get("level", 2))
        elif v["ver"] == 1:
            member[i] = is_test & (run != v["out"])
        else:
            member[i] = ~is_test | (run != v["out"])
    cands = ([], [], [])
    for i in range(len(run)):
        other = stream != stream[i]
        lv = (level <= level[i]) if level[i] < 2 else np.ones(len(run), bool)
        for code, base in ((0, ~is_test & lv), (1, is_test), (2, np.ones(len(run), bool))):
            c = np.flatnonzero(base & other)
            cands[code].append(c if len(c) else np.flatnonzero(base))
    feats = feature_fns(mod, Q)
    N2 = src["n_train"] * (2 if src["perm_ea"] else 1)
    say(f"{split} {person} s{session}: networks {src['folder']} (both alignments: {src['perm_ea']}), training rows {src['n_train']}, pool {len(run)} rows "
        f"({int((~is_test).sum())} released of sessions {pool['released']}, {int(is_test.sum())} test), {len(variants)} variants, prior error {pool['prior_err']:.1e}")
    params, info = {}, {}
    for k in nets:
        H = Q.w.obj[k]["heads"]
        steps_per = int(np.ceil(N2 / NET[k]["batch"]))
        params[k], info[k] = train_net(k, feats[k], H, pool, variants, member, cands, steps_per, seed * 10 + "SFIR".index(k), scale, mod)
        S_, _, C_, R_ = H["W"].shape
        sh = {n: H[n][:, j].float().cpu().reshape(params[k][n][0].shape) for n in PNAMES}
        cos = lambda a, b_: float(F.cosine_similarity(a.flatten(1), b_.flatten(1), dim=1).mean())
        info[k].update(norm_shipped={n: round(float(sh[n].flatten(1).norm(dim=1).mean()), 4) for n in PNAMES},
                       norm={v["name"]: {n: round(float(params[k][n][i].flatten(1).norm(dim=1).mean()), 4) for n in PNAMES} for i, v in enumerate(variants)},
                       cos_B1_shipped={n: round(cos(params[k][n][0], sh[n]), 4) for n in PNAMES},
                       cos_B3_shipped={n: round(float(np.mean([cos(params[k][n][i], sh[n]) for i, v in enumerate(variants) if v["name"].startswith("B3_")])), 4) for n in PNAMES})
        say(f"  {k} done {info[k]['seconds']}s; shipped norms {info[k]['norm_shipped']}; B1 {info[k]['norm']['B1']}; cosine B1 / shipped {info[k]['cos_B1_shipped']}")
    weights = {q: float(model.cfg.get(q, 0.)) for q in ("deep_w", "fbc_w", "reve_w", "inc_w")}
    ev = offline_eval(mod, Q, {k: feats[k] for k in nets}, j, pool, params, variants, runs, weights) if nets == "SFIR" else None
    summary = dict(split=split, person=person, session=session, scale=scale, source=src, released=pool["released"], runs=runs, variants=[v["name"] for v in variants],
                   n_pool=int(len(run)), n_released=int((~is_test).sum()), n_test=int(is_test.sum()), members={v["name"]: int(member[i].sum()) for i, v in enumerate(variants)},
                   info=info, offline=ev, weights=weights, gpu=torch.cuda.get_device_name(0), seconds=round(time.time() - t0, 1), prior_err=pool["prior_err"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(params=params, variants=[v["name"] for v in variants], runs=runs, person=person, j=j, summary=summary), path + ".tmp")
    os.replace(path + ".tmp", path)
    json.dump(summary, open(path[:-3] + ".json", "w"))
    say(f"{split} {person} s{session} fitted in {time.time() - t0:.0f}s; offline {json.dumps(ev['score']) if ev else None}")
    return summary


# ------------------------------------------------------------------ streaming the real package with substituted personal parameters
CUR = {"run": None, "cache": {}, "hits": 0, "miss": 0}


def _fp(x):
    if isinstance(x, np.ndarray):
        return ("n", x.shape, float(x.reshape(-1)[0]), float(x.sum()))
    if torch.is_tensor(x):
        return ("t", tuple(x.shape), float(x.sum()))
    return repr(x)


def install(mod):
    """record the blend and the four deep terms per model copy; share variant-independent pure functions between the copies of one window."""
    SM, PQ = mod.StreamModel, mod.PCond2Branch
    of = SM._finish

    def finish(self, p):
        self._r23b_blend = np.array(p, np.float64)
        return of(self, p)

    SM._finish = finish
    for name, keys in (("step_sf", ("S", "F")), ("step_inc", ("I",)), ("step_reve", ("R",))):
        def w(self, *a, _o=getattr(PQ, name), _k=keys, **kw):
            out = _o(self, *a, **kw)
            d = self.__dict__.setdefault("_r23b", {})
            for kk, v in zip(_k, out if len(_k) > 1 else (out,)):
                d[kk] = np.array(v, np.float64)
            return out
        setattr(PQ, name, w)

    def memo(name, keyfn):
        orig = getattr(mod, name)

        def g(*a, **kw):
            key = (name,) + keyfn(*a, **kw)
            c = CUR["cache"]
            if key not in c:
                c[key] = orig(*a, **kw)
                CUR["miss"] += 1
            else:
                CUR["hits"] += 1
            return c[key]
        setattr(mod, name, g)

    memo("block_features", lambda X, sfreq, views, ts_isqrt, threads=4: (_fp(X), tuple(views)))
    memo("shallow_features_bn", lambda q, x, bn=None: (id(q), _fp(x), bn is None))
    memo("fbcnet_features_bn", lambda q, x, spectra, bn=None: (id(q), _fp(x), bn is None))
    memo("inception_features_fused", lambda q, x, bn=None: (id(q), _fp(x), bn is None))
    memo("reve_features_multi", lambda base, eeg, pos, L, scale: (id(L), _fp(eeg)))
    memo("aug_covs", lambda X, sfreq: (_fp(X),))
    memo("band_covs", lambda X, sfreq, bands=None: (_fp(X), repr(bands)))
    memo("runid_vector", lambda x, R: (_fp(x),))
    PB = mod.PopBranch
    ostep = PB.step

    def pstep(self, x_aligned):
        key = ("pop", _fp(np.asarray(x_aligned)))
        c = CUR["cache"]
        if key not in c:
            out = ostep(self, x_aligned)
            c[key] = (out, self.feats)
            CUR["miss"] += 1
        else:
            CUR["hits"] += 1
        out, self.feats = c[key]
        return dict(out)

    PB.step = pstep


class Composite:
    """Six copies of the person-conditioned branch (one per held-out run), all advanced with every window; the model is handed the outputs of
    the copy that holds out the current window's run."""
    keep_rfeat, rfeat, ext_gate = False, None, None

    def __init__(self, members):
        self.m = members
        q = next(iter(members.values()))
        self.keys, self.people = q.keys, q.people

    def cur(self):
        return self.m[CUR["run"]]

    def reset_state(self):
        for q in self.m.values():
            q.reset_state()

    def align(self, x):
        for q in self.m.values():
            q.ext_gate, q.keep_rfeat = self.ext_gate, self.keep_rfeat
            q.align(x)
        return self.cur().a

    def step_sf(self):
        outs = {r: q.step_sf() for r, q in self.m.items()}
        c = self.cur()
        self.post_sf, self.g_sf = c.post_sf, c.g_sf
        return outs[CUR["run"]]

    def step_inc(self):
        return {r: q.step_inc() for r, q in self.m.items()}[CUR["run"]]

    def step_reve(self, bf16=False):
        outs = {r: q.step_reve(bf16) for r, q in self.m.items()}
        self.rfeat = getattr(self.cur(), "rfeat", None)
        return outs[CUR["run"]]


def stream_session(split, person, session, passes, tag="fit", limit=0, out_tag="stream", commit=None):
    from track2 import pop_known_modal as km
    t0 = time.time()
    odir = f"{OUT}/{out_tag}/{split}__{person}-{session}"
    os.makedirs(odir, exist_ok=True)
    todo = [(m, s) for m, s in passes if not os.path.exists(f"{odir}/{m}-{s}.npz")]
    if not todo:
        return dict(split=split, person=person, session=session, cached=len(passes))
    mod, model = load_package(split)
    install(mod)
    Q0 = model.pcond2
    dev = Q0.device
    fit = torch.load(f"{OUT}/{tag}/{split}__{person}-{session}.pt", map_location="cpu", weights_only=False)
    names, runs, j = fit["variants"], fit["runs"], fit["j"]
    sib = [e for e in HELD[split] if e != session]
    sibfit = torch.load(f"{OUT}/{tag}/{split}__{person}-{sib[0]}.pt", map_location="cpu", weights_only=False) if sib and os.path.exists(f"{OUT}/{tag}/{split}__{person}-{sib[0]}.pt") else None

    def shared(params, i, oracle=False):
        w = {k: dict(v) for k, v in Q0.w.obj.items()}
        for k in Q0.keys:
            H = dict(w[k]["heads"])
            for n in PNAMES:
                t = H[n].clone()
                t[:, j] = params[k][n][i].to(dev).reshape(t[:, j].shape).to(t.dtype)
                H[n] = t
            if oracle:
                t = H["id_b"].clone()
                t[:, j] += 1000.
                H["id_b"] = t
            w[k]["heads"] = H
        return mod._Shared(w)

    Wv = {}
    PLAIN = [nm for nm in ("B1", "B1h", "B1d", "B1q", "B1w", "C13", "C23") if nm in names]
    for nm in PLAIN:
        Wv[nm] = shared(fit["params"], names.index(nm))
    if sibfit is not None:
        Wv["B1x"] = shared(sibfit["params"], sibfit["variants"].index("B1"))
    for r in runs:
        Wv[f"B2_{r}"] = shared(fit["params"], names.index(f"B2_{r}"))
        Wv[f"B3_{r}"] = shared(fit["params"], names.index(f"B3_{r}"))
        Wv[f"B3o_{r}"] = shared(fit["params"], names.index(f"B3_{r}"), oracle=True)
    VARS = ["pkg", "B1"] + (["B1x"] if sibfit is not None else []) + PLAIN[1:] + ["B2", "B3", "B3o"]

    def newQ(key):
        q = copy.copy(Q0)
        q.__dict__.pop("_r23b", None)
        q.w = Wv[key]
        q.reset_state()
        return q

    d, M = load_meta()
    X = d["X"]
    srows = np.flatnonzero((M["subject"] == person) & (M["session"] == session))
    weights = {q: float(model.cfg.get(q, 0.)) for q in ("deep_w", "fbc_w", "reve_w", "inc_w")}
    res = []
    for mode, seed in todo:
        t1 = time.time()
        rows = km._make_order(d, srows, mode, seed)
        if limit:
            rows = rows[:limit]
        models = {}
        for nm in VARS:
            m = copy.deepcopy(model)
            if nm in ("B2", "B3", "B3o"):
                m.pcond2 = Composite({r: newQ(f"{nm}_{r}") for r in runs})
            elif nm != "pkg":
                m.pcond2 = newQ(nm)
            m.reset_state()
            models[nm] = m
        n, nv = len(rows), len(VARS)
        rec = {q: np.zeros((nv, n, 3), np.float32) for q in ("P", "blend", "S", "F", "I", "R")}
        rec.update(known=np.zeros((nv, n), np.float32), g_sf=np.zeros((nv, n), np.float32), top=np.zeros((nv, n), np.int16))
        tv = np.zeros(nv)
        CUR["hits"] = CUR["miss"] = 0
        for a, i in enumerate(rows):
            CUR["cache"] = {}
            CUR["run"] = int(M["run"][i])
            for vi, nm in enumerate(VARS):
                m = models[nm]
                tq = time.perf_counter()
                with torch.inference_mode():
                    p = m.decision(X[i:i + 1])[0]
                tv[vi] += time.perf_counter() - tq
                Q = m.pcond2
                terms = (Q.cur() if isinstance(Q, Composite) else Q)._r23b
                rec["P"][vi, a], rec["blend"][vi, a] = p, m._r23b_blend
                for q in "SFIR":
                    rec[q][vi, a] = terms[q]
                rec["known"][vi, a], rec["g_sf"][vi, a], rec["top"][vi, a] = m._known, Q.g_sf, int(np.argmax(Q.post_sf))
        CUR["cache"] = {}
        chk = dict(found=False)
        fp = f"{KNOWN}/{split}/stream/{PKG}__{mode}.json"
        if os.path.exists(fp):
            ps = [x for x in json.load(open(fp))["passes"] if x.get("seed") == seed]
            if ps:
                ref = dict(zip(ps[0]["rows"], ps[0]["P"]))
                Pr = np.array([ref[int(i)] for i in rows])
                chk = dict(found=True, max_abs_diff=float(np.abs(Pr - rec["P"][0]).max()), same_decision=float((Pr.argmax(1) == rec["P"][0].argmax(1)).mean()))
        y, bh = M["y"][rows], M["bh"][rows]
        sc = {nm: round(cell_score(rec["P"][vi].argmax(1), y, bh), 2) for vi, nm in enumerate(VARS)}
        tmp = f"{odir}/{mode}-{seed}.tmp.npz"
        np.savez_compressed(tmp, rows=rows, variants=np.array(VARS), weights=json.dumps(weights), check=json.dumps(chk), **rec)
        if not limit:
            os.replace(tmp, f"{odir}/{mode}-{seed}.npz")
        r = dict(mode=mode, seed=seed, n=n, seconds=round(time.time() - t1, 1), check=chk, final=sc, per_variant_s={nm: round(float(t), 1) for nm, t in zip(VARS, tv)},
                 memo=[CUR["hits"], CUR["miss"]])
        say(f"{split} {person} s{session} {mode}-{seed}: {json.dumps(r)}")
        res.append(r)
        del models
        if commit is not None:          # a retried container resumes from the finished passes
            commit()
    return dict(split=split, person=person, session=session, variants=VARS, passes=res, seconds=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0))
