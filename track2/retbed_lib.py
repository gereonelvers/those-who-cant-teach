"""Returning-person bed on Stieger 2021: the computations.  Launcher: track2/retbed_modal.py.

THE BED `stg6` (own files; the `stg4` bed of track2/bed3_data.py holds the first, the last and two sessions in between of every person, i.e.
sessions 1 / 4 / 8 / 11 or 1 / 3 / 5 / 7, and no session 2): sessions 1 to 6 of the 62 people, fetched from the publisher and cut with the
functions that made `stg4` (track2/anat_corpus_prep._stieger_session: organizer preprocessing, the 41 PROTEUS channels, one 4-second window of
480 samples per artefact-free trial of at least 4 s), at most 200 windows per session drawn evenly over the four classes (fixed seed).
Format of track2/bed3_data.py (X float16 (n, 41, 480), y, subj, sess, order, run = contiguous stretch of one task type, rtype = task type).

A regime key "<partition><i>" (partition g: six groups of 10 or 11 of the 62 people, every person in exactly one group) names a GROUP.
Everything of the population kind is fitted on SESSION 1 of the group's people, so every one of them is "known from one session":
    teacher   tri3, shipped recipe with external co-training (track2/bed3_net.py, arm R), trained on the group's session-1 windows
    base      the classical base with the package's feature functions (track2/fresh3_known_proxy.py: ten views, one logistic head per
              person and view fitted on that person's session 1, causal re-centring with the training prior) and the package's router
              (le_car, calibrated)
    views     the in-session heads' views as track2/proteus_package.fit builds them (reference, scaling, population metric, rank-20 twin,
              delay-embedded view, slow view, state vector), fitted on the group's session-1 windows
    runid     the run-identity encoder of v29k on the runs of the group's session 1
Test streams of a key: RETURNING = sessions 2 to 6 of the group's people; NEW = sessions 2 to 6 of the next group's people (so every
person-session is streamed once as a returning and once as a new person's).
Per test stream the views file holds, for every delivery order,
    pe  the experts' mean (all heads of the group, the own head among them for a returning person)      = what an unrecognised stream gets
    po  the person's OWN head (returning streams only)
    pr  the router's mix (posterior over the group's people x their heads), rg the router's gate, rn [the router names the right person]
and the engine composes the base of a variant from them (option "_base"):
    exp  pe | rec  (1 - w) pe + w po, w = 0.5 = the package's w_max at a full gate (recognition GIVEN, from the first window) | own  po |
    oth  the other people's heads only | router  (1 - w rg) pe + w rg pr (recognition by the classical router, label-free)
and hands the heads the recognition gate "_g": a number g in [0, 1] (constant raw gate gate_lo + g gate_width) or "router" (rg as raw gate).
Every other option is an option of the replay engine (track2/fresh4_bed_engine.make_engine(K) on top of v28_options()).
All code below follows track2/bed3_modal.py (teacher_job, views_job, runid_job, engine_job); what differs is the training set (session 1 of
a group), the own head / router outputs, and the base composition."""
import json
import os

BED = "stg6"; NG = 6; W_MAX = 0.5; SESSIONS = (1, 2, 3, 4, 5, 6); CAP = 200
SEEDS = {"g": 2026, "h": 2027}
PASSES = ("chrono", "perm1", "perm2", "perm3", "perm4", "runs")
BINS = ((0, 12), (12, 30), (30, 60), (60, 100), (100, 150), (150, 4000))
MAC = "/tmp/pnpl-track2/eeg-foundation-challenge"
OUT = "/out"; SRC = "/out/bed/stg6"

# ------------------------------------------------------------------ data
def fetch_person(subject, log=print):
    """sessions 1 to 6 of one person from the publisher -> /out/src/<subject>.npz (X float16, y, session, task, order = position among the
    session's kept windows) and .json; at most CAP windows per session, evenly over the classes"""
    import time
    import numpy as np
    from track2 import anat_corpus_prep as P
    dst = f"{OUT}/src/{subject:03d}.npz"
    if os.path.exists(dst[:-4] + ".json"): return json.load(open(dst[:-4] + ".json"))
    os.makedirs("/tmp/mne_data", exist_ok=True); t0 = time.time(); X, y, sess, task, order, infos = [], [], [], [], [], []
    for s in SESSIONS:
        r = None; err = None
        for attempt in range(3):
            try: r = P._stieger_session(subject, s); err = None; break
            except Exception as e:
                err = repr(e)[:300]; log(f"[fetch] person {subject} session {s} attempt {attempt}: {err}"); time.sleep(20)
        if err is not None: infos.append(dict(session=s, error=err)); continue
        if r is None: infos.append(dict(session=s, missing=True)); continue
        W, yy, tk, info, real, nsrc, chn = r; keep = np.arange(len(yy))
        if len(yy) > CAP:
            rng = np.random.default_rng(700000 + 100 * subject + s); gs = [np.flatnonzero(yy == k) for k in range(4)]; take = [rng.choice(g, min(CAP // 4, len(g)), replace=False) for g in gs]
            got = np.concatenate(take); rest = np.setdiff1d(keep, got); keep = np.sort(np.concatenate([got, rng.choice(rest, CAP - len(got), replace=False)])) if len(got) < CAP else np.sort(got)
        X.append(W[keep].astype(np.float16)); y.append(yy[keep]); task.append(tk[keep]); sess.append(np.full(len(keep), s)); order.append(keep)
        infos.append(dict(info, n=int(len(keep)), classes=np.bincount(yy[keep], minlength=4).tolist())); log(f"[fetch] person {subject} session {s}: kept {info['kept']} -> {len(keep)}, {time.time() - t0:.0f}s")
    out = dict(subject=subject, per_session=infos, n=int(sum(len(a) for a in y)), seconds=round(time.time() - t0))
    if any("error" in i for i in infos): return dict(out, failed=True)          # nothing is written: the next call tries again
    if y:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez(dst + ".tmp.npz", X=np.concatenate(X), y=np.concatenate(y).astype(np.int16), session=np.concatenate(sess).astype(np.int16), task=np.concatenate(task).astype(np.int16), order=np.concatenate(order).astype(np.int32)); os.replace(dst + ".tmp.npz", dst)
    json.dump(out, open(dst[:-4] + ".json", "w")); return out


def build_bed(log=print):
    """the person files -> /out/bed/stg6/bed.npz + meta.json in the format of track2/bed3_data.py (its build_stieger and _pack)"""
    import glob
    import numpy as np
    from track2 import bed3_data as D
    X, y, subj, sess, order, run, rtype = [], [], [], [], [], [], []
    for f in sorted(glob.glob(f"{OUT}/src/*.npz")):
        z = np.load(f); s = int(os.path.basename(f)[:3]); n = len(z["y"]); ss, tk, od = z["session"].astype(int), z["task"].astype(int), z["order"].astype(int); rn = np.zeros(n, int)
        for q in np.unique(ss):          # runs = contiguous stretches of one task type in recording order
            i = np.flatnonzero(ss == q); i = i[np.argsort(od[i], kind="stable")]; rn[i] = np.cumsum(np.r_[0, np.diff(tk[i]) != 0])
        X.append(z["X"]); y.append(z["y"].astype(int)); subj.append(np.full(n, s)); sess.append(ss); order.append(od); run.append(rn); rtype.append(tk)
    bed, meta = D._pack("stg4", X, y, subj, sess, order, run, rtype, 41, {}); meta["name"] = BED; meta["sessions"] = list(SESSIONS); meta["cap_per_session"] = CAP
    D.save(SRC, bed, meta); return meta


def load(x=True):
    import numpy as np
    z = np.load(f"{SRC}/bed.npz"); meta = json.load(open(f"{SRC}/meta.json"))
    d = {k: z[k].astype(int) for k in ("y", "subj", "sess", "order", "run", "rtype")}; d["sid"] = d["subj"] * 100 + d["sess"]
    if x: d["X"] = z["X"]
    d["rows_of"] = {int(q): (lambda r: r[np.argsort(d["order"][r], kind="stable")])(np.flatnonzero(d["sid"] == q)) for q in np.unique(d["sid"])}
    return d, meta


def plan(B, key):
    """group, next group, training streams (first session of the group's people), returning and new test streams of a key"""
    import numpy as np
    people = np.asarray(sorted(int(p) for p in np.unique(B["subj"]))); perm = np.random.default_rng(SEEDS[key[0]]).permutation(people)
    G = [np.sort(perm[i::NG]).tolist() for i in range(NG)]; i = int(key[1:]); grp, new = G[i], G[(i + 1) % NG]
    ses = {int(p): sorted(int(q) % 100 for q in B["rows_of"] if int(q) // 100 == int(p)) for p in people}
    return dict(group=grp, new=new, train=[p * 100 + ses[p][0] for p in grp], ret=[p * 100 + s for p in grp for s in ses[p][1:]], newp=[p * 100 + s for p in new for s in ses[p][1:]], first={p: ses[p][0] for p in grp})


def passes(sid, r0, run):
    """delivery orders of one stream (r0 = its rows in recording order): recording order, four random permutations, runs shuffled (seeds of bed3_modal.passes)"""
    import numpy as np
    out = [("chrono", r0)] + [(f"perm{k}", np.random.default_rng(1000 * int(sid) + k).permutation(r0)) for k in (1, 2, 3, 4)]
    ru = np.random.default_rng(7000 + int(sid)).permutation(np.unique(run[r0])); out.append(("runs", np.concatenate([r0[run[r0] == r] for r in ru])))
    return out


def bacc(pr, yy, K):
    import numpy as np
    return 100 * float(np.mean([np.mean(pr[yy == k] == k) for k in range(K) if (yy == k).any()]))


def info():
    import numpy as np
    B, meta = load(x=False); people = sorted(int(p) for p in np.unique(B["subj"])); out = dict(meta=meta, people=people, sessions={}, groups={})
    for p in people: out["sessions"][p] = {int(q) % 100: int(len(r)) for q, r in B["rows_of"].items() if int(q) // 100 == p}
    runs = []; cls = []
    for q, r in B["rows_of"].items():
        ru = np.unique(B["run"][r]); runs.append(len(ru)); cls.append(np.bincount(B["y"][r], minlength=meta["K"]).tolist())
        if len(out.setdefault("example", [])) < 3: out["example"].append(dict(sid=int(q), runs=[dict(run=int(u), rtype=int(B["rtype"][r][B["run"][r] == u][0]), n=int((B["run"][r] == u).sum()), classes=np.bincount(B["y"][r][B["run"][r] == u], minlength=meta["K"]).tolist()) for u in ru]))
    out["runs_per_stream"] = [int(min(runs)), float(np.median(runs)), int(max(runs))]; out["class_counts_per_stream_min"] = np.min(cls, 0).tolist(); out["class_counts_per_stream_max"] = np.max(cls, 0).tolist()
    for k in ("g",):
        for i in range(NG): pl = plan(B, f"{k}{i}"); out["groups"][f"{k}{i}"] = dict(group=pl["group"], new=pl["new"], train=len(pl["train"]), ret=len(pl["ret"]), newp=len(pl["newp"]), first=sorted(set(pl["first"].values())))
    return out


# ------------------------------------------------------------------ teacher (GPU)
def teacher(key, force=False, log=print):
    import shutil, time
    import numpy as np
    import torch
    import torch.multiprocessing as mp
    from track2 import bed3_net as N
    t0 = time.time(); d = f"{OUT}/{key}/teach"
    if os.path.exists(f"{d}/done.json") and not force: return json.load(open(f"{d}/done.json"))
    B, meta = load(); K = meta["K"]; scale = float(np.sqrt(B["X"].shape[1] / meta["n_real"]))
    pl = plan(B, key); tr_sids, te_sids = pl["train"], pl["ret"] + pl["newp"]
    use = np.concatenate([B["rows_of"][q] for q in tr_sids + te_sids]); loc = {int(g): i for i, g in enumerate(use)}; lrows = lambda rows: np.array([loc[int(g)] for g in rows])          # the key's windows, local rows
    X = B["X"][use]; del B["X"]; y, subj, run = B["y"][use], B["subj"][use], B["run"]
    rows_tr = np.concatenate([lrows(B["rows_of"][q]) for q in tr_sids]); C = N.covs(X); prior = C[rows_tr].mean(0)
    Atr = np.concatenate([N.align(X, C, lrows(B["rows_of"][q]), prior, scale=scale) for q in tr_sids]); cfg = N.arm_cfg("R", len(rows_tr)); tmp = "/tmp/retbed_train.npz"; np.savez(tmp, A=Atr, y=y[rows_tr], subj=subj[rows_tr])
    os.makedirs("/tmp/corpus", exist_ok=True)
    for f in ("sup1_X.npy", "sup1_meta.npz", "sup1_info.json"): shutil.copy(f"/ext/aligned/{f}", f"/tmp/corpus/{f}")
    log(f"[{key}] teacher: {len(rows_tr)} training windows of {len(tr_sids)} people (first session), {cfg['net']['epochs']} epochs, {len(cfg['seeds'])} seeds, K {K}, data ready {time.time() - t0:.0f}s")
    with mp.get_context("spawn").Pool(min(6, len(cfg["seeds"]))) as pool:
        states = pool.map(N._seed_worker, [(cfg, tmp, s, "cuda", "/tmp/corpus", None, K, meta["shared"], tuple(meta["exclude"])) for s in cfg["seeds"]])
    t_train = time.time() - t0; log(f"[{key}] teacher trained, {t_train:.0f}s")
    models = N.models_of(states, cfg, X.shape[1], "cuda"); HP = N.head_params(models, K); os.makedirs(d, exist_ok=True)
    Ftr = N.features(models, Atr, "cuda"); seg = np.unique(subj[rows_tr], return_inverse=True)[1]; wp = 1.0 / np.bincount(seg)[seg]; RO = N.fit_readout(Ftr, y[rows_tr], wp, K, "cuda"); del Ftr
    acc = {"ret": [], "new": [], "ret_roall": [], "new_roall": []}; ret = set(pl["ret"])
    for q in te_sids:
        rec = {}
        for pn, og in passes(q, B["rows_of"][q], run):
            o = lrows(og); Fe = N.features(models, N.align(X, C, o, prior, scale=scale), "cuda"); t3, st = N.posteriors(HP, Fe)
            for v in N.XV:
                Z = Fe[v].reshape(len(o), -1).astype(np.float64); Z = N.cz_rows(Z) if v in ("osc", "slow") else Z; rec[f"{pn}|G_{v}"] = (Z @ Z.T).astype(np.float32)
            rec[f"{pn}|o"] = og.astype(np.int32); rec[f"{pn}|t3"] = (t3 / t3.sum(1, keepdims=True)).astype(np.float32); rec[f"{pn}|st"] = np.stack([st[v] for v in N.XV], 1).astype(np.float32)
            t = N.readout_posterior(RO, Fe); rec[f"{pn}|t3_roall"] = (t / t.sum(1, keepdims=True)).astype(np.float32)
            if pn == "perm1":
                for rn in ("", "_roall"): t = rec[f"{pn}|t3{rn}"].astype(float); acc[("ret" if q in ret else "new") + rn].append(bacc((t / t.mean(0)).argmax(1), y[o], K))
        np.savez(f"{d}/S{q}.npz", **rec)
    info_ = dict(key=key, K=K, group=pl["group"], n_train=int(len(rows_tr)), epochs=cfg["net"]["epochs"], seeds=len(cfg["seeds"]), streams=len(te_sids), teacher_acc={k: float(np.mean(v)) for k, v in acc.items()},
                 train_seconds=round(t_train), seconds=round(time.time() - t0))
    torch.save(dict(states=states, prior=prior, cfg=cfg, info=info_), f"{d}/teacher.pt"); json.dump(info_, open(f"{d}/done.json", "w")); return info_


# ------------------------------------------------------------------ classical base (experts, own head, router) and head views (CPU)
def views(key, force=False, log=print):
    import sys, time
    import numpy as np
    sys.path.insert(0, "/harness")
    from track2 import fresh3_known_proxy as P
    from track2 import proteus_submission as sub
    t0 = time.time(); d = f"{OUT}/{key}/views"
    if os.path.exists(f"{d}/done.json") and not force: return json.load(open(f"{d}/done.json"))
    B, meta = load(); K = meta["K"]; SF = 120.0; rank = int(round(20 * meta["n_real"] / 41)); CF = P.CFG
    pl = plan(B, key); grp = [int(p) for p in pl["group"]]; tr_sids, te_sids = pl["train"], pl["ret"] + pl["newp"]; ret = set(pl["ret"])
    use = np.concatenate([B["rows_of"][q] for q in tr_sids + te_sids]); ntr = int(sum(len(B["rows_of"][q]) for q in tr_sids)); loc = {int(g): i for i, g in enumerate(use)}
    X = B["X"][use].astype(np.float32); del B["X"]; y, subj, sid = B["y"][use], B["subj"][use], B["sid"][use]; n = len(use)
    rows_of = {q: np.array([loc[int(g)] for g in B["rows_of"][q]]) for q in tr_sids + te_sids}          # local rows of a stream, recording order
    # ---- the classical base: ten views, one head per person of the group on that person's FIRST session, router on le_car
    P.C3 = f"/tmp/c3-{key}"; os.makedirs(P.C3, exist_ok=True)
    F = P.features(dict(name=BED, X=X, y=y, subj=subj, sess=B["sess"][use], order=B["order"][use], K=K, rank=rank), np.arange(ntr), f"{BED}{key}")["full"]
    priors = {v: np.asarray(F[v][:ntr], np.float64).mean(0) for v in P.VIEWS}; heads = {v: [] for v in P.VIEWS}
    take = lambda v, r: np.asarray(F[v][np.sort(r)], np.float64)[np.argsort(np.argsort(r))]
    for pi, p in enumerate(grp):
        r1 = rows_of[p * 100 + pl["first"][p]]
        for v in P.VIEWS:
            rng = np.random.default_rng(12345 + pi); Fc, yy = [], []
            for _ in range(CF["head_perm"]):
                pm = rng.permutation(len(r1)); Fc.append(P.causal_center(take(v, r1)[pm], priors[v], CF["k0"], CF["min_step"])); yy.append(y[r1][pm])
            heads[v].append(P.fit_lr(np.concatenate(Fc), np.concatenate(yy), CF["C_head"], K))
    log(f"[{key}] classical features and heads of {len(grp)} people (first session, {ntr} windows), {time.time() - t0:.0f}s")
    router = P.fit_router(np.asarray(F[P.ROUTER_VIEW][:ntr], np.float64), subj[:ntr], grp, True)
    log(f"[{key}] router fitted (calibrated), {time.time() - t0:.0f}s")

    def centred_train_sd(Fa):
        """sd of the causally re-centred training features (per training stream in recording order), as the package's pool sd"""
        prior = Fa[:ntr].mean(0); return np.concatenate([P.causal_center(Fa[rows_of[q]], prior, CF["k0"], CF["min_step"]) for q in tr_sids]).std(0)
    msub = np.sort(np.random.default_rng(1).choice(ntr, min(3000, ntr), replace=False))            # rows of the population metric
    gm = np.unique(np.array([f"{a}|{b}" for a, b in zip(sid[:ntr][msub], y[:ntr][msub])]), return_inverse=True)[1]

    def metric(Ztr, rank=32, cc=10.0):
        R = Ztr[msub].copy()
        for k in np.unique(gm): R[gm == k] -= R[gm == k].mean(0)
        G = R @ R.T; ev, U = np.linalg.eigh(G); ev, U = ev[-rank:], U[:, -rank:]; lam = cc * np.trace(G) / len(G)
        return R.T @ U / np.sqrt(ev), 1.0 - np.sqrt(lam / (ev + lam))
    rng = np.random.default_rng(0)
    # ---- tangent view of the heads (proteus_package.fit): reference, scaling, off-diagonal / diagonal parts, metric, rank-reduced twin
    Cb = np.concatenate([sub.band_covs(X[i:i + 256], SF) for i in range(0, n, 256)]); ref = P.riemann_ref(Cb[:ntr], rng)
    isq = sub.spd_fn(ref, lambda w: 1. / np.sqrt(w)); T = np.concatenate([sub.ts_features(Cb[i:i + 2048], isq) for i in range(0, len(Cb), 2048)])
    sd = centred_train_sd(T); sd = np.where(sd > 0, sd, 1.0); Zt = T / sd
    off = sub._tri_mask(T.shape[1], len(sub.TS_BANDS), "offdiag"); dg = sub._tri_mask(T.shape[1], len(sub.TS_BANDS), "diag")
    VO, aO = metric(Zt[:ntr, off]); VD, aD = metric(Zt[:ntr, dg])
    wv, U = np.linalg.eigh(ref); k = rank; Uk = U[..., -k:]; Wp = np.swapaxes(Uk / np.sqrt(wv[..., None, -k:]), -1, -2); cu, wts = sub._upper(X.shape[1])
    Zk = np.concatenate([((lambda Tk: Tk[..., cu[0], cu[1]] * wts)(Uk @ sub.spd_fn(Wp @ Cb[i:i + 2048] @ np.swapaxes(Wp, -1, -2), np.log) @ np.swapaxes(Uk, -1, -2))).reshape(len(Cb[i:i + 2048]), -1) for i in range(0, len(Cb), 2048)]) / sd
    del Cb, T
    # ---- delay-embedded view A
    sa = np.sort(rng.choice(ntr, min(ntr, 1500), replace=False)); isa = sub.spd_fn(P.riemann_ref(np.concatenate([sub.aug_covs(X[sa[i:i + 128]], SF) for i in range(0, len(sa), 128)]), rng), lambda w: 1. / np.sqrt(w))
    nA = isa.shape[-1]; iu, wa = sub._upper(nA)
    Ta = np.concatenate([(sub.spd_fn(isa @ sub.aug_covs(X[i:i + 128], SF) @ isa, np.log)[..., iu[0], iu[1]] * wa).reshape(len(X[i:i + 128]), -1).astype(np.float32) for i in range(0, n, 128)])
    ma = sub._tri_mask(Ta.shape[1], len(sub.AUG_BANDS), "offdiag"); sda = centred_train_sd(Ta); Za = (Ta / np.where(sda > 0, sda, 1.0))[:, ma]; del Ta
    # ---- slow view E (the base's erp view, un-centred, scaled) with its metric; state vector S
    Fe = np.asarray(F["erp"], np.float64); sde = centred_train_sd(Fe); Ze = Fe / np.where(sde > 0, sde, 1.0); VE, aE = metric(Ze[:ntr]); del Fe
    Cs = np.concatenate([sub.band_covs(X[i:i + 256], SF, sub.STATE_BAND) for i in range(0, n, 256)]); iss = sub.spd_fn(P.riemann_ref(Cs[:ntr], rng), lambda w: 1. / np.sqrt(w))[0]
    cu, wts = sub._upper(Cs.shape[-1]); Ts = sub.spd_fn(iss @ Cs[:, 0] @ iss, np.log)[:, cu[0], cu[1]] * wts; ssd = Ts[:ntr].std(0); Zs = Ts / np.sqrt(np.mean(np.where(ssd > 0, ssd, 1.0) ** 2))
    log(f"[{key}] head views, {time.time() - t0:.0f}s")
    sh = lambda Z, V, a: Z - (Z @ V) * a @ V.T
    os.makedirs(d, exist_ok=True); st = {k_: [] for k_ in ("ret_exp", "ret_own", "ret_oth", "ret_rec", "new_exp", "ret_gate", "new_gate", "ret_named", "ret_named_after20")}; S = len(grp)
    for q in te_sids:
        ix = rows_of[q]; r0 = B["rows_of"][q]; g = lambda Z: np.asarray(Z, np.float64) @ np.asarray(Z, np.float64).T; isret = q in ret; j = grp.index(q // 100) if isret else -1
        rec = dict(r0=r0.astype(np.int32), y=y[ix].astype(np.int8), run=B["run"][r0].astype(np.int16), rtype=B["rtype"][r0].astype(np.int16), nS=Zs.shape[1], nD=int(dg.sum()), ret=int(isret), n_heads=S,
                   O=g(Zt[ix][:, off]), D=g(Zt[ix][:, dg]), Om=g(sh(Zt[ix][:, off], VO, aO)), Dm=g(sh(Zt[ix][:, dg], VD, aD)), Okm=g(sh(Zk[ix][:, off], VO, aO)), Dkm=g(sh(Zk[ix][:, dg], VD, aD)),
                   A=g(Za[ix]), E=g(Ze[ix]), Em=g(sh(Ze[ix], VE, aE)), S=g(Zs[ix]))
        for pn, og in passes(q, r0, B["run"]):
            o = np.array([loc[int(a)] for a in og]); H = np.zeros((S, len(o), K))
            for v in P.VIEWS:
                Xc = P.causal_center(take(v, o), priors[v], CF["k0"], CF["min_step"])
                for hi, (mu, sdv, coef, b) in enumerate(heads[v]): H[hi] += P.softmax(((Xc - mu) / sdv) @ coef.T + b)
            H /= len(P.VIEWS)
            z = ((take(P.ROUTER_VIEW, o) - router["mu"]) / router["sd"]) @ router["coef"].T + router["b"]; lp = z - z.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True)) + router["bias"]
            E_ = np.zeros(S); post = np.zeros((len(o), S))
            for t in range(len(o)): E_ = CF["decay"] * E_ + lp[t]; post[t] = P.softmax(E_)
            gr = np.clip((post.max(1) - CF["g0"]) / (1 - CF["g0"]), 0, 1) ** CF["g_pow"]
            rec[f"pe|{pn}"] = H.mean(0); rec[f"pr|{pn}"] = np.einsum("ts,stk->tk", post, H); rec[f"rg|{pn}"] = gr
            if isret: rec[f"po|{pn}"] = H[j]; rec[f"rn|{pn}"] = (post.argmax(1) == j)
            if pn == "perm1":
                yy = y[o]
                if isret:
                    st["ret_exp"].append(P.bal_acc(yy, H.mean(0), K)); st["ret_own"].append(P.bal_acc(yy, H[j], K)); st["ret_oth"].append(P.bal_acc(yy, (H.sum(0) - H[j]) / (S - 1), K)); st["ret_rec"].append(P.bal_acc(yy, (1 - W_MAX) * H.mean(0) + W_MAX * H[j], K))
                    st["ret_gate"].append(float(gr.mean())); st["ret_named"].append(float((post.argmax(1) == j).mean())); st["ret_named_after20"].append(float((post.argmax(1) == j)[20:].mean()))
                else: st["new_exp"].append(P.bal_acc(yy, H.mean(0), K)); st["new_gate"].append(float(gr.mean()))
        np.savez(f"{d}/S{q}.npz", **rec)
    info_ = dict(key=key, K=K, rank=rank, group=grp, n_train=ntr, ret=[int(q) for q in pl["ret"]], newp=[int(q) for q in pl["newp"]], quick={k_: float(np.mean(v)) for k_, v in st.items()}, seconds=round(time.time() - t0))
    json.dump(info_, open(f"{d}/done.json", "w")); return info_


# ------------------------------------------------------------------ run identity (v29k's encoder recipe; GPU)
def runid(key, force=False, log=print):
    import time
    import numpy as np
    import torch
    os.makedirs(MAC, exist_ok=True)
    from track2 import runid_net as RN
    from track2.runid_train import DEF
    from track2.runid_lib import intrinsic, sqdist
    t0 = time.time(); d = f"{OUT}/{key}/rid"
    if os.path.exists(f"{d}/done.json") and not force: return json.load(open(f"{d}/done.json"))
    B, meta = load(); X = B["X"]; run, rows_of = B["run"], B["rows_of"]; pl = plan(B, key); tr_sids, te_sids = pl["train"], pl["ret"] + pl["newp"]
    c = dict(DEF, kind="spd", head="eye", ext=[], p_frac=1.0, n_sess=12, per_run=8, lr=0.003, front_lr=0.3, in_drop=0.0, steps=2000, tau=0.05, bands=[[38, 58]])
    RN.IU = np.triu_indices(X.shape[1]); dev = "cuda"; torch.manual_seed(c["seed"]); rng = np.random.default_rng(c["seed"])
    enc = RN.RunEncoder(kind=c["kind"], n_dom=1, d=c["d"], hid=c["hid"], drop=c["drop"], in_drop=c["in_drop"], bands=c["bands"], klen=c["klen"], m=c["m"], n_ch=X.shape[1], shrink=c["shrink"], layers=c["layers"],
                        norm_in=c["norm_in"], head=c["head"], metric=c["metric"], bimap=c["bimap"], pairw=c["pairw"]).to(dev)
    trm = np.concatenate([rows_of[q] for q in tr_sids]); S_p = [[rows_of[q][run[rows_of[q]] == r] for r in np.unique(run[rows_of[q]])] for q in tr_sids]
    get = lambda rows: torch.as_tensor(X[np.sort(rows)].astype(np.float32)[np.argsort(np.argsort(rows))], device=dev)
    refs = lambda: enc.set_reference(0, get(rng.choice(trm, min(4000, len(trm)), replace=False)))
    refs(); front = [q for n_, q in enc.named_parameters() if n_.startswith(("temp", "spat"))]; head = [q for n_, q in enc.named_parameters() if not n_.startswith(("temp", "spat")) and q.requires_grad]
    groups = [dict(params=head, lr=c["lr"])] + ([dict(params=front, lr=c["lr"] * c["front_lr"])] if front else [])
    opt = torch.optim.AdamW(groups, weight_decay=c["wd"]); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g_["lr"] for g_ in groups], total_steps=c["steps"], pct_start=0.1)
    for step in range(c["steps"]):
        enc.train(); ix, sb, rb = [], [], []
        for b, si in enumerate(rng.choice(len(S_p), c["n_sess"], replace=c["n_sess"] > len(S_p))):
            for r, rows in enumerate(S_p[si]): ix.append(rng.choice(rows, c["per_run"], replace=len(rows) < c["per_run"])); sb += [b] * c["per_run"]; rb += [r] * c["per_run"]
        zt = enc(get(np.concatenate(ix)).float())
        loss = RN.supcon_within(zt, torch.as_tensor(sb, device=dev), torch.as_tensor(rb, device=dev), c["tau"], c["metric"], nca=c["loss"] == "nca")
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt.step(); sched.step()
        if (step + 1) % c["refresh"] == 0: refs()
        if step % 500 == 0: log(f"[{key}] run identity step {step} loss {float(loss):.3f} {time.time() - t0:.0f}s")
    enc.set_reference(0, get(trm[:: max(1, len(trm) // 8000)])); enc.eval()
    emb = lambda rows: torch.cat([enc(get(rows[i:i + 1024]).float()) for i in range(0, len(rows), 1024)]).double().detach().cpu().numpy()
    with torch.no_grad():             # output scale: mean squared distance between two windows of a training session = 1
        enc.out_scale.fill_(1.0); m2 = []
        for q in tr_sids:
            ee = emb(rows_of[q]); g_ = ee @ ee.T; dg_ = np.diag(g_); m2.append((dg_[:, None] + dg_[None] - 2 * g_).sum() / (len(ee) * (len(ee) - 1)))
        enc.out_scale.fill_(float(1.0 / np.sqrt(np.mean(m2))))
        os.makedirs(d, exist_ok=True); share = {"ret": [], "new": []}; chance = []; ret = set(pl["ret"])
        for q in te_sids:
            r0 = rows_of[q]; E = emb(r0); np.save(f"{d}/S{q}.npy", E.astype(np.float32))
            o = np.random.default_rng(int(q)).permutation(len(r0)); share["ret" if q in ret else "new"].append(np.nanmean(intrinsic(sqdist(E[o]), dict(run=run[r0][o]), 10)["run"][60:])); chance.append(1.0 / len(np.unique(run[r0])))
    info_ = dict(key=key, same_run_share_late={k: float(np.mean(v)) for k, v in share.items()}, chance=float(np.mean(chance)), dim=int(E.shape[1]), seconds=round(time.time() - t0)); json.dump(info_, open(f"{d}/done.json", "w"))
    return info_


# ------------------------------------------------------------------ engine (CPU, one stream per call; pool worker)
BASE0 = {"spec": {"O": [0.1, 0.0], "D": [0.3, 0.0], "Ok": [0.1, 0.0], "Dk": [0.3, 0.0], "A": [0.3, 0.0], "E": [1.0, 0.0]}, "groups": [{"osc": [0.3, 0.0], "sh": [0.3, 0.0], "slow": [0.3, 0.0]}]}


def _resolve(opt):
    import track2.stack_v29_lib as L
    C = dict(SCHED_B=L.SCHED_B, BASE0=BASE0)
    out = {}
    for k, v in opt.items():
        v = C[v[1:]] if isinstance(v, str) and v.startswith("@") else v
        if k == "@": out.update(v)          # {"@": "@BASE0"}: a constant that is a set of options
        else: out[k] = v
    return out


def engine_stream(args):
    """one stream through every variant and delivery order -> /out/<key>/res/<tag>/S<sid>.json (kept if present).
    variants {name: options}; reserved options: "_base" exp | rec | own | oth | router (default exp; rec / own / oth exist for returning
    streams only), "_g" number in [0, 1] | "router" (the heads' recognition gate; default 0), "_w" the routed head's weight at a full gate
    (default 0.5), "_ro" "roall" (teacher posterior of the refitted read-out), "_teach" "new" (returning streams: the teacher of the key in which
    the person is new)."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    key, q, tag, variants, pass_names = args
    dst = f"{OUT}/{key}/res/{tag}/S{q}.json"
    if os.path.exists(dst): return int(q), json.load(open(dst))
    os.makedirs(MAC, exist_ok=True)                                   # the replay modules address the repository by this path
    from track2.fresh4_bed_engine import make_engine, v28_options
    threadpool_limits(1); meta = json.load(open(f"{SRC}/meta.json")); K = meta["K"]; eng = make_engine(K); base_kw = v28_options()
    V = np.load(f"{OUT}/{key}/views/S{q}.npz"); Tz = np.load(f"{OUT}/{key}/teach/S{q}.npz"); r0 = V["r0"]; pos = {int(g): i for i, g in enumerate(r0)}; res = {}
    rf = f"{OUT}/{key}/rid/S{q}.npy"; ER = np.load(rf).astype(float) if os.path.exists(rf) else None; isret = bool(int(V["ret"])); S = int(V["n_heads"]); TN = None
    for pn in pass_names:
        o = Tz[f"{pn}|o"]; ix = np.array([pos[int(g)] for g in o]); sl = np.ix_(ix, ix); yy = V["y"][ix].astype(int); n = len(o); st = Tz[f"{pn}|st"].astype(float)
        G0 = dict(O=V["O"][sl], D=V["D"][sl], A=V["A"][sl], E=V["E"][sl], S=V["S"][sl], Ok=V["Okm"][sl], Dk=V["Dkm"][sl]); Galt = dict(O=V["Om"][sl], D=V["Dm"][sl], E=V["Em"][sl])
        if ER is not None: G0["SR"] = G0["S"] / 500.0 + ER[ix] @ ER[ix].T                      # track2/stack_v29_lib.prep: S / CS + E E', CS = 500
        GX = {v: Tz[f"{pn}|G_{v}"].astype(float) for v in ("osc", "sh", "slow")}
        pe = V[f"pe|{pn}"].astype(float); pr_ = V[f"pr|{pn}"].astype(float); rg = V[f"rg|{pn}"].astype(float); po = V[f"po|{pn}"].astype(float) if isret else None
        t3 = Tz[f"{pn}|t3"].astype(float); raw = lambda p_: bacc((p_ / p_.mean(0)).argmax(1), yy, K)
        r = dict(n=int(n), y="".join(map(str, yy.tolist())), teacher=raw(t3), teacher_roall=raw(Tz[f"{pn}|t3_roall"].astype(float)), raw_exp=raw(pe), router_gate=float(rg.mean()), router_gate20=float(rg[20:].mean()))
        if isret: r.update(raw_own=raw(po), raw_oth=raw((S * pe - po) / (S - 1)), raw_rec=raw((1 - W_MAX) * pe + W_MAX * po), router_named=float(V[f"rn|{pn}"].mean()), router_named20=float(V[f"rn|{pn}"][20:].mean()))
        for vn, opt in variants.items():
            opt = dict(opt); base = opt.pop("_base", "exp"); g_ = opt.pop("_g", 0.0); w = float(opt.pop("_w", W_MAX)); ro = opt.pop("_ro", ""); tk = opt.pop("_teach", "")
            if base in ("rec", "own", "oth") and not isret: continue
            if tk == "new" and not isret: continue
            kw = dict(base_kw, **_resolve(opt))
            if kw.get("rid") and ER is None: continue
            if base == "exp": p = pe
            elif base == "rec": p = (1 - w) * pe + w * po
            elif base == "own": p = po
            elif base == "oth": p = np.maximum((S * pe - po) / (S - 1), 1e-12)
            elif base == "router": p = (1 - w * rg[:, None]) * pe + w * rg[:, None] * pr_
            else: raise ValueError(base)
            gate = rg.copy() if g_ == "router" else None if isinstance(g_, dict) else np.full(n, 1.0 if float(g_) >= 1 else (0.0 if float(g_) <= 0 else kw["gate_lo"] + float(g_) * kw["gate_width"]))
            T = dict(t3=Tz[f"{pn}|t3_{ro}"].astype(float) if ro else t3, osc=st[:, 0], sh=st[:, 1], slow=st[:, 2]); GXv = GX
            if tk == "new":          # follow-up: the teacher (posterior, streams, x-head views) of the key in which this person is NEW (it never saw the person); everything else stays the group's
                if TN is None: TN = np.load(f"{OUT}/{key[0]}{(int(key[1:]) - 1) % NG}/teach/S{q}.npz")
                assert np.array_equal(TN[f"{pn}|o"], o); sn = TN[f"{pn}|st"].astype(float); T = dict(t3=TN[f"{pn}|t3"].astype(float), osc=sn[:, 0], sh=sn[:, 1], slow=sn[:, 2]); GXv = {v: TN[f"{pn}|G_{v}"].astype(float) for v in ("osc", "sh", "slow")}
                r["teacher_new"] = raw(T["t3"])
            if gate is None:         # "_g": {"adapt": {lo, hi, gmin, t_min[, c]}}: the adaptive gate on a stream recognised from the first window (g = 1), from the agreement of THIS variant's teacher streams
                g2, gate = adaptive_gate(coherence(np.stack([T["osc"], T["sh"], T["slow"]], 1), K), np.ones(n), g_["adapt"]); kw = dict(kw, gate_lo=0.0, gate_width=1.0); r[vn + "|gmean"] = float(g2.mean()); r[vn + "|gend"] = float(g2[-1])
            inp = dict(G=dict(G0, **GXv), Galt=Galt, nS=int(V["nS"]), nD=int(V["nD"]), p=p / p.sum(1, keepdims=True), gate=gate, y=yy, run=V["run"][ix].astype(int), teachers=T)
            o_ = eng(inp, **kw); o_, dg_ = o_ if isinstance(o_, tuple) else (o_, {}); pr = np.asarray(o_).argmax(1)
            r[vn] = bacc(pr, yy, K); r[vn + "|pred"] = "".join(map(str, pr.tolist()))
            if isinstance(dg_, dict) and dg_.get("g") is not None: r[vn + "|g"] = float(np.mean(dg_["g"]))
        res[pn] = r
    os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = f"{dst}.{os.getpid()}.tmp"; json.dump(res, open(tmp, "w")); os.replace(tmp, dst)
    return int(q), res


# ------------------------------------------------------------------ label-free observables of a stream, and the adaptive gate (follow-up of 16 November)
def causal_dec(P):
    """decision of every window at arrival, balanced by the running sum of the posteriors delivered so far, the window included
    (track2/stack_v29_lib._Guard._rb = insession_stream19.RobustHeadsG._rb)"""
    import numpy as np
    P = np.maximum(np.asarray(P, np.float64), 1e-9); P = P / P.sum(1, keepdims=True); return (P / np.cumsum(P, 0)).argmax(1)


def run_kappa(D, K):
    """D (n, S) decisions of S sources -> (n,) mean pairwise Cohen kappa over the windows 0..t (stack_v29_lib._Kappa, for K classes)"""
    import numpy as np
    n, S = D.shape; t = np.arange(1, n + 1, dtype=np.float64); cnt = np.cumsum(np.eye(K)[D], 0) / t[:, None, None]; ks = []
    for a in range(S):
        for b in range(a + 1, S):
            po = np.cumsum(D[:, a] == D[:, b]) / t; pe = (cnt[:, a] * cnt[:, b]).sum(1); ks.append((po - pe) / np.maximum(1.0 - pe, 1e-9))
    return np.mean(ks, 0)


def coherence(st, K):
    """running agreement of the teacher's three streams: st (n, 3, K) stream posteriors in delivered order -> (n,)"""
    import numpy as np
    return run_kappa(np.stack([causal_dec(st[:, i]) for i in range(st.shape[1])], 1), K)


def adaptive_gate(d, g, form):
    """the recognition gate of a recognised stream opened where the teacher's streams agree:
        g'_t = g_t (1 - (1 - gmin) s_t),   s_t = clip((d_t - lo) / (hi - lo), 0, 1) for t >= t_min, else 0
    d (n,) running stream agreement, g (n,) the heads' gate in [0, 1] (0 for an unrecognised stream: nothing changes).
    -> (g', raw gate whose running mean is g': to be used with gate_lo = 0, gate_width = 1)"""
    import numpy as np
    d = np.asarray(d, float) - float(form.get("c", 0.0)) / np.sqrt(np.arange(len(d)) + 1.0)          # "c": a cautious agreement, d_t - c / sqrt(t + 1)
    s = np.clip((d - form["lo"]) / max(form["hi"] - form["lo"], 1e-9), 0, 1); s[:int(form.get("t_min", 30))] = 0.0
    g2 = np.asarray(g, float) * (1.0 - (1.0 - form["gmin"]) * s); t = np.arange(len(g2)); raw = (t + 1) * g2 - t * np.r_[0.0, g2[:-1]]
    return g2, raw


def observe(key):
    """per returning stream and delivery order, without labels: the teacher's stream agreement (running, causal: `coh`, its trajectory at
    windows 30 / 60 / 100 / 150 / end; and with the plain session balance as reports/track2/hard-people-v29.md: `coh_plain`), for the group's own
    teacher and for the teacher that never saw the person (suffix _n); agreement of the teacher's decision with the recognised base's
    (`k_tb`), the own head's mean margin, the recognised base's margin, the teacher's margin, agreement of the own head with the others."""
    import numpy as np
    meta = json.load(open(f"{SRC}/meta.json")); K = meta["K"]; d = json.load(open(f"{OUT}/{key}/views/done.json")); nkey = f"{key[0]}{(int(key[1:]) - 1) % NG}"; out = {}
    kap = lambda a, b: float(run_kappa(np.stack([a, b], 1), K)[-1]); pdec = lambda P: (P / P.mean(0)).argmax(1); mar = lambda P: float(np.mean(np.sort(P, 1)[:, -1] - np.sort(P, 1)[:, -2]))
    for q in d["ret"]:
        V = np.load(f"{OUT}/{key}/views/S{q}.npz"); S = int(V["n_heads"]); res = {}
        for sfx, Tz in (("", np.load(f"{OUT}/{key}/teach/S{q}.npz")), ("_n", np.load(f"{OUT}/{nkey}/teach/S{q}.npz"))):
            for pn in ("chrono", "perm1", "perm2", "runs"):
                st = Tz[f"{pn}|st"].astype(float); t3 = Tz[f"{pn}|t3"].astype(float); c = coherence(st, K); r = res.setdefault(pn, {}); n = len(c)
                pe = V[f"pe|{pn}"].astype(float); po = V[f"po|{pn}"].astype(float); rec = (1 - W_MAX) * pe + W_MAX * po
                r["coh" + sfx] = float(c[-1]); r["coh_t" + sfx] = [float(c[min(i, n - 1)]) for i in (29, 59, 99, 149)]; r["coh_mean" + sfx] = float(c[30:].mean())
                r["coh_plain" + sfx] = float(np.mean([kap(pdec(st[:, a]), pdec(st[:, b])) for a, b in ((0, 1), (0, 2), (1, 2))])); r["k_tb" + sfx] = kap(pdec(t3), pdec(rec)); r["t_margin" + sfx] = mar(t3)
                if not sfx: r["own_margin"] = mar(po); r["rec_margin"] = mar(rec); r["k_own_oth"] = kap(pdec(po), pdec(np.maximum((S * pe - po) / (S - 1), 1e-12)))
        out[int(q)] = res
    return out
