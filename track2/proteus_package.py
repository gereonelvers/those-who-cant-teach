"""Fit, package and check the PROTEUS stream submission (track2/proteus_submission.py).

  fit + package on all released labeled windows:
      .venv/bin/python track2/proteus_package.py package --name pnpl-proteus-v1
  equivalence check: fit on a split's training part, run the *packaged*
  submission.py on its test windows in worker order and compare the score with
  track2/proteus_route.py's (same config):
      .venv/bin/python track2/proteus_package.py verify --split S1k3
"""

import argparse
import hashlib
import os
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/competition"))
sys.path.insert(0, str(ROOT))
from track2 import proteus_submission as sub  # noqa: E402
from track2.proteus_eval import cell_score, load, riemann_mean, splits  # noqa: E402
from track2.proteus_stream import causal_center, order_key  # noqa: E402

SRC = ROOT / "track2/proteus_submission.py"
ART = ROOT / "artifacts/track2"
DEFAULTS = dict(router_view="le", views=list(sub.DEFAULT_VIEWS), deep=None, deep_w=0.25, reve=None, reve_w=0.25, reve_crops=1, k0=5., min_step=0.03, decay=0.8, w_max=0.0, g0=0.95, g_pow=3., w_pool=0.,
                bal_step=0.05, C_head=0.01, C_router=0.01, train_segment="session")
CONFIG_KEYS = ("k0", "min_step", "decay", "w_max", "g0", "g_pow", "w_pool", "bal_step", "router_view")


def raw_features(X, sfreq, views, ts_refs, chunk=128):
    isq = {v: sub.spd_fn(r, lambda w: 1. / np.sqrt(w)) for v, r in ts_refs.items()}
    out = {v: [] for v in views}
    for i in range(0, len(X), chunk):
        F = sub.block_features(X[i:i + chunk], sfreq, views, isq)
        for v in views:
            out[v].append(F[v])
    return {v: np.concatenate(o) for v, o in out.items()}


def _fit_lr(F, y, C, K=3):
    sc = StandardScaler().fit(F)
    sd = np.where(sc.scale_ > 0, sc.scale_, 1.)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit((F - sc.mean_) / sd, y)
    assert list(clf.classes_) == list(range(K))
    return sc.mean_, sd, clf.coef_, clf.intercept_


def _fit_router(F, labels, C):
    sc = StandardScaler().fit(F)
    sd = np.where(sc.scale_ > 0, sc.scale_, 1.)
    clf = LogisticRegression(C=C, max_iter=3000).fit((F - sc.mean_) / sd, labels)
    return sc.mean_, sd, clf


def router_prior(F, people_of, session_of, people, C):
    """Per-person router log-prior ("hub calibration", reports/track2/rep-agree.md, "P04 hub").
    Leave each person q out in turn: fit the router on the others and average its window posteriors
    over q's session-1 windows. m_s = mean over the left-out people q != s of the posterior mass on s;
    b_s = -log(m_s / mean(m)), so the training people, seen as strangers, route uniformly on average.
    Deterministic (lbfgs, fixed data order)."""
    mass = {s: [] for s in people}
    for q in people:
        mu, sd, clf = _fit_router(F[people_of != q], people_of[people_of != q], C)
        inner = [s for s in people if s != q]
        assert list(clf.classes_) == inner
        rows = (people_of == q) & (session_of == 1)
        pm = np.exp(clf.predict_log_proba((F[rows] - mu) / sd)).mean(0)
        for j, s in enumerate(inner):
            mass[s].append(pm[j])
    m = np.array([np.mean(mass[s]) for s in people])
    return -np.log(m / m.mean()), m


# The keys track2/proteus_submission.py reads inside each configuration block of the v27 to v31 pieces (StreamModel and
# RobustHeadsX; the inference file ignores any other key in these blocks, so a misspelt or a later key would be dropped
# without a word). fit() refuses to write a package whose block holds anything else (review of gated-v31, point 3).
BLOCK_KEYS = {"agate": {"lo", "hi", "gmin", "t_min", "c", "exempt"}, "wm": {"w", "gate"}, "rvh": {"lam", "alpha", "known"},
              "rec": {"view", "tau", "route", "known", "keep_sf", "deep_gate", "sharp"}, "sched": {"head", "pkg", "teach", "det"},
              "sf_recognise": {"thr", "nmin", "route", "known"}, "rid": {"nb", "part", "known_off", "part_known_off", "gate", "cs"},
              "pexp": {"g", "T", "k"}, "night": {"w", "nmax", "file", "amp_guard"}}


SCHED_B_TEACH = [0.050, 0.137, 0.174, 0.156, 0.128, 0.082, 0.022]     # v29's teacher exponents (insession_stream23.SCHED_B)


def teacher_with_ea_k0(src, k0, dst):
    """Copy of the teacher file src with its alignment prior weight ea_k0 set to k0 (float64 scalar); every other entry
    unchanged (checked after reloading). Used by cfg "pop_ea_k0" (v32): the teacher's causal whitening starts from k0
    pseudo-windows of the training covariance instead of the trained file's value."""
    import torch
    b = torch.load(src, map_location="cpu", weights_only=True)
    if b["ea_k0"].dtype != torch.float64 or b["ea_k0"].dim() != 0:
        raise ValueError("pop_ea_k0: the teacher file's ea_k0 is not a float64 scalar")
    old = float(b["ea_k0"])
    b2 = dict(b, ea_k0=torch.tensor(float(k0), dtype=torch.float64))
    torch.save(b2, dst)
    c = torch.load(dst, map_location="cpu", weights_only=True)
    same = sorted(c) == sorted(b) and all(torch.equal(c[k], b[k]) and c[k].dtype == b[k].dtype for k in b if k != "ea_k0")
    if not (same and c["ea_k0"].dtype == torch.float64 and float(c["ea_k0"]) == float(k0)):
        raise ValueError("pop_ea_k0: the rewritten teacher file differs in more than ea_k0")
    return old


def check_blocks(config):
    """ValueError if a configuration block of BLOCK_KEYS holds a key the inference file does not read."""
    bad = {k: sorted(set(v) - BLOCK_KEYS[k]) for k, v in config.items() if k in BLOCK_KEYS and isinstance(v, dict) and set(v) - BLOCK_KEYS[k]}
    if bad:
        raise ValueError(f"configuration keys the inference file does not read: {bad}")


def fit(X, meta, idx, sfreq, ch_names, cfg, log=print):
    """Fit all weights on windows `idx` (any order; re-sorted to worker order)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    order = order_key(meta)
    m = np.zeros(len(meta["y"]), bool)
    m[idx] = True
    itr = order[m[order]]
    sub_, y = meta["subject"][itr], meta["y"][itr]
    people = sorted(np.unique(sub_))
    views = list(cfg["views"])
    ts_refs = {}
    for v in views:
        if sub.parse_view(v)[0] == "tsg":
            covs = np.concatenate([sub.view_covs(X[itr[i:i + 128]], sfreq, v) for i in range(0, len(itr), 128)])
            ts_refs[v] = riemann_mean(covs)
    F = raw_features(X[itr], sfreq, views, ts_refs)
    if cfg["train_segment"] == "run":
        seg = np.array([f"{a}|{b}|{c}" for a, b, c in
                        zip(sub_, meta["session"][itr], meta["run"][itr])])
    else:
        seg = np.char.add(np.char.add(sub_, "|"), meta["session"][itr])
    W = {f"{v}_ts_ref": r for v, r in ts_refs.items()}
    # head_perm = N (opt-in, v22): fit the pooled and per-person heads on training sessions whose running re-centring
    # is computed under N random permutations of each session's windows instead of the recording order, so that the
    # heads match a shuffled delivery (reports/track2/insession-search-r7.json; reference track2/insession_r7_fit.py)
    perms = None
    if int(cfg.get("head_perm", 0)) > 0:
        rng = np.random.default_rng(12345)
        perms = [np.concatenate([rng.permutation(np.flatnonzero(seg == s)) for s in dict.fromkeys(seg.tolist())])
                 for _ in range(int(cfg["head_perm"]))]
    yh = y if perms is None else np.concatenate([y[p] for p in perms])
    sh = sub_ if perms is None else np.concatenate([sub_[p] for p in perms])
    for b in views:
        prior = F[b].mean(0)
        if perms is None:
            Fc = causal_center(F[b], seg, prior, cfg["k0"], cfg["min_step"])
        else:
            Fc = np.concatenate([causal_center(F[b][p], seg[p], prior, cfg["k0"], cfg["min_step"]) for p in perms])
        W[f"{b}_prior"] = prior
        mu, sd, coef, b0 = _fit_lr(Fc, yh, cfg["C_head"])
        W[f"{b}_pool_mu"], W[f"{b}_pool_sd"] = mu[None], sd[None]
        W[f"{b}_pool_coef"], W[f"{b}_pool_b"] = coef[None], b0[None]
        heads = [_fit_lr(Fc[sh == s], yh[sh == s], cfg["C_head"]) for s in people]
        for j, k in enumerate(("mu", "sd", "coef", "b")):
            W[f"{b}_head_{k}"] = np.stack([h[j] for h in heads])
        log(f"[fit] block {b}: dim {F[b].shape[1]}, {len(people)} heads")
    ins = cfg.get("insession") or {}
    if any(h.get("view") == "aug" for h in ins.get("heads", [])):
        # delay-embedded tangent-space view for the co-taught in-session heads (submission.aug_covs)
        Ca = np.concatenate([sub.aug_covs(X[itr[i:i + 128]], sfreq) for i in range(0, len(itr), 128)])
        isq = sub.spd_fn(riemann_mean(Ca), lambda x: 1. / np.sqrt(x))
        iu, wts = sub._upper(Ca.shape[-1])
        Ta = np.concatenate([(sub.spd_fn(isq @ Ca[i:i + 128] @ isq, np.log)[..., iu[0], iu[1]] * wts).reshape(len(Ca[i:i + 128]), -1)
                             for i in range(0, len(Ca), 128)])
        prior = Ta.mean(0)
        Tc = causal_center(Ta, seg, prior, cfg["k0"], cfg["min_step"])
        sd = Tc.std(0)
        W.update(aug_ref_isqrt=isq, aug_prior=prior, aug_mu=Tc.mean(0), aug_sd=np.where(sd > 0, sd, 1.))
        log(f"[fit] aug view: dim {Ta.shape[1]}")
    if ins.get("wmap"):
        # v27: population metric of the in-session heads' covariance views (submission.RobustHeadsX wmap; reference
        # track2/insession_r13_metric.fit_metric). Per head on a package view (not the delay-embedded one): from the
        # training rows' head inputs (un-centred feature / pool sd, the head's block), each person x session x class
        # group centred on its own mean, the top `rank` directions V of the within-group scatter and their shrink
        # factors a = 1 - sqrt(lam / (ev + lam)), lam = c * trace / N.
        rank, cc = int(ins["wmap"].get("rank", 32)), float(ins["wmap"].get("c", 10.0))
        grp = np.unique(np.array([f"{a}|{b}|{k}" for a, b, k in zip(sub_, meta["session"][itr], y)]), return_inverse=True)[1]
        for j, h in enumerate(ins.get("heads", [])):
            hv = h.get("view", ins.get("view", "tsg"))
            if hv == "aug":
                continue
            hv = "tsg" if hv == "tsgk" else hv      # the rank-reduced heads share the maps of the full-rank view
            Z = (F[hv] / W[f"{hv}_pool_sd"][0]).astype(np.float64)
            mask = sub._tri_mask(Z.shape[1], len(sub.TS_BANDS), h.get("part", "all"))
            R = Z if mask is None else Z[:, mask]
            R = R.copy()
            for k in np.unique(grp):
                R[grp == k] -= R[grp == k].mean(0)
            G = R @ R.T
            ev, U = np.linalg.eigh(G)
            ev, U = ev[-rank:], U[:, -rank:]
            lam = cc * np.trace(G) / len(G)
            W[f"wmap_V_{j}"] = (R.T @ U / np.sqrt(ev)).astype(np.float32)
            W[f"wmap_a_{j}"] = 1.0 - np.sqrt(lam / (ev + lam))
        log(f"[fit] population metric: rank {rank}, heads {[j for j in range(len(ins.get('heads', []))) if f'wmap_V_{j}' in W]}")
    if ins.get("robust"):
        # state vector of the order-robust in-session heads: 38-58 Hz tangent space (submission.RobustHeads)
        Cs = np.concatenate([sub.band_covs(X[itr[i:i + 128]], sfreq, sub.STATE_BAND) for i in range(0, len(itr), 128)])
        isq = sub.spd_fn(riemann_mean(Cs), lambda x: 1. / np.sqrt(x))[0]
        iu, wts = sub._upper(Cs.shape[-1])
        Tst = sub.spd_fn(isq @ Cs[:, 0] @ isq, np.log)[:, iu[0], iu[1]] * wts
        sd = Tst.std(0)
        W.update(state_ref_isqrt=isq, state_sd=np.where(sd > 0, sd, 1.))
        log(f"[fit] state view: dim {Tst.shape[1]}")
    rv = cfg.get("router_view", "le")
    sc = StandardScaler().fit(F[rv])
    rsd = np.where(sc.scale_ > 0, sc.scale_, 1.)
    router = LogisticRegression(C=cfg["C_router"], max_iter=3000).fit((F[rv] - sc.mean_) / rsd, sub_)
    assert list(router.classes_) == people
    W.update(router_mu=sc.mean_, router_sd=rsd, router_coef=router.coef_, router_b=router.intercept_)
    router_bias = None
    if cfg.get("router_calibrate"):
        router_bias, mass = router_prior(F[rv], sub_, meta["session"][itr].astype(int), people, cfg["C_router"])
        log(f"[fit] router prior: " + ", ".join(f"{s} {b:+.4f}" for s, b in zip(people, router_bias)))
    config = dict(format_version=sub.FORMAT_VERSION, sfreq=sfreq, n_times=int(X.shape[-1]),
                  ch_names=list(ch_names), class_values=[0, 1, 2], class_names=["mi", "sub", "word"],
                  people=people, views=views, **{k: cfg[k] for k in CONFIG_KEYS},
                  fit=dict(C_head=cfg["C_head"], C_router=cfg["C_router"],
                           train_segment=cfg["train_segment"], n_windows=int(len(itr)),
                           head_perm=int(cfg.get("head_perm", 0))))
    if router_bias is not None:
        config.update(router_bias=[float(v) for v in router_bias])
        config["fit"].update(router_calibrate=True, router_prior_mass=[float(v) for v in mass])
    if cfg.get("deep"):
        add_deep(W, config, cfg["deep"], cfg.get("deep_w", 0.25))
    if cfg.get("personal"):
        import torch
        people_ = config["people"]
        for i, person in enumerate(people_):
            blob = torch.load(Path(cfg["personal"]) / f"shallow-{person.split('/')[-1]}.pt",
                              map_location="cpu", weights_only=False)
            for k, src in SHALLOW_MAP.items():
                W[f"personal_{i}_{k}"] = np.stack([st[src].numpy() for st in blob["states"]])
        config.update(personal=True, personal_min_post=float(cfg.get("personal_min_post", 0.1)),
                      personal_source=str(cfg["personal"]))
    if cfg.get("fbc"):
        config.update(fbc_w=float(cfg.get("fbc_w", 0.25)), fbc_crops=int(cfg.get("fbc_crops", 3)),
                      fbc_source=str(cfg["fbc"]))
    if cfg.get("reve"):
        config.update(reve_w=float(cfg.get("reve_w", 0.25)), reve_crops=int(cfg.get("reve_crops", 1)),
                      reve_source=str(cfg["reve"]))
    if cfg.get("revel"):  # second REVE branch (REVE-Large), encoder weights shipped in the ZIP
        config.update(revel_w=float(cfg.get("revel_w", 0.25)), revel_crops=int(cfg.get("revel_crops", 1)),
                      revel_source=str(cfg["revel"]), revel_base_source=str(cfg["revel_base"]))
    if cfg.get("inc"):  # InceptionMI seed ensemble (plain export, track2/deep_inception_branch.py)
        config.update(inc_w=float(cfg.get("inc_w", 0.25)), inc_crops=int(cfg.get("inc_crops", 3)),
                      inc_source=str(cfg["inc"]))
    if cfg.get("personal_inc"):  # v13: per-person InceptionMI (track2/pdeep_final.py), files inceptionmi_<P>.pt
        config.update(personal_inc=True, personal_inc_source=str(cfg["personal_inc"]))
    if cfg.get("personal_reve"):  # v13: per-person REVE-LoRA stacks, files reve_lora_<P>.pt
        config.update(personal_reve=True, personal_reve_source=str(cfg["personal_reve"]))
    if cfg.get("personal_mix") is not None:  # v13: every personal deep branch = (1 - m) general + m personal
        config.update(personal_mix=float(cfg["personal_mix"]))
    if cfg.get("personal_mix_bf16"):  # v13: bfloat16 autocast for the fused REVE mix pass on CUDA
        config.update(personal_mix_bf16=True)
    if cfg.get("pcond"):  # person-conditioned ShallowNet + FBCNet (track2/pcond_final.py), file pcond.pt
        config.update(pcond=True, pcond_source=str(cfg["pcond"]))
    if cfg.get("pcond2"):  # v15 person-conditioned S / F / I / R (track2/v15_final.py), file pcond.pt
        config.update(pcond2=True, pcond2_source=str(cfg["pcond2"]))
        for k in ("pcond2_reweight", "pcond2_shrink", "pcond2_agree", "pcond2_bf16"):
            if cfg.get(k):
                config[k] = True
    if cfg.get("pop"):  # v17: three-stream population model, teacher of the in-session head (track2/pop_plain.py export)
        config.update(pop=True, pop_source=str(cfg["pop"]))
    if cfg.get("sf_recognise"):  # v27: recognition by the deep person classifier alone (submission.py _step_pcond2)
        config.update(sf_recognise=dict(cfg["sf_recognise"]))
    if cfg.get("insession"):  # v16: label-free in-session head (submission.py InSessionHead)
        config.update(insession=dict(cfg["insession"]))
    if cfg.get("rid"):
        # v29: run-identity vector next to the state vector of the in-session heads (submission.runid_vector). cfg "rid"
        # = the encoder blob of track2/runid_modal.py (kind 'spd', head 'eye', one band; trained on run labels of the
        # package's training sessions, no class labels); shipped as plain arrays rid_* (track2/runid_plain.export_plain).
        # cfg "rid_opts": switches of submission.RobustHeadsX (nb, part, known_off, part_known_off, gate), default {}.
        import torch
        from track2.runid_plain import export_plain
        blob = torch.load(cfg["rid"], map_location="cpu", weights_only=False)
        R = export_plain(blob)
        if R["isq"].shape != (len(ch_names),) * 2:
            raise ValueError(f"rid: encoder for {R['isq'].shape[0]} channels, package has {len(ch_names)}")
        W.update({f"rid_{k}": np.asarray(v, np.float64) for k, v in R.items()})
        config.update(rid={"nb": True, "part": True, "cs": float(sub.RID_CS), **dict(cfg.get("rid_opts") or {})},
                      rid_source=str(cfg["rid"]), rid_recipe=blob.get("cfg"),
                      rid_trained_on=blob.get("trained_on"), rid_train=blob.get("train"))
        log(f"[fit] run-identity encoder: {cfg['rid']}, {sum(np.asarray(v).size for v in R.values())} numbers")
    if cfg.get("wm"):
        # v30: window-mean model (submission.window_mean_posterior; reports/track2/v30-slow.md), a multiplier of the blend
        # for unrecognised streams. cfg "wm" = {"w": 0.15[, "gate": true]}. Arrays wm_mu, wm_sd, wm_A, wm_b, wm_drop fitted
        # on the package's training windows (class labels; every session in recording order) by track2/wm_fit.py, the
        # lines of the study's fit. The whitening is the teacher's (prior = mean covariance of the training windows,
        # k0 pseudo-windows): the fit computes that prior from the training windows and checks it against the teacher
        # file's own, which is the one used at inference.
        from track2 import wm_fit as wmf
        rows_ = np.flatnonzero(m)
        drop = wmf.frontal(ch_names)
        prior_, k0_, rel = wmf.train_prior(X, rows_), 2.0, None
        if cfg.get("pop"):
            import torch
            tb = torch.load(cfg["pop"], map_location="cpu", weights_only=True)
            k0_ = float(tb["ea_k0"])
            rel = float(np.abs(tb["ea_prior"].numpy().astype(np.float64) - prior_).max() / np.abs(prior_).max())
            if not rel < 1e-4:
                raise ValueError(f"wm: the teacher's whitening prior differs from the training windows' covariance (relative {rel:.2e}): "
                                 "the teacher file was not trained on this package's training rows")
        mdl = wmf.fit(X, meta["subject"], meta["session"], meta["run"], meta["start"], meta["y"], rows_, prior_, k0_, drop)
        W.update(wm_mu=mdl["mu"], wm_sd=mdl["sd"], wm_A=mdl["A"], wm_b=mdl["b"], wm_drop=np.asarray(drop, np.int64))
        config.update(wm={"w": 0.15, "gate": True, **dict(cfg["wm"])})
        config["fit"].update(wm_n_windows=int(len(rows_)), wm_dropped=[str(ch_names[i]) for i in drop], wm_k0=k0_, wm_prior_rel_diff_to_teacher=rel)
        log(f"[fit] window-mean model: {len(rows_)} windows, without {[str(ch_names[i]) for i in drop]}, teacher prior rel diff {rel}")
    if cfg.get("rvh"):  # v30: REVE-feature head for unrecognised streams (submission.StreamModel "rvh"); nothing is fitted
        if not cfg.get("pcond2"):
            raise ValueError("rvh needs the person-conditioned networks (pcond2)")
        config.update(rvh={"lam": 0.3, "alpha": 0.15, "known": 1.0, **dict(cfg["rvh"])})
    if cfg.get("agate"):
        # v31: adaptive opening of the in-session heads on recognised streams (submission.RobustHeadsX "agate"; reports/track2/
        # returning-bed.md, follow-up 2). Constants; nothing is fitted. Optional cfg "agate"."exempt": the people whose
        # recognised streams keep the unopened gate, fixed here, at build time, in one of two forms, each with a "reason":
        #   {"people": ["P04", ...], "reason": "..."}                                   an explicit list
        #   {"statistic": "<its name>", "values": {person: number, ...}, "at_or_below": x, "reason": "..."}
        #                                         a rule: every person of the build whose supplied number is <= x
        # The numbers come with the package definition (this function computes no statistic). A listed person who is not
        # among the build's people (a hold-out build) is recorded and skipped. The model gets the indices in the order of
        # config["people"]; config["agate_exempt"] and the model card say who is exempt and why.
        if not dict(cfg.get("insession") or {}).get("robust"):
            raise ValueError("agate needs the order-robust in-session heads (insession.robust)")
        ag = {"lo": 0.15, "hi": 0.272, "gmin": 0.75, "t_min": 30, "c": 0.0, **dict(cfg["agate"])}
        ex = ag.pop("exempt", None)
        if ex:
            names = [str(q).split("/")[-1] for q in people]
            if not isinstance(ex, dict) or not str(ex.get("reason") or "").strip():
                raise ValueError("agate.exempt: a dict with 'people' or with 'statistic', 'values', 'at_or_below', and a 'reason'")
            rec_ = dict(reason=str(ex["reason"]))
            if "values" in ex:
                if "people" in ex or not str(ex.get("statistic") or "").strip() or "at_or_below" not in ex:
                    raise ValueError("agate.exempt: the rule form needs 'statistic' (its name), 'values' and 'at_or_below', and no 'people'")
                vals, thr = {str(k).split("/")[-1]: float(v) for k, v in dict(ex["values"]).items()}, float(ex["at_or_below"])
                miss = [n for n in names if n not in vals or not np.isfinite(vals[n])]
                if miss or not np.isfinite(thr):
                    raise ValueError(f"agate.exempt: no finite value of {ex['statistic']!r} for {miss}")
                chosen = [n for n in names if vals[n] <= thr]
                rec_.update(rule=f"{ex['statistic']} <= {thr:g}", statistic=str(ex["statistic"]), at_or_below=thr, values={n: vals[n] for n in names})
            else:
                listed = [str(q).split("/")[-1] for q in ex.get("people") or []]
                if not listed or len(set(listed)) != len(listed):
                    raise ValueError("agate.exempt: 'people' needs at least one person, each once")
                chosen = [n for n in names if n in listed]
                rec_.update(rule="explicit list", listed=listed, not_in_this_build=[n for n in listed if n not in names])
            idx = [names.index(n) for n in chosen]
            if idx:
                ag["exempt"] = idx
            config["agate_exempt"] = dict(people=chosen, indices=idx, **rec_)
            log(f"[fit] adaptive opening: exempt {chosen} ({rec_['rule']}): {rec_['reason']}")
        config.update(agate=ag)
    if cfg.get("pexp"):  # v32: person-expert mix for streams the recogniser does not accept (submission.PCond2Branch._mix); constants
        if not cfg.get("pcond2") or not cfg.get("rec"):
            raise ValueError("pexp needs the person-conditioned networks (pcond2) and the recogniser (rec)")
        config.update(pexp={"g": 1.0, "T": 5.0, "k": 3, **dict(cfg["pexp"])})
    if cfg.get("k3p"):  # v33: the teacher's fused posterior from the crop mean of its per-crop posteriors (submission.PopBranch.k3p)
        if not cfg.get("pop"):
            raise ValueError("k3p needs the teacher (pop)")
        config.update(k3p=True)
    if cfg.get("night"):  # v34: the night pipeline M1 (submission.NightBranch), file night.pt built by track2/v34_night_blob.py
        nc = dict(cfg["night"])
        src = Path(nc.pop("src"))
        config.update(night={"w": 0.05, "file": "night.pt", **nc})
        config["fit"].update(night_source=str(src), night_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    if cfg.get("pop_ea_k0") is not None:
        # v32: the shipped teacher file's ea_k0 replaced at packaging (teacher_with_ea_k0); every fitted part, including the
        # window-mean model, is fitted as before (the window-mean fit reads the source file's own value)
        if not cfg.get("pop"):
            raise ValueError("pop_ea_k0 needs the teacher (pop)")
        import torch
        config["fit"].update(pop_ea_k0=float(cfg["pop_ea_k0"]), pop_ea_k0_source=float(torch.load(cfg["pop"], map_location="cpu", weights_only=True)["ea_k0"]))
    if cfg.get("sched"):  # v29: product schedule of the in-session heads (constants; submission.RobustHeadsX "sched")
        config.update(sched={k: (bool(v) if k == "det" else [float(x) for x in v]) for k, v in dict(cfg["sched"]).items()})
    if cfg.get("rec"):
        # v29k: open-set recogniser of released people (submission.StreamModel.step, key "rec"; reports/track2/known4.md).
        # Weights rec_* from the log band powers of the recogniser's view over the training windows in worker order
        # (track2/known4_fit.rec_weights; reference track2/known4_rec.GaussRec), people in the order of config["people"].
        from track2.known4_fit import rec_weights
        rc = dict(cfg["rec"])
        rw, rpeople = rec_weights(F[rc.get("view", "le_car")], sub_, meta["session"][itr].astype(str),
                                  np.asarray(meta["run"])[itr].astype(int), n_ch=len(ch_names))
        assert rpeople == [str(q) for q in people], (rpeople, people)
        W.update(rw)
        config.update(rec=rc)
        config["fit"].update(rec_R=float(rw["rec_R"]), rec_dim=int(rw["rec_T"].shape[1]))
        log(f"[fit] recogniser: {len(rw['rec_idx'])} band powers -> {rw['rec_T'].shape[1]} dimensions, R {float(rw['rec_R']):.2f}")
    if cfg.get("budget_off"):  # v16: never drop a branch (a run that overruns is Failed and costs no slot)
        config.update(budget_off=True)
    W = {k: np.asarray(v, dtype=np.float32 if (k.startswith("deep_") and k != "deep_prior") or k.startswith("personal_")
                       else np.int64 if k in ("rec_idx", "wm_drop") else np.float64)
         for k, v in W.items()}
    check_blocks(config)
    W["config_json"] = np.array(json.dumps(config))
    return W


SHALLOW_MAP = {"conv_time_w": "conv_time_spat.conv_time.weight", "conv_time_b": "conv_time_spat.conv_time.bias",
               "conv_spat_w": "conv_time_spat.conv_spat.weight", "bn_w": "bnorm.weight", "bn_b": "bnorm.bias",
               "bn_mean": "bnorm.running_mean", "bn_var": "bnorm.running_var",
               "cls_w": "final_layer.conv_classifier.weight", "cls_b": "final_layer.conv_classifier.bias"}


def add_deep(W, config, path, weight):
    """Add a trained ShallowNet seed ensemble (track2/deep_cnn.py blob) as plain arrays."""
    import torch
    from track2.deep_cnn import CROP, TEST_OFFSETS
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob["cfg"].get("model") != "shallow":
        raise ValueError("Only the ShallowNet deep branch is supported")
    for k, src in SHALLOW_MAP.items():
        W[f"deep_{k}"] = np.stack([st[src].numpy() for st in blob["states"]])
    W["deep_prior"] = np.asarray(blob["prior"], np.float64)
    config.update(deep_w=float(weight), deep_k0=float(blob["cfg"].get("k0", 2.)), deep_crop=int(CROP),
                  deep_offsets=[int(o) for o in TEST_OFFSETS], deep_source=str(path),
                  deep_seeds=[int(s) for s in blob.get("seeds", [])])


def declarations(cfg):
    """Training data, external corpora and pretrained weights of a package, for its model card
    (docs/track2/METHOD.md "Data and external corpora"; reports/track2/audit-rehearsal-2.md)."""
    d = dict(training_data=dict(dataset="PROTEUS public release, nm000290 v1.0.0 (NEMAR)", licence="CC BY 4.0",
                                use="every fitted part of the package; 2,655 labelled cue windows of ten people "
                                    "minus excluded_people"))
    if cfg.get("pop"):
        d["external_data"] = dict(
            use="co-training of the teacher network only (pop.pt; docs/track2/METHOD.md item 6): each dataset has its "
                "own output slice on the shared trunk; the BNCI2015004 hand / subtraction / word windows also train "
                "the PROTEUS output at weight 0.3. No external data at inference.",
            people=402, windows=90419,
            corpora=[dict(name="Dreyer2023", source="Zenodo 8089820", licence="CC BY 4.0", people=87, windows=20607),
                     dict(name="Lee2019 MI", source="GigaDB 100542", licence="CC0", people=54, windows=10790),
                     dict(name="PhysionetMI", source="PhysioNet eegmmidb 1.0.0", licence="ODC-By 1.0", people=109, windows=19021),
                     dict(name="Shin2017A", source="TU Berlin hBCI", licence="GNU GPL", people=29, windows=5213),
                     dict(name="Shin2017B", source="TU Berlin hBCI", licence="GNU GPL", people=29, windows=5211),
                     dict(name="BNCI2015004 (Scherer 2015)", source="BNCI Horizon 2020", licence="CC BY-NC-ND 4.0", people=9, windows=7100),
                     dict(name="Wang2022", source="OpenNeuro ds004148", licence="CC0", people=60, windows=17979),
                     dict(name="Shin 2018 word generation", source="DepositOnce 10.14279/depositonce-5830", licence="CC0", people=25, windows=4498)],
            rebuild="python -m track2.reproduce corpus pop")
    if cfg.get("reve") or cfg.get("pcond2") or cfg.get("revel") or cfg.get("personal_reve"):
        d["pretrained_weights"] = [dict(name="brain-bzh/reve-base", revision="dc2a075c287bb2f6c04ee5875bd79535a0f7dba6",
                                        licence="REVE Responsible Use License v1.0 (text in REVE_LICENSE.txt)",
                                        use="frozen encoder with our LoRA and head weights; modified from REVE"),
                                   dict(name="brain-bzh/reve-positions", revision="befa5b57a455b77cf302daf610c2e9ed8140bace",
                                        use="electrode position embedding, used once offline")]
    d["trained_from_scratch"] = ["ShallowFBCSPNet and EEGInceptionMI (braindecode 1.8.1 architectures)", "FBCNet (own implementation)",
                                 "teacher network tri3 (track2/pop_net.py)", "classical decoder and in-session statistics"]
    if "pop-recol" in str(cfg.get("pop", "")):
        d["teacher"] = dict(
            network="tri3, twelve seeds, trained with the covariance of the session's other run type injected into half of "
                    "the training windows (track2/runtype_net.py, rt = {recol: 0.5}); same external corpus as above",
            readout="the three stream read-outs refitted by logistic regression on the acquisition (cue-only) windows of "
                    "the package's training people and folded into the head layers (track2/runtype_final.py)",
            file="pop.pt (same tensors and shapes as the earlier teacher file)", evidence="reports/track2/runtype-teacher.md")
    if cfg.get("rid"):
        d["run_identity_encoder"] = dict(
            what="one learned temporal filter (65 taps, initialised as a 38-58 Hz band-pass), channel covariance with learned "
                 "shrinkage, whitening with the log-Euclidean mean of the training windows, matrix logarithm, upper "
                 "triangle with one learned weight for the diagonal: 861 numbers per window, 68 learned parameters",
            labels="run labels only (which run of its session a window belongs to); no class labels",
            data="PROTEUS public release only (the package's training sessions); no external data",
            use="second state vector of the in-session heads (balancing neighbourhoods, state partialling); weights rid_* "
                "in weights.npz", recipe="q-spd1-t05 (track2/runid_modal.py)", evidence="reports/track2/stack-v29.md")
        d["trained_from_scratch"].append("run-identity encoder (track2/runid_net.py)")
    if cfg.get("sched"):
        d["product_schedule"] = dict(what="21 constants (head weight, package exponent, teacher exponent at seven window "
                                          "counts); nothing fitted in the package build", evidence="reports/track2/stack-v29.md")
        teach = [float(v) for v in dict(cfg["sched"]).get("teach", [])]
        if len(teach) == len(SCHED_B_TEACH) and teach != SCHED_B_TEACH:
            r = sorted({round(a / b, 9) for a, b in zip(teach, SCHED_B_TEACH)})
            d["product_schedule"].update(
                teacher_term=(f"the seven teacher exponents are v29's x {r[0]:g}" if len(r) == 1 else "the teacher exponents differ from v29's")
                + f": {teach}", teacher_term_v29=SCHED_B_TEACH)
    if cfg.get("wm"):
        d["window_mean_model"] = dict(
            what="linear model (3 x 41 read-out, shrinkage LDA) on the mean of every channel over the window, the nine frontal "
                 "channels left out, under the teacher's causal whitening of the stream; its posterior, balanced like the "
                 "teacher's, multiplies the package's blend at exponent 0.15 x (1 - recognition gate) before the in-session heads",
            data="the package's training windows with their class labels; PROTEUS public release only",
            use="unrecognised streams; arrays wm_* in weights.npz; no state besides one balance history per stream",
            evidence="reports/track2/v30-slow.md")
    if cfg.get("agate"):
        ex = dict(cfg["agate"]).get("exempt")
        agc = {"lo": 0.15, "hi": 0.272, "gmin": 0.75, "t_min": 30, **dict(cfg["agate"])}
        fixed = float(agc["hi"]) < -100.
        d["recognised_stream_opening"] = dict(
            what=(f"fixed opening: on a recognised stream the in-session heads' recognition gate g becomes g x {float(agc['gmin']):g} from "
                  f"the {int(agc['t_min']) + 1}st window on (thresholds lo {agc['lo']}, hi {agc['hi']} lie below any agreement); nothing "
                  "fitted in the build; an unrecognised stream is untouched" if fixed else
                  "on a recognised stream the in-session heads' recognition gate g becomes g (1 - (1 - gmin) clip((d - lo) / "
                  "(hi - lo), 0, 1)) from the 31st window on, d = the running agreement (mean pairwise Cohen kappa) of the "
                  "teacher's three streams over the stream so far; thresholds from another data set (62 people); nothing "
                  f"fitted in the build; an unrecognised stream is untouched (constants lo {agc['lo']}, hi {agc['hi']}, gmin {agc['gmin']})"),
            exempt_people=("none" if not ex else "fixed at build time; a stream recognised as one of them, or whose person is "
                           "not certain, keeps the unopened gate; who and why: config.agate_exempt"),
            exemption_as_defined=ex or None, evidence="reports/track2/returning-bed.md (follow-up 2), reports/track2/v31-returning-real.md")
    if cfg.get("pexp"):
        px = {"g": 1.0, "T": 5.0, "k": 3, **dict(cfg["pexp"])}
        d["person_expert_mix"] = dict(
            what=f"for streams the open-set recogniser does not accept: each person-conditioned network's output is r x its usual "
                 f"mix + (1 - r) x a mix of its person heads weighted by the person posterior at temperature {px['T']:g} on its "
                 f"{px['k']} largest entries (weight {px['g']:g} on the person heads), r = the recogniser's gate of the window; "
                 "nothing fitted", evidence="reports/track2/v32-stranger-stack.md, reports/track2/spread-package.md")
    if cfg.get("k3p"):
        d["teacher_crop_mean_posterior"] = dict(
            what="the teacher's fused posterior (the in-session heads' teacher target) is the mean over the teacher's three crops "
                 "of the per-crop softmax posteriors of its oscillatory and shallow streams (the slow stream has one view), instead "
                 "of the softmax of the crop-mean logits; the three stream posteriors (read by the recognised-stream opening), the "
                 "teacher features (read by the teacher-feature heads) and the teacher's whitening are unchanged; nothing fitted",
            reference="track2/mstack_lib._k3p_step", evidence="reports/track2/maxstack.md (piece k), reports/track2/v31-tta.md")
    if cfg.get("night"):
        nc = {"w": 0.05, **{k: v for k, v in dict(cfg["night"]).items() if k != "src"}}
        d["night_pipeline"] = dict(
            what=f"a second, independent causal pipeline (the 'night' pipeline, port form M1) whose class probabilities multiply the "
                 f"package's final output of every window at the fixed weight {nc['w']:g} (p x (p_night + 1e-6)^{nc['w']:g}, "
                 "renormalised); nothing feeds back into the package. Per stream and window: its own causal whitening (running "
                 "mean covariance with the training covariance as a prior of one window); four small spatial-first convolutional "
                 "encoders (0.2 M parameters each); two cross-person logistic read-outs (window mean per channel; 4-8 / 8-13 / "
                 "13-30 Hz power in four 1-s segments); its own label-free in-stream learner (ridge read-outs of five views on the "
                 "buffer's soft labels with exact leave-one-out, class balance within groups of windows that a 38-58 Hz "
                 "covariance view puts together, Ward clusters, refits at a thinning rate). A window whose amplitude is more "
                 "than 100 times off the stream's running median, or with non-finite views, is left out of it (that window keeps the "
                 "package's output); after a "
                 "numerical failure the branch stops for the rest of the stream (the package's output alone); no limit on the "
                 "stream's length" + (f" (configured limit: {nc['nmax']} windows)" if nc.get("nmax") else ""),
            training="encoders trained on all 2,655 released windows of the ten people (four seeds, 12,000 steps, random rotations "
                     "of the whitened sensor space and time-stretch per session block, session-centred cross-entropy; no external "
                     "data); read-outs fitted on the same windows; file night.pt (format night-m1-v1)",
            reference="track2/night_ref.py (night_stream._h_gen, night_feats.views), settings m1_prm of track2/night_port_cfg.json",
            evidence="reports/track2/standalone-night.md (stage 2, form M1, weighting C), reports/track2/chain-v34.md",
            rebuild="python -m track2.v34_night_static; modal run track2/v34_night_modal.py (fold ALL); python -m track2.v34_night_blob")
        d["trained_from_scratch"].append("night pipeline encoders and read-outs (track2/night_core.py, track2/v34_night_train.py)")
    if cfg.get("selection"):
        d["selection"] = dict(cfg["selection"])
    if cfg.get("pop_ea_k0") is not None:
        d["teacher_alignment_prior"] = dict(
            what=f"the teacher's causal whitening of a stream starts from {float(cfg['pop_ea_k0']):g} pseudo-windows of the training "
                 "covariance (pop.pt entry ea_k0; the trained file has 2); it also sets the whitening the window-mean model reads; "
                 "nothing refitted", evidence="reports/track2/perf-audit-v30.md (A09), reports/track2/spread-package.md")
    if cfg.get("rvh"):
        d["reve_feature_head"] = dict(
            what="one more label-free in-session kernel head (ridge 0.3, exponent 0.15) on what the person-conditioned REVE-LoRA "
                 "network hands to its read-out heads (crop mean, twelve seeds concatenated: 7,872 numbers per window), not "
                 "state-partialled, unrecognised streams only; nothing fitted in the build, no extra forward pass",
            evidence="reports/track2/stack-v30.md, reports/track2/anatomy-v28.md (stage 3)")
    if cfg.get("rec"):
        d["recogniser"] = dict(
            what="open-set recognition of released people: nearest person mean of the stream's running mean log band-power "
                 "profile (287 entries of the router view, 100 principal components whitened by the within-run "
                 "covariance), gate from the ratio of that distance to the distance between released people",
            data="the package's training windows; person, session and run labels; no class labels",
            use="either-or next to the router and the deep person classifier (routing of the per-person classical head, "
                "recognition gate of the in-session heads); weights rec_* in weights.npz",
            evidence="reports/track2/known4.md")
    try:
        import subprocess
        d["code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
    except Exception:
        d["code_commit"] = None
    return d


def write_package(W, name, card, extra_files=None):
    out = ART / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(SRC, out / "submission.py")
    np.savez(out / "weights.npz", **W)
    (out / "model_card.json").write_text(json.dumps(card, indent=1))
    for dst, src in (extra_files or {}).items():
        shutil.copy(src, out / dst)
    zpath = ART / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["submission.py", "weights.npz", "model_card.json"] + sorted(extra_files or {}):
            z.write(out / f, f)
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    (ART / f"{name}.sha256").write_text(f"{digest}  {zpath.name}\n")
    print(f"[package] {zpath} {zpath.stat().st_size / 1e6:.1f} MB sha256 {digest}")
    return zpath


def repack(name, config_updates=None):
    """Refresh an existing package's inference code (submission.py) from the repository, keeping
    its fitted weights, optionally updating config keys; re-zip. Python modules other than
    submission.py (the old fbcnet_branch.py / reve_branch.py) are dropped: the contract allows
    none, and their code is now part of submission.py."""
    out = ART / name
    if not out.is_dir():
        raise FileNotFoundError(out)
    files = sorted(f.name for f in out.iterdir() if f.is_file())
    extras = {f: out / f for f in files
              if f not in ("submission.py", "weights.npz", "model_card.json") and not f.endswith(".py")}
    tmp = Path(tempfile.mkdtemp(prefix="pnpl-repack-"))
    for f, src in extras.items():
        shutil.copy(src, tmp / f)
    with np.load(out / "weights.npz", allow_pickle=False) as w:
        W = {k: w[k] for k in w.files}
    card = json.loads((out / "model_card.json").read_text())
    if config_updates:
        cfg = json.loads(str(W["config_json"]))
        cfg.update(config_updates)
        W["config_json"] = np.array(json.dumps(cfg))
        card["config"] = cfg
    zpath = write_package(W, name, card, {f: tmp / f for f in extras})
    shutil.rmtree(tmp)
    return zpath


def load_packaged(zpath, meta_kw):
    """Import submission.py from an extracted copy of the ZIP, as the worker does."""
    tmp = Path(tempfile.mkdtemp(prefix="pnpl-check-"))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp)
    spec = importlib.util.spec_from_file_location("pnpl_packaged_submission", tmp / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solver = mod.Solver.__new__(mod.Solver)
    return solver.load_model({**meta_kw, "submission_dir": tmp}), tmp


def stream_predict(model, X, ite, meta, regime, batch=64):
    """Feed windows in worker order; regime "reset" calls reset_state() at each run."""
    pred = np.empty(len(ite), np.int64)
    if regime in ("reset", "session"):
        # "reset": state reset at every run; "session": the current worker, a fresh
        # model (reset_state) per subject x session stream, one window at a time
        runs = np.array([f"{a}|{b}|{c}" for a, b, c in
                         zip(meta["subject"][ite], meta["session"][ite],
                             meta["run"][ite] if regime == "reset" else [0] * len(ite))])
        for r in dict.fromkeys(runs):
            j = np.flatnonzero(runs == r)
            model.reset_state()
            for s in range(0, len(j), 1):
                pred[j[s]] = model.predict(X[ite[j[s:s + 1]]]).numpy()[0]
    elif regime == "shuffle":
        perm = np.random.default_rng(0).permutation(len(ite))
        for s in range(0, len(ite), batch):
            j = perm[s:s + batch]
            pred[j] = model.predict(X[ite[j]]).numpy()
    else:
        for s in range(0, len(ite), batch):
            pred[s:s + batch] = model.predict(X[ite[s:s + batch]]).numpy()
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["package", "verify", "repack"])
    ap.add_argument("--name", default="pnpl-proteus-v1")
    ap.add_argument("--split", default="S1k3")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--regimes", default="stream,reset")
    ap.add_argument("--exclude", default="", help="comma-separated people left out of a package fit")
    args = ap.parse_args()
    cfg = json.loads(args.config)
    if args.cmd == "repack":  # --name a,b,c ; --config = config keys to update
        for name in args.name.split(","):
            repack(name, cfg)
        return

    X, meta, ch, sfreq = load()
    meta_kw = dict(sfreq=sfreq, ch_names=ch, n_chans=len(ch), n_times=X.shape[-1], n_classes=3,
                   device="cpu")
    if args.cmd == "package":
        excl = [e for e in args.exclude.split(",") if e]
        idx = np.flatnonzero(~np.isin(meta["subject"], excl))
        W = fit(X, meta, idx, sfreq, ch, cfg)
        card = dict(track="bci_decoding", phase="PROTEUS three-command", data="nm000290 v1.0.0 labeled cue "
                    "windows, organizer neuralbench _motor_imagery_stream preprocessing"
                    + (" (neuroai 0.4.0: microvolts, no scaler/clamp)" if os.environ.get("PNPL_PROTEUS_UV") == "1" else ""),
                    excluded_people=excl, config=json.loads(str(W["config_json"])),
                    note="stateful causal adaptation; reset_state() clears it")
        card.update(declarations(cfg))
        extras = {}
        if cfg.get("reve"):
            extras["reve_lora.pt"] = cfg["reve"]
        if cfg.get("revel"):
            extras["revel_lora.pt"] = cfg["revel"]
            extras["revel_base.safetensors"] = cfg["revel_base"]
        if cfg.get("fbc"):
            extras["fbcnet.pt"] = cfg["fbc"]
        if cfg.get("inc"):
            extras["inceptionmi.pt"] = cfg["inc"]
        if cfg.get("pcond"):
            extras["pcond.pt"] = cfg["pcond"]
        if cfg.get("pcond2"):
            extras["pcond.pt"] = cfg["pcond2"]
        if cfg.get("night"):
            extras["night.pt"] = dict(cfg["night"])["src"]
        if cfg.get("pop"):
            extras["pop.pt"] = cfg["pop"]
            if cfg.get("pop_ea_k0") is not None:
                import tempfile
                tdir = Path(tempfile.mkdtemp())
                teacher_with_ea_k0(cfg["pop"], cfg["pop_ea_k0"], tdir / "pop.pt")
                extras["pop.pt"] = tdir / "pop.pt"
        if cfg.get("reve") or cfg.get("revel") or cfg.get("pcond2") or cfg.get("personal_reve"):
            # REVE Responsible Use License v1.0, section 5.1: derivatives ship with the licence text and a notice
            extras["REVE_LICENSE.txt"] = ROOT / "track2/licenses/REVE_LICENSE.txt"
            extras["REVE_NOTICE.txt"] = ROOT / "track2/licenses/REVE_NOTICE.txt"
        if cfg.get("personal"):
            for person in json.loads(str(W["config_json"]))["people"]:
                pid = person.split("/")[-1]
                extras[f"fbcnet_{pid}.pt"] = Path(cfg["personal"]) / f"fbcnet-{pid}.pt"
        for key, dst, src in (("personal_inc", "inceptionmi_{}.pt", "inceptionmi-{}-plain.pt"),
                              ("personal_reve", "reve_lora_{}.pt", "reve-{}.pt")):
            if cfg.get(key):
                for person in json.loads(str(W["config_json"]))["people"]:
                    pid = person.split("/")[-1]
                    extras[dst.format(pid)] = Path(cfg[key]) / src.format(pid)
        write_package(W, args.name, card, extras)
        return
    folds = [x for x in splits(meta, args.split) if not (x[0].startswith("S1") and "+pool" not in x[0])]
    order = order_key(meta)
    regimes = args.regimes.split(",")
    cells = {r: {} for r in regimes}
    for name, tr, te in folds:
        W = fit(X, meta, np.flatnonzero(tr), sfreq, ch, cfg, log=lambda *a: None)
        zpath = write_package(W, f"verify-{args.split}-{args.name}", dict(note="verification build, not for upload"))
        ite = order[te[order]]
        for regime in regimes:
            model, tmp = load_packaged(zpath, meta_kw)
            full = np.zeros(len(meta["y"]), int)
            full[ite] = stream_predict(model, X, ite, meta, regime)
            cells[regime].update(cell_score(meta, te, full[te])[1])
            shutil.rmtree(tmp)
        print(f"[verify] fold {name} done", flush=True)
    res = {r: 100 * float(np.mean(list(c.values()))) for r, c in cells.items()}
    # batch independence and channel robustness on the stream regime
    model, tmp = load_packaged(zpath, meta_kw)
    p1 = stream_predict(model, X, ite[:150], meta, "stream", batch=1)
    model.reset_state()
    p64 = stream_predict(model, X, ite[:150], meta, "stream", batch=37)
    perm = np.random.default_rng(0).permutation(len(ch))
    extra = ["EMG1", "EMG2", "EOG1", "EOG2"]
    model2, tmp2 = load_packaged(zpath, {**meta_kw, "ch_names": [ch[i] for i in perm] + extra,
                                         "n_chans": len(ch) + 4})
    Xp = np.concatenate([X[ite[:150]][:, perm], np.random.default_rng(1).normal(
        size=(150, 4, X.shape[-1])).astype(np.float32)], 1)
    pp = model2.predict(Xp).numpy()
    print(json.dumps(dict(split=args.split, config=cfg, packaged_score=res, batch_invariant=bool((p1 == p64).all()),
                          channel_permutation_invariant=bool((pp == p1).all()),
                          empty_batch=list(model.predict(X[:0]).shape)), indent=1))
    shutil.rmtree(tmp)
    shutil.rmtree(tmp2)


if __name__ == "__main__":
    main()
