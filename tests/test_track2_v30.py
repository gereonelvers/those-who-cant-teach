"""v30, piece 1: the window-mean multiplier of the blend (configuration key "wm") of the PROTEUS stream model, against
its references: track2/v30_slow_stream.WindowMean (streaming reference), track2/v30_slow_run.base_mul + the replay engine
(the replay that produced the evidence), track2/v30_slow_lib.wm_fit (the fit)."""

import copy
import json
import os

import numpy as np
import pytest

from track2 import proteus_package as pk
from track2 import proteus_submission as ps
from track2 import wm_fit as wmf
from track2.proteus_submission import RobustHeadsX
from track2.v30_slow_stream import WindowMean
from test_track2_insession import CH, FakePopX, data, fitted, run  # noqa: F401  (data is a fixture)
from test_track2_v29 import HCFG, HEADS, REC, V28_INS, XH, _add_rid, _stranger, _synthetic, _v29_model, sched_b

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WM = {"w": 0.15, "gate": True}
DUMMY = dict(prior=np.eye(2), k0=2.0, mu=np.zeros(2), sd=np.ones(2), A=np.zeros((3, 2)), b=np.zeros(3))     # for balanced() / base() alone


def reference(ref_factory, steps, Q, weight=0.15, gate=True):
    """The replay's definition, one window at a time. steps: per delivered window the arguments of the heads' step
    (feats, state, p, t3, gate_raw, xfeats, state2); Q: the window-mean posteriors.
    Pass 1: the v29k reference heads on the unmultiplied blend give, per window, the state neighbours, the order
    detector's weight and the recognition gate (none of them depends on the blend): what the replay reads from its
    recorded v29 pass (c['nb'], c['w'], c['g']). Pass 2: q balanced with those neighbours and that weight
    (WindowMean.balanced), blend x q ** (weight x (1 - g)) (WindowMean.base; track2/v30_slow_run.base_mul with ':g'),
    and the v29k reference heads on the multiplied blend."""
    r1, cap = ref_factory(), []
    orig = r1._bal

    def spy(P, hist, nb, key=None):
        if key == "t":
            cap.append((np.array(nb, int), float(r1.w)))
        return orig(P, hist, nb, key)
    r1._bal = spy
    for a in steps:
        r1.step(*a[:6], state2=a[6])
    g = list(r1.Gt)
    assert len(cap) == len(steps)
    r2, wm, out, P2 = ref_factory(), WindowMean(DUMMY), [], []
    for t, a in enumerate(steps):
        qb = wm.balanced(Q[t], cap[t][0], cap[t][1])
        p2 = wm.base(a[2], qb, weight * ((1.0 - g[t]) if gate else 1.0))
        P2.append(p2)
        out.append(r2.step(a[0], a[1], p2, a[3], a[4], a[5], state2=a[6]))
    return np.array(out), np.array(g), np.array(P2)


# ---------------------------------------------------------------- heads against the reference (synthetic)

@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("gate", ["stranger", "mixed", "recognised"])
@pytest.mark.parametrize("variant", ["v30a", "ungated", "on v28 heads"])
def test_wm_heads_match_reference(variant, gate, order):
    """RobustHeadsX with wm (on the v29k heads; ungated; on the v28 heads) == the replay's definition to 1e-9, for
    unrecognised, partly recognised and recognised streams, in recording order and under a random permutation."""
    from track2 import insession_stream15 as ref15
    from track2 import insession_stream23 as ref23
    d = _synthetic(13)
    T, rng = d["T"], d["rng"]
    G = {"stranger": np.zeros(T), "mixed": rng.uniform(0.3, 1.0, size=T), "recognised": np.ones(T)}[gate]
    Q = rng.dirichlet(np.ones(3) * 3, size=T)
    o = np.arange(T) if order == "chrono" else np.random.default_rng(5).permutation(T)
    v29 = variant != "on v28 heads"
    wmap = {0: d["wm"]["O"], 1: d["wm"]["D"], 3: d["wm"]["E"], 4: d["wm"]["O"], 5: d["wm"]["D"]}
    mine = RobustHeadsX(HCFG, HEADS, wmap=wmap, rid=True if v29 else None, sched=sched_b() if v29 else None,
                        wm=dict(WM, gate=variant != "ungated"))
    make = lambda: ref23.RobustHeadsV29(bal_step=0.05, wmap=ref15.two_view_wmap(d["wm"]), **(ref23.RECOMMENDED_V29 if v29 else ref23.V28))
    steps = [(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], d["XF"][i], d["S2"][i]) for i in o]
    a = np.array([mine.step(*s[:6], state2=s[6] if v29 else None, wmq=Q[i]) for s, i in zip(steps, o)])
    b, g, P2 = reference(make, steps, Q[o], gate=variant != "ungated")
    assert np.isfinite(a).all() and np.abs(a - b).max() < 1e-9
    assert np.abs(np.array(mine.raw_p) - P2).max() < 1e-12            # the multiplied blend is what the heads keep
    plain = RobustHeadsX(HCFG, HEADS, wmap=wmap, rid=True if v29 else None, sched=sched_b() if v29 else None)
    c = np.array([plain.step(*s[:6], state2=s[6] if v29 else None) for s in steps])
    if gate == "recognised" and variant != "ungated":
        assert g.min() == 1.0 and np.array_equal(a, c)                # gate fully open: nothing changes, bit for bit
    else:
        assert np.abs(a - c).max() > 1e-4


def test_wm_absent_is_bit_identical_and_needs_its_posterior():
    d = _synthetic(3, T=40)
    steps = [(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], 0.0, d["XF"][i], d["S2"][i]) for i in range(d["T"])]
    outs = []
    for kw in (dict(), dict(wm=None), dict(wm={})):
        h = RobustHeadsX(HCFG, HEADS, rid=True, sched=sched_b(), **kw)
        outs.append(np.array([h.step(*s[:6], state2=s[6], wmq=np.array([0.7, 0.2, 0.1])) for s in steps]))     # a posterior given to heads without the key is ignored
    assert np.array_equal(outs[0], outs[1]) and np.array_equal(outs[0], outs[2])
    h = RobustHeadsX(HCFG, HEADS, rid=True, sched=sched_b(), wm=WM)
    with pytest.raises(ValueError):
        h.step(*steps[0][:6], state2=steps[0][6])


# ---------------------------------------------------------------- the posterior and the teacher's whitening

def _ea_whiteners(X, prior, k0):
    """PopBranch.step_raw's causal alignment, with the package's own _inv_sqrt: W_t after window t has been taken in."""
    S, n, out = k0 * np.asarray(prior, np.float64), float(k0), []
    for x in np.asarray(X, np.float64):
        xd = x - x.mean(-1, keepdims=True)
        S = S + xd @ xd.T / xd.shape[-1]
        n += 1
        out.append(ps._inv_sqrt(S / n))
    return out


def test_window_mean_posterior_matches_reference_synthetic():
    rng = np.random.default_rng(1)
    C = 41
    A0 = rng.normal(size=(C, C)) * 0.3 + np.eye(C)
    arrays = dict(prior=A0 @ A0.T * 90.0, k0=2.0, drop=np.array([0, 3, 7, 11]), mu=rng.normal(size=C) * 0.1, sd=rng.uniform(0.5, 1.5, C),
                  A=rng.normal(size=(3, C)), b=rng.normal(size=3))
    X = (rng.normal(size=(30, C, 480)) * 12 + rng.normal(size=(30, C, 1)) * 4).astype(np.float32)
    X[5] *= 8.0
    X[6] = 0.0
    ref = WindowMean(arrays)
    M = dict(mu=arrays["mu"], sd=arrays["sd"], A=arrays["A"], b=arrays["b"], drop=arrays["drop"])
    for x, W in zip(X, _ea_whiteners(X, arrays["prior"], 2.0)):
        x64 = np.asarray(x, np.float64)
        keep = x64.copy()
        q = ps.window_mean_posterior(x64, W, M)
        assert np.array_equal(x64, keep)                              # the window itself is not modified
        assert np.abs(q - ref.posterior(x)).max() < 1e-12 and abs(q.sum() - 1) < 1e-12


def test_whitening_is_the_shipped_teachers_and_the_all_people_fit(tmp_path):
    """Real PopBranch (the v29 teacher file) on released windows: the posterior computed from the teacher's own
    whitening state after step_raw == WindowMean with the teacher's prior, to 1e-9; and with the all-people fit's own
    prior (float64 against the teacher file's float32) the difference is far below anything that matters."""
    pop_path, wm_path, npz = ROOT + "/artifacts/track2/pop-recol.pt", ROOT + "/artifacts/track2/v30-wm-all.npz", ROOT + "/data/track2/official/proteus_windows_uv.npz"
    if not all(os.path.exists(f) for f in (pop_path, wm_path, npz)):
        pytest.skip("teacher file, fit or released windows not on this machine")
    z = dict(np.load(wm_path, allow_pickle=False))
    d = np.load(npz)
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    rows = np.flatnonzero((subj == "P04") & (d["session"].astype(str) == "2"))[:40]
    pop = ps.PopBranch(pop_path)
    M = dict(mu=z["mu"], sd=z["sd"], A=z["A"], b=z["b"], drop=z["drop"].astype(np.int64))
    same = WindowMean(dict(z, prior=pop.ea_prior, k0=pop.ea_k0))
    own = WindowMean(z)
    w1 = w2 = 0.0
    for i in rows:
        x = np.asarray(d["X"][i], np.float64)
        pop.step_raw(x)
        q = ps.window_mean_posterior(x, ps._inv_sqrt(pop.ea_S / pop.ea_n), M)
        w1 = max(w1, float(np.abs(q - same.posterior(x)).max()))
        w2 = max(w2, float(np.abs(q - own.posterior(x)).max()))
    print("production posterior under the teacher's whitening vs WindowMean: same prior %.1e, the fit's float64 prior %.1e" % (w1, w2))
    assert w1 < 1e-9 and w2 < 1e-6
    assert float(z["k0"]) == pop.ea_k0 and list(z["drop"]) == wmf.frontal([str(c) for c in d["ch_names"]]) and len(z["drop"]) == 9


def test_fit_matches_the_study_fit_and_the_all_people_file():
    """track2/wm_fit.fit (what the builder calls) == track2/v30_slow_lib.wm_fit (the study's code) on the rows of a
    stranger fold, and on all released windows == artifacts/track2/v30-wm-all.npz. Mac only (the study library)."""
    npz = ROOT + "/data/track2/official/proteus_windows_uv.npz"
    if not (os.path.exists(npz) and os.path.exists(ROOT + "/artifacts/track2/v30-wm-all.npz")):
        pytest.skip("released windows or the all-people fit not on this machine")
    try:
        from track2 import v30_slow_lib as L
        from track2.insession_r11_lib import meta
    except (ImportError, OSError):
        pytest.skip("the study library does not import on this machine")
    X, ch = L.data()
    M = meta()
    fr = L.groups(ch)["frontal (Fp, AF, F)"]
    assert fr == wmf.frontal(ch)
    worst = {}
    for name, rows in (("all", np.arange(len(M["y"]))), ("LOSO-P03", np.flatnonzero(M["subject"] != "P03"))):
        a = wmf.fit(X, M["subject"], M["session"], M["run"], M["start"], M["y"], rows, None, 2.0, fr)
        b = L.wm_fit(rows, L.train_prior(rows), drop=fr)
        worst[name] = max(float(np.abs(a[k] - b[k]).max()) for k in ("prior", "mu", "sd", "A", "b"))
        assert worst[name] < 1e-10, worst
        if name == "all":
            z = np.load(ROOT + "/artifacts/track2/v30-wm-all.npz")
            worst["file"] = max(float(np.abs(a[k] - z[k]).max()) for k in ("prior", "mu", "sd", "A", "b"))
            assert worst["file"] < 1e-10 and list(z["drop"]) == fr and int(z["n_windows"]) == a["n_windows"] == 2655
    print("builder's fit against the study's fit and the committed file (largest absolute difference):", worst)


# ---------------------------------------------------------------- recorded streams: production against the replay engine

RECORDED = [("LOSO-P03", "shuffle", 1), ("LOSO-P10", "chrono", 0), ("LOSO-P06", "runshuffle", 2), ("S1k2", "shuffle", 0), ("S1k2", "chrono", 0)]


@pytest.mark.parametrize("fold,mode,seed", RECORDED)
def test_wm_matches_the_replay_on_recorded_streams(fold, mode, seed):
    """Recorded streams of the real fold packages: the production heads (v29k heads + wm, one pass, fed the raw windows'
    posteriors from the package's own function) == the study's replay engine fed the blend multiplied by
    track2/v30_slow_run.base_mul('B:WMn:0.15:g') with the neighbours, detector weight and gate of its recorded v29 pass.
    Strangers and recognised sessions; recording order, random permutation, runs shuffled. Mac only.
    As in the self-test of track2/insession_stream23.py the streams are replayed from surrogate vectors with the
    recordings' Gram matrices, and the population metric is a random one applied on both sides (the engine through
    `Galt`); neighbours, detector weight and gate do not depend on it."""
    try:
        from track2 import v30_slow_run as R
        from track2.insession_stream8 import XSPEC
        from track2.stack_v29_lib import engine, prep
        from track2.v30_base_lib import E1, kw29, load_comp
        from track2.v30_slow_lib import data as raw
        cs = load_comp(fold, mode, seed)
        ss, kw = prep(fold, mode, seed, emb=E1)
        mdls = R.wm_models(fold, cs)
    except (ImportError, FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"recorded streams are not on this machine: {e!r}")
    kw = kw29(kw)
    X, _ = raw()
    mdl, prior = mdls["WMn"], mdls["prior"]
    M = dict(mu=mdl["mu"], sd=mdl["sd"], A=mdl["A"], b=mdl["b"], drop=np.asarray(mdl["drop"], np.int64))
    HV, XV = ("O", "D", "A", "E", "Ok", "Dk"), ("osc", "sh", "slow")
    xh = [dict(view=k, lam=l, alpha=a) for k, (l, a, n) in XSPEC.items()]

    def surrogate(G):
        ev, U = np.linalg.eigh(G)
        return U * np.sqrt(np.maximum(ev, 0))

    worst, wq, gates, moved = 0.0, 0.0, [], 0.0
    rng = np.random.default_rng(0)
    for k in range(min(2, len(cs))):
        c, s = cs[k], ss[k]
        n = len(c["y"])
        assert (np.asarray(s["rows"]) == c["rows"]).all()
        Xs = X[c["rows"]]
        ref = WindowMean(dict(mdl, prior=prior))
        q_ref = np.array([ref.posterior(x) for x in Xs])
        q = np.array([ps.window_mean_posterior(np.asarray(x, np.float64), W, M) for x, W in zip(Xs, _ea_whiteners(Xs, prior, 2.0))])
        wq = max(wq, float(np.abs(q - q_ref).max()))
        p2 = R.base_mul("B:WMn:0.15:g", {"WMn": q_ref}, c)                      # the replay's own multiplied blend
        cs_, cd = np.sqrt(n / s["nS"]), np.sqrt(n / s["nD"])
        F = {v: surrogate(s["G"][v]) for v in HV + XV + ("S", "SR")}
        wm_, Ga = {}, {}
        for v in "ODE":
            Vm = np.linalg.qr(rng.normal(size=(n, 8)))[0]
            am = rng.uniform(0.3, 0.9, 8)
            wm_[v] = (Vm, am)
            Zm = F[v] - (F[v] @ Vm) * am @ Vm.T
            Ga[v] = Zm @ Zm.T
        e0 = engine(dict(s, Galt=Ga), **kw)[0]
        e = engine(dict(s, Galt=Ga, p=p2), **kw)[0]
        full = np.ones(n, bool)
        heads = [("O", None, dict(lam=0.1, alpha=0.375)), ("D", full, dict(part="diag", lam=0.3, alpha=0.15)),
                 ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off")),
                 ("Ok", None, dict(lam=0.1, alpha=0.375)), ("Dk", full, dict(part="diag", lam=0.3, alpha=0.15))]
        mine = RobustHeadsX({**HCFG, "xheads": xh}, heads, wmap={0: wm_["O"], 1: wm_["D"], 3: wm_["E"]}, rid=True, sched=sched_b(), wm=WM)
        T3 = s["teachers"]["t3"]
        o = np.array([mine.step({v: F[v][i] * (cd if v == "D" else 1.0) for v in HV}, F["S"][i] * cs_, s["p"][i], T3[i], s["gate"][i],
                                {v: F[v][i] for v in XV}, state2=F["SR"][i], wmq=q[i]) for i in range(n)])
        worst = max(worst, float(np.abs(o - e).max()))
        moved = max(moved, float(np.abs(e - e0).max()))
        assert np.abs(np.array(mine.Gt) - c["g"]).max() < 1e-12                 # the port's gate is the replay's recorded gate
        gates.append(float(c["g"].mean()))
    print(fold, mode, seed, "max |production - replay engine| %.1e, posterior %.1e, mean gate %s, the piece moves the output by up to %.3f" % (worst, wq, np.round(gates, 2), moved))
    assert wq < 1e-9 and worst < 1e-9
    assert (max(gates) > 0.5) == (fold == "S1k2")
    assert moved > 1e-3 or min(gates) == 1.0


# ---------------------------------------------------------------- whole model on the six-channel test bed

class FakePopW(FakePopX):
    """FakePopX with the causal alignment state of PopBranch.step_raw (ea_S, ea_n), which the window-mean model reads."""

    def __init__(self, prior, k0=2.0):
        self.ea_prior, self.ea_k0 = np.asarray(prior, np.float64), float(k0)
        self.reset_state()

    def reset_state(self):
        self.ea_S, self.ea_n = self.ea_k0 * self.ea_prior, self.ea_k0

    def step_raw(self, x):
        x = np.asarray(x, np.float64)
        xd = x - x.mean(-1, keepdims=True)
        self.ea_S = self.ea_S + xd @ xd.T / xd.shape[-1]
        self.ea_n += 1
        return super().step_raw(x)


@pytest.fixture(scope="module")
def bed(data):
    """v29k configuration + window-mean model on the six-channel data (builder's fit), synthetic encoder weights."""
    W = fitted(data, views=["le", "tsg", "erp", "le_car"], router_view="le_car", insession=V28_INS, rec=REC, sched=sched_b(), wm={"w": 0.15})
    W, A = _add_rid(W)
    cfg = json.loads(str(W["config_json"]))
    cfg["rid"] = {"nb": True, "part": True, "cs": 500.0}
    W["config_json"] = np.array(json.dumps(cfg))
    return W, A, wmf.train_prior(data[0], np.arange(len(data[0])))


def _model(bed, **kw):
    W, _, prior = bed
    m = _v29_model(W, **kw)
    m.pop = FakePopW(prior)
    m.reset_state()
    return m


def test_builder_fits_the_model(data, bed):
    W, _, prior = bed
    X, meta = data
    c = json.loads(str(W["config_json"]))
    assert c["wm"] == {"w": 0.15, "gate": True} and c["fit"]["wm_n_windows"] == len(X) and c["fit"]["wm_dropped"] == ["Fz"]
    assert W["wm_drop"].dtype == np.int64 and list(W["wm_drop"]) == [CH.index("Fz")]
    ref = wmf.fit(X, meta["subject"], meta["session"], meta["run"], meta["start"], meta["y"], np.arange(len(X)), prior, 2.0, [CH.index("Fz")])
    for k in ("mu", "sd", "A", "b"):
        assert np.array_equal(W[f"wm_{k}"], ref[k]), k
    assert W["wm_A"].shape == (3, len(CH))


@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("stream", ["recognised", "stranger"])
def test_wm_model_matches_reference(data, bed, monkeypatch, stream, order):
    """Whole model with wm on the v29k configuration: output == the replay's definition (reference above) fed with
    the model's own head views, blend, teacher, recorded recognition gate, second state vector, and
    WindowMean.posterior(window) under the teacher's whitening."""
    from track2 import insession_stream8 as ref8
    from track2 import insession_stream15 as ref15
    from track2 import insession_stream23 as ref23
    from track2 import runid_plain
    from track2.insession_stream14 import sr_vector
    W, A, prior = bed
    X = data[0][:60] if stream == "recognised" else _stranger()
    if order == "permuted":
        X = X[np.random.default_rng(3).permutation(len(X))]
    P_raw = run(_model(bed, insession=None, bal_step=0., rid=None, sched=None, wm=None), X)
    m = _model(bed)
    F, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        F.append({k: v.copy() for k, v in m._ins_feats.items()})
        Kn.append(m._known)
    assert not m._ins_fail and m.co.wm_w == 0.15 and len(m.co.raw_q) == len(X)
    assert (np.mean(m.co.Gt) > 0.5) == (stream == "recognised")
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    iu2 = np.triu_indices(2 * len(CH))
    dg2 = np.tile(iu2[0] == iu2[1], 3)
    wm = {"O": (W["wmap_V_0"], W["wmap_a_0"]), "D": (W["wmap_V_1"], W["wmap_a_1"]), "E": (W["wmap_V_3"], W["wmap_a_3"])}
    make = lambda: ref23.RobustHeadsV29(bal_step=0.05, wmap=ref15.two_view_wmap(wm), **ref23.RECOMMENDED_V29)
    monkeypatch.setattr(runid_plain, "IU", iu)
    pop = FakePopX()
    wref = WindowMean(dict(prior=prior, k0=2.0, drop=W["wm_drop"], mu=W["wm_mu"], sd=W["wm_sd"], A=W["wm_A"], b=W["wm_b"]))
    steps, Q = [], []
    for i in range(len(X)):
        f = {"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"], "Ok": F[i]["tsgk"][~dg], "Dk": F[i]["tsgk"][dg]}
        x = np.asarray(X[i], np.float64)
        st = ref8.state_vector_unscaled(x, W["state_ref_isqrt"], W["state_sd"])
        tp = pop.step_raw(x)["fused"]
        steps.append((f, st, P_raw[i], tp / tp.sum(), Kn[i], dict(pop.feats), sr_vector(st, runid_plain.rvec(x, A))))
        Q.append(wref.posterior(x))
    out, g, _ = reference(make, steps, np.array(Q))
    assert np.abs(np.array(m.co.raw_q) - np.array(Q)).max() < 1e-12
    assert np.abs(out - np.array(P_ins)).max() < 1e-8
    off = run(_model(bed, wm=None), X)
    if stream == "stranger":
        assert np.abs(off - np.array(P_ins)).max() > 1e-4            # the piece acts on an unrecognised stream


def test_wm_absent_or_null_is_v29k_bit_for_bit(data, bed):
    W, _, _ = bed
    X = _stranger()[:50]
    c0 = json.loads(str(W["config_json"]))
    W0 = {k: v for k, v in W.items() if not k.startswith("wm_")}
    c1 = {k: v for k, v in c0.items() if k != "wm"}
    c1["fit"] = {k: v for k, v in c0["fit"].items() if not k.startswith("wm_")}
    W0["config_json"] = np.array(json.dumps(c1))
    a = run(_model((W0, None, bed[2])), X)
    b = run(_model(bed, wm=None), X)
    c = run(_v29_model(W, wm=None), X)                                # the plain fake teacher (no whitening state)
    assert np.array_equal(a, b) and np.array_equal(a, c)
    assert not np.array_equal(a, run(_model(bed), X))
    ungated = run(_model(bed, wm={"w": 0.15, "gate": False}), data[0][:50])
    assert not np.array_equal(ungated, run(_model(bed), data[0][:50]))     # on a recognised stream the gate matters


OPENINGS = ["zeros", "constant", "repeated", "repeated30", "nan", "loud7", "loud9", "tiny"]


@pytest.mark.parametrize("opening", OPENINGS)
def test_wm_survives_degenerate_openings(data, bed, opening):
    """Flat, constant, repeated and non-finite openings, a window near and beyond 8x the stream's amplitude: finite
    outputs, the real windows are decoded, the same windows reach the heads as without the key, and a window the
    amplitude guard keeps out contributes no multiplier and does not enter the whitening."""
    X = _stranger()
    lead = {"zeros": np.zeros_like(X[:12]), "constant": np.full_like(X[:12], 7.0), "repeated": np.repeat(X[3:4], 12, axis=0),
            "repeated30": np.repeat(X[8:9], 30, axis=0), "nan": np.full_like(X[:12], np.nan), "loud7": X[:12], "loud9": X[:12],
            "tiny": X[:12] * 1e-6}[opening]
    S = np.concatenate([lead, X[:48]]).copy()
    if opening in ("loud7", "loud9"):
        S[40] *= 7.0 if opening == "loud7" else 9.0
    res = {}
    for name, kw in (("v30a", {}), ("v29k", dict(wm=None))):
        m = _model(bed, **kw)
        P = run(m, S)
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6), name
        assert len(set(P[len(lead):].argmax(1).tolist())) > 1, name
        res[name] = (m._ins_fail, m.co.t)
        if name == "v30a" and not m._ins_fail:
            assert len(m.co.raw_q) == m.co.t and m.pop.ea_n == m.pop.ea_k0 + m.co.t      # the whitening and the multiplier saw exactly the windows the heads saw
    assert res["v30a"] == res["v29k"], res
    if opening in ("repeated", "repeated30", "loud7", "loud9"):
        assert not res["v30a"][0]
    if opening == "loud9":
        assert res["v30a"][1] == len(S) - 1


def test_guarded_window_contributes_no_multiplier(data, bed):
    """The window the guard keeps out is answered by the package's blend alone (no multiplier) and enters neither the
    whitening nor the multiplier's balance history."""
    X = _stranger()[:50].copy()
    Xb = X.copy()
    Xb[30] = X[30] * 1000.
    base = run(_model(bed, insession=None, bal_step=0., rid=None, sched=None, wm=None), Xb)
    m = _model(bed)
    P = run(m, Xb)
    assert np.allclose(P[30], base[30] / base[30].sum(), atol=1e-12) and m.co.t == len(X) - 1 and len(m.co.raw_q) == len(X) - 1
    assert m.pop.ea_n == 2.0 + len(X) - 1 and not m._ins_fail
    assert not np.allclose(P[29], base[29] / base[29].sum(), atol=1e-6)      # its neighbours do get the multiplier and the heads


def test_wm_state_resets_between_streams(data, bed):
    A, B = data[0][:60], _stranger()
    alone = run(_model(bed, person=1), B)
    m = _model(bed, person=1)
    base = copy.deepcopy(m)
    run(m, A)
    assert len(m.co.raw_q) == len(A) and m.pop.ea_n == 2.0 + len(A) and "q" in m.co.qtime
    m.reset_state()
    assert m.co.raw_q == [] and m.co.qtime == {} and m.pop.ea_n == 2.0
    assert np.array_equal(run(m, B), alone)
    for _ in range(2):                                               # the worker: one deep copy of the loaded model per stream
        c = copy.deepcopy(base)
        c.reset_state()
        run(c, A[:20])
        c = copy.deepcopy(base)
        c.reset_state()
        assert np.array_equal(run(c, B), alone)


@pytest.mark.parametrize("fault", ["raises", "nan", "no whitening"])
def test_failure_in_the_window_mean_falls_back_to_the_package(data, bed, monkeypatch, fault):
    X = _stranger()[:40]
    calls = {"n": 0}
    real = ps.window_mean_posterior

    def flaky(x, W, M):
        calls["n"] += 1
        if calls["n"] == 15:
            if fault == "raises":
                raise np.linalg.LinAlgError("Eigenvalues did not converge")
            return np.full(3, np.nan)
        return real(x, W, M)

    base = run(_model(bed, insession=None, bal_step=0., rid=None, sched=None, wm=None), X)
    if fault == "no whitening":
        m = _v29_model(bed[0])                                       # a teacher object without the alignment state
        P = run(m, X)
        assert m._ins_fail and np.allclose(P, base / base.sum(1, keepdims=True), atol=1e-12)
        return
    monkeypatch.setattr(ps, "window_mean_posterior", flaky)
    m = _model(bed)
    P = run(m, X)
    assert np.isfinite(P).all() and m._ins_fail and calls["n"] == 15
    assert np.allclose(P[14:], base[14:] / base[14:].sum(1, keepdims=True), atol=1e-12)


def test_load_checks(data, bed):
    W, _, _ = bed
    with pytest.raises((KeyError, ValueError)):
        _v29_model({k: v for k, v in W.items() if not k.startswith("wm_")})
    with pytest.raises(ValueError):
        _v29_model(W, insession=None)
    bad = dict(W)
    bad["wm_A"] = W["wm_A"][:, :-1]
    with pytest.raises(ValueError):
        _v29_model(bad)


# ================================================================ piece 2: the REVE-feature head (configuration key "rvh")

RVH = {"lam": 0.3, "alpha": 0.15, "known": 1.0}
XH_R = XH + [dict(view="fR", lam=0.3, alpha=0.15, part=False, known=1.0)]


def _ref30(wm_map, wm=0.15, xspec=None):
    """track2/insession_stream30.RobustHeadsV30: the v29k heads + OPTIONAL_REVE_V30 (+ the window-mean multiplier)."""
    from track2 import insession_stream8 as ref8
    from track2 import insession_stream15 as ref15
    from track2 import insession_stream23 as ref23
    from track2 import insession_stream30 as ref30
    assert ref30.OPTIONAL_REVE_V30 == dict(xnopart=("fR",), xknown_v={"fR": 1.0}) and ref30.REVE_SPEC == {"fR": (0.3, 0.15, "")}
    kw = dict(ref23.RECOMMENDED_V29, xspec=dict(ref8.XSPEC if xspec is None else xspec, **ref30.REVE_SPEC), **ref30.OPTIONAL_REVE_V30)
    return ref30.RobustHeadsV30(bal_step=0.05, wmap=ref15.two_view_wmap(wm_map) if wm_map else None, wm=wm, **kw)


@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("gate", ["stranger", "mixed", "recognised"])
@pytest.mark.parametrize("variant", ["rvh", "rvh + wm"])
def test_rvh_heads_match_reference(variant, gate, order):
    """RobustHeadsX with the REVE-feature head (an x head with part False, known 1.0), with and without the window-mean
    multiplier == track2/insession_stream30.RobustHeadsV30 with OPTIONAL_REVE_V30 to 1e-9."""
    d = _synthetic(17)
    T, rng = d["T"], d["rng"]
    y = rng.integers(3, size=T)
    FR = rng.normal(size=(3, 400))[y] * 0.5 + rng.normal(size=(T, 400)) + rng.normal(size=(T // 25 + 1, 400))[np.arange(T) // 25] * 0.7
    G = {"stranger": np.zeros(T), "mixed": rng.uniform(0.3, 1.0, size=T), "recognised": np.ones(T)}[gate]
    Q = rng.dirichlet(np.ones(3) * 3, size=T)
    o = np.arange(T) if order == "chrono" else np.random.default_rng(5).permutation(T)
    wm_on = variant == "rvh + wm"
    wmap = {0: d["wm"]["O"], 1: d["wm"]["D"], 3: d["wm"]["E"], 4: d["wm"]["O"], 5: d["wm"]["D"]}
    mine = RobustHeadsX({**HCFG, "xheads": XH_R}, HEADS, wmap=wmap, rid=True, sched=sched_b(), wm=WM if wm_on else None)
    ref = _ref30(d["wm"], wm=0.15 if wm_on else None)
    assert mine.xnopart == {3} and mine.xkn == [0.5, 0.5, 0.5, 1.0]
    a, b = [], []
    for i in o:
        xf = dict(d["XF"][i], fR=FR[i])
        a.append(mine.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], xf, state2=d["S2"][i], wmq=Q[i] if wm_on else None))
        b.append(ref.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], dict(xf), state2=d["S2"][i], q_wm=Q[i] if wm_on else None))
    a, b = np.array(a), np.array(b)
    assert np.isfinite(a).all() and np.abs(a - b).max() < 1e-9
    plain = RobustHeadsX(HCFG, HEADS, wmap=wmap, rid=True, sched=sched_b(), wm=WM if wm_on else None)
    c = np.array([plain.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], d["XF"][i], state2=d["S2"][i], wmq=Q[i] if wm_on else None) for i in o])
    if gate == "recognised":
        assert np.array_equal(a, c)            # gate fully open: the head is out of the product and of the teaching path, bit for bit
    else:
        assert np.abs(a - c).max() > 1e-4      # the head acts


def test_x_head_switches_default_to_the_v29k_heads_bit_for_bit():
    d = _synthetic(3, T=50)
    args = [(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], 0.4, d["XF"][i]) for i in range(d["T"])]
    a = RobustHeadsX(HCFG, HEADS, rid=True, sched=sched_b())
    b = RobustHeadsX({**HCFG, "xheads": [dict(h, part=True, known=0.5) for h in XH]}, HEADS, rid=True, sched=sched_b())
    A = np.array([a.step(*x, state2=d["S2"][i]) for i, x in enumerate(args)])
    Bv = np.array([b.step(*x, state2=d["S2"][i]) for i, x in enumerate(args)])
    assert a.xnopart == set() and a.xkn == [0.5, 0.5, 0.5] and np.array_equal(A, Bv)


@pytest.mark.parametrize("fold,mode,seed", [("LOSO-P03", "shuffle", 1), ("LOSO-P09", "chrono", 0), ("S1k2", "shuffle", 0), ("S1k2", "chrono", 0), ("LOSO-P10", "runshuffle", 2)])
def test_rvh_matches_reference_and_replay_on_recorded_streams(fold, mode, seed):
    """Recorded streams of the real fold packages, the recorded REVE read-out inputs' Gram matrix as the new view:
    production heads (v29k + wm + REVE head) == RobustHeadsV30 (wm 0.15 + OPTIONAL_REVE_V30) to 1e-9, and == the
    stack test's replay engine, arm 'R' with the window-mean multiplier (the pair of reports/track2/stack-v30.md).
    Mac only."""
    try:
        from track2 import insession_stream30 as ref30
        from track2 import stack_v30_lib as V
        from track2.insession_stream8 import XSPEC
        from track2.insession_stream23 import SCHED_B
        ss, kw = V.prep30(fold, mode, seed)
        comps = {a: V.load_comp(a, fold, mode, seed) for a in ("E0", "R")}
        QS = V.wm_q(fold, comps["E0"])
    except (ImportError, FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"recorded streams are not on this machine: {e!r}")
    HV, XV = ("O", "D", "A", "E", "Ok", "Dk"), ("osc", "sh", "slow", "fR")
    xs0 = {k: (l, a, "") for k, (l, a, n) in XSPEC.items()}
    xh = [dict(view=k, lam=l, alpha=a) for k, (l, a, n) in XSPEC.items()] + [dict(view="fR", lam=0.3, alpha=0.15, part=False, known=1.0)]
    rng = np.random.default_rng(0)

    def surrogate(G):
        ev, U = np.linalg.eigh(G)
        return U * np.sqrt(np.maximum(ev, 0))

    w_ref = w_eng = 0.0
    gates = []
    for j in range(min(2, len(ss))):
        s = ss[j]
        n = len(s["p"])
        cs_, cd = np.sqrt(n / s["nS"]), np.sqrt(n / s["nD"])
        F = {v: surrogate(s["G"][v]) for v in HV + XV + ("S", "SR")}
        wm_, Ga = {}, {}
        for v in "ODE":
            Vm = np.linalg.qr(rng.normal(size=(n, 8)))[0]
            am = rng.uniform(0.3, 0.9, 8)
            wm_[v] = (Vm, am)
            Zm = F[v] - (F[v] @ Vm) * am @ Vm.T
            Ga[v] = Zm @ Zm.T
        full = np.ones(n, bool)
        heads = [("O", None, dict(lam=0.1, alpha=0.375)), ("D", full, dict(part="diag", lam=0.3, alpha=0.15)),
                 ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off")),
                 ("Ok", None, dict(lam=0.1, alpha=0.375)), ("Dk", full, dict(part="diag", lam=0.3, alpha=0.15))]
        mine = RobustHeadsX({**HCFG, "xheads": xh}, heads, wmap={0: wm_["O"], 1: wm_["D"], 3: wm_["E"]}, rid=True, sched=sched_b(), wm=WM)
        from track2 import insession_stream23 as ref23
        ref = ref30.RobustHeadsV30(bal_step=0.05, wmap=wm_, wm=0.15, **dict(ref23.RECOMMENDED_V29, xspec=dict(xs0, **ref30.REVE_SPEC)), **ref30.OPTIONAL_REVE_V30)
        T3 = s["teachers"]["t3"]
        a, b = [], []
        for i in range(n):
            st = ({v: F[v][i] * (cd if v == "D" else 1.0) for v in HV}, F["S"][i] * cs_, s["p"][i], T3[i], s["gate"][i], {v: F[v][i] for v in XV})
            a.append(mine.step(*st, state2=F["SR"][i], wmq=QS[j][i]))
            b.append(ref.step(*st, state2=F["SR"][i], q_wm=QS[j][i]))
        a, b = np.array(a), np.array(b)
        c = comps["R"][j]
        e = V.engine(dict(s, Galt=Ga, p=V.wm_base(c, QS[j], 0.15)), **dict(V.arm_kw("R", kw), sched=dict(SCHED_B, tmul=np.full(n, 1.0))))[0]
        w_ref, w_eng = max(w_ref, float(np.abs(a - b).max())), max(w_eng, float(np.abs(a - e).max()))
        gates.append(round(float(np.mean(mine.Gt)), 2))
    print(fold, mode, seed, "max |production - RobustHeadsV30| %.1e, |production - replay engine (arm R + window mean)| %.1e, mean gate %s" % (w_ref, w_eng, gates))
    assert w_ref < 1e-9 and w_eng < 1e-9


class FakeReve:
    """Stands in for the general REVE branch object the model resets and shares (its encoder is not used by FakeQR)."""

    def __init__(self):
        self.obj = self

    def reset_state(self):
        pass


def _fake_rfeat(x):
    x = np.asarray(x, np.float64)
    return np.concatenate([np.log(x.reshape(len(x), 12, 40).var(-1) + 1e-3).ravel(), x.reshape(len(x), 6, 80).mean(-1).ravel() * 0.2])


def _model_b(bed, person=0, rfeat=True, **kw):
    """v29k + wm + REVE-feature head on the test bed: fake person-conditioned networks with a REVE member whose
    step_reve keeps the window's read-out inputs when asked, as PCond2Branch.step_reve does."""
    from test_track2_v29 import FakeQ

    class FakeQR(FakeQ):
        keys = ("S", "F", "R")
        keep_rfeat, rfeat = False, None

        def step_reve(self, bf16=False):
            if self.keep_rfeat and rfeat:
                self.rfeat = _fake_rfeat(self.raw)
            v = np.abs(self.raw[3:6]).mean(1) + 0.2
            return v / v.sum()

    W, _, prior = bed
    on = kw.pop("rvh", RVH)
    m = _v29_model(W, person=person, **kw)
    m.pop = FakePopW(prior)
    m.pcond2 = FakeQR(m.S, person)
    m.reve = FakeReve()
    m.cfg.update(reve_w=0.25)
    if on:
        m.cfg["rvh"] = dict(on)
        m.rvh = dict(lam=on["lam"], alpha=on["alpha"], known=on["known"])
        m.pcond2.keep_rfeat = True
    m.reset_state()
    return m


@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("stream", ["recognised", "stranger"])
def test_rvh_model_matches_reference(data, bed, monkeypatch, stream, order):
    """Whole model with wm + rvh: output == RobustHeadsV30 (wm 0.15, OPTIONAL_REVE_V30) fed with the model's own head
    views, blend, teacher and its features, the REVE read-out inputs of each window, recognition gate, second state
    vector and WindowMean.posterior."""
    from track2 import insession_stream8 as ref8
    from track2 import runid_plain
    from track2.insession_stream14 import sr_vector
    W, A, prior = bed
    X = data[0][:60] if stream == "recognised" else _stranger()
    if order == "permuted":
        X = X[np.random.default_rng(3).permutation(len(X))]
    P_raw = run(_model_b(bed, insession=None, bal_step=0., rid=None, sched=None, wm=None, rvh=None), X)
    m = _model_b(bed)
    F, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        F.append({k: v.copy() for k, v in m._ins_feats.items()})
        Kn.append(m._known)
    assert not m._ins_fail and len(m.co.xspec) == 4 and m.co.xspec[3][0] == "fR" and m.co.Zx[3].shape[1] == _fake_rfeat(X[0]).size
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    iu2 = np.triu_indices(2 * len(CH))
    dg2 = np.tile(iu2[0] == iu2[1], 3)
    wm = {"O": (W["wmap_V_0"], W["wmap_a_0"]), "D": (W["wmap_V_1"], W["wmap_a_1"]), "E": (W["wmap_V_3"], W["wmap_a_3"])}
    ref = _ref30(wm)
    monkeypatch.setattr(runid_plain, "IU", iu)
    pop = FakePopX()
    wref = WindowMean(dict(prior=prior, k0=2.0, drop=W["wm_drop"], mu=W["wm_mu"], sd=W["wm_sd"], A=W["wm_A"], b=W["wm_b"]))
    out = np.empty_like(P_raw)
    for i in range(len(X)):
        f = {"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"], "Ok": F[i]["tsgk"][~dg], "Dk": F[i]["tsgk"][dg]}
        x = np.asarray(X[i], np.float64)
        st = ref8.state_vector_unscaled(x, W["state_ref_isqrt"], W["state_sd"])
        tp = pop.step_raw(x)["fused"]
        out[i] = ref.step(f, st, P_raw[i], tp / tp.sum(), Kn[i], dict(pop.feats, fR=_fake_rfeat(x)), state2=sr_vector(st, runid_plain.rvec(x, A)), q_wm=wref.posterior(x))
    assert np.abs(out - np.array(P_ins)).max() < 1e-8
    assert np.abs(run(_model_b(bed, rvh=None), X) - np.array(P_ins)).max() > 1e-5        # the head acts


def test_rvh_absent_or_null_is_unchanged_bit_for_bit(data, bed):
    X = _stranger()[:50]
    a = run(_model_b(bed, rvh=None), X)
    m = _model_b(bed, rvh=None)
    m.pcond2.keep_rfeat = True                                   # features kept but no key: nothing reads them
    assert np.array_equal(a, run(m, X)) and len(m.co.xspec) == 3
    assert not np.array_equal(a, run(_model_b(bed), X))


@pytest.mark.parametrize("opening", OPENINGS)
def test_rvh_survives_degenerate_openings(data, bed, opening):
    X = _stranger()
    lead = {"zeros": np.zeros_like(X[:12]), "constant": np.full_like(X[:12], 7.0), "repeated": np.repeat(X[3:4], 12, axis=0),
            "repeated30": np.repeat(X[8:9], 30, axis=0), "nan": np.full_like(X[:12], np.nan), "loud7": X[:12], "loud9": X[:12],
            "tiny": X[:12] * 1e-6}[opening]
    S = np.concatenate([lead, X[:48]]).copy()
    if opening in ("loud7", "loud9"):
        S[40] *= 7.0 if opening == "loud7" else 9.0
    res = {}
    for name, kw in (("v30b", {}), ("v30a", dict(rvh=None))):
        m = _model_b(bed, **kw)
        P = run(m, S)
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6), name
        assert len(set(P[len(lead):].argmax(1).tolist())) > 1, name
        res[name] = (m._ins_fail, m.co.t)
    assert res["v30b"] == res["v30a"], res
    if opening in ("repeated", "repeated30", "loud7", "loud9"):
        assert not res["v30b"][0]
    if opening == "loud9":
        assert res["v30b"][1] == len(S) - 1                       # the guarded window never reached the new head either


def test_rvh_state_resets_between_streams(data, bed):
    A, B = data[0][:60], _stranger()
    alone = run(_model_b(bed, person=1), B)
    m = _model_b(bed, person=1)
    base = copy.deepcopy(m)
    run(m, A)
    assert m.co.Zx[3] is not None and m.pcond2.rfeat is not None
    m.reset_state()
    assert m.co.Zx[3] is None and m.co.t == 0
    assert np.array_equal(run(m, B), alone)
    c = copy.deepcopy(base)
    c.reset_state()
    run(c, A[:20])
    c = copy.deepcopy(base)
    c.reset_state()
    assert np.array_equal(run(c, B), alone)


@pytest.mark.parametrize("fault", ["missing", "nan"])
def test_missing_reve_features_fall_back_to_the_package(data, bed, fault):
    """If the REVE network's read-out inputs are not there for a window (the branch did not run) or not finite, the
    in-session step falls back to the package's blend for the rest of the stream; a stale feature of an earlier window
    is never used."""
    X = _stranger()[:30]
    base = run(_model_b(bed, insession=None, bal_step=0., rid=None, sched=None, wm=None, rvh=None), X)
    m = _model_b(bed)
    P1 = run(m, X[:10])
    assert not m._ins_fail and m.pcond2.rfeat is not None
    real = type(m.pcond2).step_reve
    if fault == "missing":
        type(m.pcond2).step_reve = lambda self, bf16=False: (lambda v: v / v.sum())(np.abs(self.raw[3:6]).mean(1) + 0.2)     # runs, keeps nothing
    else:
        def bad(self, bf16=False):
            out = real(self, bf16)
            self.rfeat = np.full_like(self.rfeat, np.nan)
            return out
        type(m.pcond2).step_reve = bad
    P2 = run(m, X[10:])
    assert m._ins_fail and np.allclose(P2, base[10:] / base[10:].sum(1, keepdims=True), atol=1e-12)


def test_rvh_load_checks(data, bed):
    W, _, _ = bed
    with pytest.raises(ValueError):
        _v29_model(W, rvh=RVH)                                    # no person-conditioned REVE network in this package


def test_rvh_feature_is_the_recorded_point_of_the_real_network():
    """The real person-conditioned REVE network of the shipped v29k package (CPU, three windows): what step_reve keeps
    is exactly what the round-11 recordings took (the input of PCond2Branch._heads for 'R', crop mean, flattened over
    seeds), 7,872 numbers, from the one pass the branch makes; and the head holds it. Mac only (needs the package)."""
    pkg, npz = ROOT + "/artifacts/track2/pnpl-proteus-gated-v29k", ROOT + "/data/track2/official/proteus_windows_uv.npz"
    if not (os.path.exists(pkg + "/pcond.pt") and os.path.exists(npz)):
        pytest.skip("the shipped package or the released windows are not on this machine")
    os.environ["PNPL_BUDGET_OFF"] = "1"
    d = np.load(npz)
    with np.load(pkg + "/weights.npz", allow_pickle=False) as w:
        Wt = {k: w[k] for k in w.files}
    meta = dict(sfreq=120., n_classes=3, device="cpu", ch_names=[str(c) for c in d["ch_names"]], n_chans=41, n_times=480, submission_dir=pkg)
    try:
        m = ps.StreamModel(Wt, meta, overrides={"rvh": RVH})
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"pretrained REVE weights not on this machine: {e!r}")
    seen, calls = [], {"n": 0}
    o_heads, o_reve = ps.PCond2Branch._heads, ps.PCond2Branch.step_reve

    def q_heads(self, k, f, f_id=None):
        if k == "R":
            seen.append(f.float().mean(0).reshape(-1).double().cpu().numpy())      # track2/insession_r11_dump_modal.py
        return o_heads(self, k, f, f_id)

    def count(self, bf16=False):
        calls["n"] += 1
        return o_reve(self, bf16)
    ps.PCond2Branch._heads, ps.PCond2Branch.step_reve = q_heads, count
    try:
        rows = np.flatnonzero(np.char.endswith(d["subject"], "P07"))[:3]
        for i in rows:
            p = m.decision(d["X"][i:i + 1])[0]
            assert np.isfinite(p).all() and not m._ins_fail
            assert np.array_equal(m.pcond2.rfeat, seen[-1]) and m.pcond2.rfeat.shape == (7872,)
        assert calls["n"] == len(rows) and len(seen) == len(rows)                  # one REVE pass per window, as without the key
        assert m.co.xspec[3][0] == "fR" and m.co.Zx[3].shape[1] == 7872 and np.array_equal(m.co.Zx[3][2], seen[-1])
    finally:
        ps.PCond2Branch._heads, ps.PCond2Branch.step_reve = o_heads, o_reve
