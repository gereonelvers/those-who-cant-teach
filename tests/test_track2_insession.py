"""Opt-in label-free in-session head of the PROTEUS stream model (config "insession")."""

import json

import numpy as np
import pytest

from track2 import proteus_package as pk
from track2.deep_common import balance
from track2 import insession_stream2 as ref2
from track2 import insession_stream3 as ref3
from track2.insession_stream import InSessionHead as RefHead
from track2.proteus_submission import StreamModel

CH = ["C3", "C4", "Cz", "Pz", "Fz", "Oz"]
INS = dict(view="tsg", lam=0.1, gamma=4.0, beta=3.0, min_n=12, alpha=0.75, t_full=90.0, sinkhorn=8)
INS2 = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8,
            heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.15)])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X, meta = [], {k: [] for k in ("subject", "session", "run", "start", "y")}
    for p in ("P01", "P02", "P03"):
        mix = np.eye(len(CH)) + 0.3 * rng.normal(size=(len(CH), len(CH)))
        for j in range(60):
            y = int(rng.integers(3))
            x = rng.normal(size=(len(CH), 480))
            x[y] += np.sin(2 * np.pi * (8 + 4 * y) * np.arange(480) / 120)
            X.append(mix @ x)
            for k, v in zip(meta, (p, "1", str(1 + j // 30), float(j), y)):
                meta[k].append(v)
    meta = {k: np.array(v) for k, v in meta.items()}
    meta["y"] = meta["y"].astype(int)
    return np.array(X, np.float32), meta


def fitted(data, **cfg):
    X, meta = data
    base = dict(views=["le", "tsg"], router_view="le", w_max=0.5, C_router=0.01, deep_w=0.)
    return pk.fit(X, meta, np.arange(len(X)), 120., CH, {**base, **cfg}, log=lambda *a: None)


def model(W, cfg_update=None):
    W = dict(W)
    if cfg_update:
        cfg = json.loads(str(W["config_json"]))
        cfg.update(cfg_update)
        W["config_json"] = np.array(json.dumps(cfg))
    m = StreamModel(W, dict(sfreq=120., n_chans=len(CH), n_times=480, n_classes=3, device="cpu"))
    m.reset_state()
    return m


def run(m, X):
    return np.array([m.decision(X[i:i + 1])[0] for i in range(len(X))])


def test_absent_and_none_are_bit_identical(data):
    X, _ = data
    W = fitted(data)
    assert "insession" not in json.loads(str(W["config_json"]))
    P0 = run(model(W), X)
    P1 = run(model(W, {"insession": None}), X)
    assert np.array_equal(P0, P1)


def test_matches_reference_head(data):
    """Package output with the head == deployed balancing of p_raw * H^ex, with H from the reference
    implementation fed the package's own balanced posteriors and the standardised centred tsg view."""
    X, _ = data
    X = X[:60]                                   # one stream
    W = fitted(data)
    step = json.loads(str(W["config_json"]))["bal_step"]
    P_bal = run(model(W), X)                     # package output without the head
    P_raw = run(model(W, {"bal_step": 0.}), X)   # blended output before balancing
    m = model(W, {"insession": INS})
    Z, P_ins = [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        Z.append(m._ins_z.copy())
    P_ins = np.array(P_ins)
    seg = np.zeros(len(X), int)
    assert np.allclose(balance(P_raw, seg, step), P_bal, atol=1e-12)
    ref, mix = RefHead(), np.empty_like(P_raw)
    for i in range(len(X)):
        H, ex = ref.step(Z[i], P_bal[i])
        mix[i] = P_raw[i] * np.maximum(H, 1e-9) ** ex
    mix /= mix.sum(1, keepdims=True)
    assert np.allclose(balance(mix, seg, step), P_ins, atol=1e-10)
    assert not np.allclose(P_ins, P_bal)         # the head does something after min_n windows
    assert np.allclose(P_ins[:INS["min_n"]], P_bal[:INS["min_n"]], atol=1e-12)   # uniform head before that


def test_state_resets_per_stream(data):
    X, _ = data
    W = fitted(data)
    m = model(W, {"insession": INS})
    a = run(m, X[:40])
    m.reset_state()
    b = run(m, X[:40])
    assert np.array_equal(a, b)


def test_two_heads_match_reference(data, monkeypatch):
    """cfg "heads" (off-diagonal x diagonal blocks) == track2/insession_stream2.InSessionHead2."""
    X, _ = data
    X = X[:60]
    W = fitted(data)
    step = json.loads(str(W["config_json"]))["bal_step"]
    P_bal = run(model(W), X)
    P_raw = run(model(W, {"bal_step": 0.}), X)
    m = model(W, {"insession": INS2})
    Z, P_ins = [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        Z.append(m._ins_z.copy())
    iu = np.triu_indices(len(CH))
    monkeypatch.setattr(ref2, "_DG", np.tile(iu[0] == iu[1], 7))
    ref, mix = ref2.InSessionHead2(), np.empty_like(P_raw)
    for i in range(len(X)):
        mix[i] = ref.step(Z[i], P_raw[i], P_bal[i])
    assert np.allclose(balance(mix, np.zeros(len(X), int), step), np.array(P_ins), atol=1e-10)


class FakePop:
    """Stands in for PopBranch: deterministic pseudo-probabilities from the raw window."""

    def reset_state(self):
        pass

    def step_raw(self, x):
        v = np.array([np.abs(x[0]).mean(), np.abs(x[1]).mean(), np.abs(x[2]).mean()]) + 0.1
        return {"fused": v / v.sum()}


def test_gated_teacher_matches_reference(data, monkeypatch):
    """cfg insession.teacher = "pop": teacher = (1 - k) * balanced pop + k * package posterior with k the
    recognition gate, exponents scaled by (1 - known_shrink * k); checked against insession_stream2."""
    X, _ = data
    X = X[:60]
    W = fitted(data)
    step = json.loads(str(W["config_json"]))["bal_step"]
    P_bal = run(model(W), X)
    P_raw = run(model(W, {"bal_step": 0.}), X)
    ins = dict(INS2, teacher="pop", known_shrink=0.5)
    m = model(W, {"insession": ins})
    m.pop = FakePop()
    Z, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        Z.append(m._ins_z.copy())
        Kn.append(m._known)
    Kn = np.array(Kn)
    assert Kn.min() >= 0. and Kn.max() <= 1. and Kn.max() > 0.2          # the toy router does recognise people
    Tp = np.array([FakePop().step_raw(np.asarray(x, np.float64))["fused"] for x in X])
    Tb = balance(Tp, np.zeros(len(X), int), step)
    Tb /= Tb.sum(1, keepdims=True)
    teacher = (1 - Kn)[:, None] * Tb + Kn[:, None] * P_bal
    iu = np.triu_indices(len(CH))
    monkeypatch.setattr(ref2, "_DG", np.tile(iu[0] == iu[1], 7))
    ref, mix = ref2.InSessionHead2(), np.empty_like(P_raw)
    for i in range(len(X)):
        monkeypatch.setattr(ref2, "ALPHA", {"O": 0.75 * (1 - 0.5 * Kn[i]), "D": 0.15 * (1 - 0.5 * Kn[i])})
        mix[i] = ref.step(Z[i], P_raw[i], teacher[i])
    assert np.allclose(balance(mix, np.zeros(len(X), int), step), np.array(P_ins), atol=1e-10)


def test_co_taught_heads_match_reference(data, monkeypatch):
    """cfg insession.co: package output == track2/insession_stream3.CoTaughtHeads fed the same quantities."""
    X, _ = data
    X = X[:60]
    W = fitted(data)
    step = json.loads(str(W["config_json"]))["bal_step"]
    P_bal = run(model(W), X)
    P_raw = run(model(W, {"bal_step": 0.}), X)
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, known_shrink=0.75,
               gate_lo=0.3, gate_width=0.4, heads=[dict(part="offdiag", lam=0.1, alpha=1.0), dict(part="diag", lam=0.3, alpha=0.3)])
    m = model(W, {"insession": ins})
    m.pop = FakePop()
    Z, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        Z.append(m._ins_z.copy())
        Kn.append(m._known)
    Tp = np.array([FakePop().step_raw(np.asarray(x, np.float64))["fused"] for x in X])
    Tb = balance(Tp, np.zeros(len(X), int), step)
    Tb /= Tb.sum(1, keepdims=True)
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    monkeypatch.setattr(ref3, "SHRINK", 0.75)
    ref, mix = ref3.CoTaughtHeads({"O": (0.1, 1.0), "D": (0.3, 0.3)}), np.empty_like(P_raw)
    for i in range(len(X)):
        mix[i] = ref.step({"O": Z[i][~dg], "D": Z[i][dg]}, P_raw[i], P_bal[i], Tb[i], Kn[i])
    assert np.allclose(balance(mix, np.zeros(len(X), int), step), np.array(P_ins), atol=1e-10)


def test_four_heads_strangers_only_match_reference(data, monkeypatch):
    """Heads with their own view ("aug", "erp") and "known": "off" == track2/insession_stream5_var.Heads."""
    from track2 import insession_stream5_var as ref5
    X, _ = data
    X = X[:60]
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, known_shrink=0.75,
               gate_lo=0.3, gate_width=0.4,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3),
                      dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
                      dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off")])
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    assert "aug_ref_isqrt" in W
    step = json.loads(str(W["config_json"]))["bal_step"]
    P_bal = run(model(W, {"insession": None}), X)
    P_raw = run(model(W, {"insession": None, "bal_step": 0.}), X)
    m = model(W, {"insession": ins})
    m.pop = FakePop()
    F, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        F.append({k: v.copy() for k, v in m._ins_feats.items()})
        Kn.append(m._known)
    Tp = np.array([FakePop().step_raw(np.asarray(x, np.float64))["fused"] for x in X])
    Tb = balance(Tp, np.zeros(len(X), int), step)
    Tb /= Tb.sum(1, keepdims=True)
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    iu2 = np.triu_indices(2 * len(CH))
    dg2 = np.tile(iu2[0] == iu2[1], 3)
    ref = ref5.Heads({"O": (0.1, 0.75, 0.75), "D": (0.3, 0.3, 0.75), "A": (0.3, 0.3, 1.0), "E": (1.0, 0.15, 1.0)})
    mix = np.empty_like(P_raw)
    for i in range(len(X)):
        f = {"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"]}
        mix[i] = ref.step(f, P_raw[i], P_bal[i], Tb[i], Kn[i])
    assert np.allclose(balance(mix, np.zeros(len(X), int), step), np.array(P_ins), atol=1e-10)


@pytest.mark.parametrize("auto", [False, True])
def test_robust_heads_match_reference(data, auto):
    """cfg insession.robust (state-local balancing, un-centred views) == track2/insession_stream4.RobustHeads;
    with "auto" (order detector and soft switch) == RobustHeadsAuto."""
    from track2 import insession_stream4 as ref4
    X, _ = data
    X = X[:60]
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.3, gate_width=0.4, state_k=10, auto=auto, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3),
                      dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
                      dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off")])
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    assert "state_ref_isqrt" in W and "aug_ref_isqrt" in W
    P_raw = run(model(W, {"insession": None, "bal_step": 0.}), X)
    m = model(W, {"insession": ins})
    m.pop = FakePop()
    F, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        F.append({k: v.copy() for k, v in m._ins_feats.items()})
        Kn.append(m._known)
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    iu2 = np.triu_indices(2 * len(CH))
    dg2 = np.tile(iu2[0] == iu2[1], 3)
    spec = {"O": (0.1, 0.75, 0.75), "D": (0.3, 0.3, 0.75), "A": (0.3, 0.3, 1.0), "E": (1.0, 0.15, 1.0)}
    ref = ref4.RobustHeadsAuto(spec, bal_step=0.05) if auto else ref4.RobustHeads(spec)
    out = np.empty_like(P_raw)
    for i in range(len(X)):
        f = {"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"]}
        st = ref4.state_vector(np.asarray(X[i], np.float64), W["state_ref_isqrt"], W["state_sd"])
        tp = FakePop().step_raw(np.asarray(X[i], np.float64))["fused"]
        out[i] = ref.step(f, st, P_raw[i], tp / tp.sum(), Kn[i])
    assert np.allclose(out, np.array(P_ins), atol=1e-9)


@pytest.mark.parametrize("opening", ["zeros", "constant", "repeated", "nan"])
def test_robust_heads_survive_a_flat_opening(data, opening):
    """A stream that opens with identical windows (flat, constant, repeated or non-finite input) must not poison
    the rest of the stream: every output stays finite, and the real windows that follow are still decoded."""
    X, _ = data
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.3, gate_width=0.4, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3),
                      dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
                      dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off")])
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    lead = {"zeros": np.zeros_like(X[:15]), "constant": np.full_like(X[:15], 7.0),
            "repeated": np.repeat(X[:1], 15, axis=0), "nan": np.full_like(X[:15], np.nan)}[opening]
    S = np.concatenate([lead, X[:60]])
    m = model(W, {"insession": ins})
    m.pop = FakePop()
    P = run(m, S)
    assert np.isfinite(P).all()
    assert np.allclose(P.sum(1), 1.0, atol=1e-6)
    assert len(set(P[15:].argmax(1).tolist())) > 1


class FakePopX(FakePop):
    """FakePop that also exposes head inputs (PopBranch.feats), as deterministic functions of the raw window."""

    def step_raw(self, x):
        x = np.asarray(x, np.float64)
        C = len(x)
        self.feats = dict(osc=np.log(x.reshape(C, 8, 60).var(-1) + 1e-3).ravel(),
                          sh=np.log((x.reshape(C, 6, 80) ** 2).mean(-1) + 1e-3).ravel(),
                          slow=x.reshape(C, 12, 40).mean(-1).ravel())
        return super().step_raw(x)


@pytest.mark.parametrize("variant", ["plain", "xheads", "retro", "recommended"])
def test_robust_heads_x_match_reference(data, variant):
    """cfg insession.xheads / retro / state_unscaled (RobustHeadsX) == track2/insession_stream8.RobustHeadsX;
    "plain" (retro only switched on through an empty x list) must equal the v22 heads' reference."""
    from track2 import insession_stream4 as ref4
    from track2 import insession_stream8 as ref8
    X, _ = data
    X = X[:60]
    xh = [dict(view="osc", lam=0.3, alpha=0.3, norm="cz"), dict(view="sh", lam=0.3, alpha=0.15),
          dict(view="slow", lam=0.3, alpha=0.15, norm="cz")]
    opt = {"plain": dict(xheads=[], retro="gated", z0=-2e9, z1=-1e9),    # detector weight 1 -> arrival targets kept
           "xheads": dict(xheads=xh), "retro": dict(retro="gated"),
           "recommended": dict(xheads=xh, retro="gated", state_unscaled=True)}[variant]
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.3, gate_width=0.4, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3),
                      dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
                      dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off")])
    ins.update(opt)
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    P_raw = run(model(W, {"insession": None, "bal_step": 0.}), X)
    m = model(W, {"insession": ins})
    m.pop = FakePopX()
    assert type(m.co).__name__ == "RobustHeadsX"
    F, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        F.append({k: v.copy() for k, v in m._ins_feats.items()})
        Kn.append(m._known)
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    iu2 = np.triu_indices(2 * len(CH))
    dg2 = np.tile(iu2[0] == iu2[1], 3)
    spec = {"O": (0.1, 0.75, 0.75), "D": (0.3, 0.3, 0.75), "A": (0.3, 0.3, 1.0), "E": (1.0, 0.15, 1.0)}
    ref = ref8.RobustHeadsX(spec, xspec=ref8.XSPEC if opt.get("xheads") else None, bal_step=0.05,
                            retro=opt.get("retro", False), z0=opt.get("z0", 2.0), z1=opt.get("z1", 4.0))
    pop = FakePopX()
    out = np.empty_like(P_raw)
    for i in range(len(X)):
        f = {"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"]}
        x = np.asarray(X[i], np.float64)
        st = (ref8.state_vector_unscaled if opt.get("state_unscaled") else ref4.state_vector)(x, W["state_ref_isqrt"], W["state_sd"])
        tp = pop.step_raw(x)["fused"]
        out[i] = ref.step(f, st, P_raw[i], tp / tp.sum(), Kn[i], pop.feats if opt.get("xheads") else None)
    assert np.allclose(out, np.array(P_ins), atol=1e-9)
    if variant == "plain":
        ref_a = ref4.RobustHeadsAuto(spec, bal_step=0.05, z0=-2e9, z1=-1e9)
        out_a = np.array([ref_a.step({"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"]},
                                     ref4.state_vector(np.asarray(X[i], np.float64), W["state_ref_isqrt"], W["state_sd"]),
                                     P_raw[i], (lambda v: v / v.sum())(FakePop().step_raw(np.asarray(X[i], np.float64))["fused"]), Kn[i])
                          for i in range(len(X))])
        assert np.allclose(out_a, np.array(P_ins), atol=1e-9)


def test_amplitude_guard(data):
    """cfg insession.amp_guard: no effect on a clean stream; a window far outside the stream's amplitude range is
    answered by the package alone and leaves the heads' state untouched (the windows after it are decoded as if it
    had not been delivered to the heads)."""
    X, _ = data
    X = X[:60].copy()
    xh = [dict(view="osc", lam=0.3, alpha=0.3, norm="cz"), dict(view="sh", lam=0.3, alpha=0.15)]
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.3, gate_width=0.4, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3)],
               xheads=xh, retro="gated", state_unscaled=True)
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)

    def go(guard, Xs):
        m = model(W, {"insession": {**ins, "amp_guard": guard}})
        m.pop = FakePopX()
        return run(m, Xs), m

    P0, _ = go(0., X)
    P8, m8 = go(8., X)
    assert np.array_equal(P0, P8) and m8.co.t == len(X)
    Xb = X.copy()
    Xb[30] = X[30] * 1000.
    Pb, mb = go(8., Xb)
    assert np.isfinite(Pb).all() and mb.co.t == len(X) - 1          # the extreme window never reached the heads
    Pn, mn = go(8., np.where(np.arange(len(X))[:, None, None] == 30, np.nan, X).astype(np.float32))
    assert np.isfinite(Pn).all() and mn.co.t == len(X) - 1


@pytest.mark.parametrize("gate", ["stranger", "mixed", "recognised"])
@pytest.mark.parametrize("opts", ["xpart", "back", "recommended", "r11b"])
def test_robust_heads_x_round11_match_reference(gate, opts):
    """RobustHeadsX with xpart / back (state partialling of the teacher-feature views, back-teaching) ==
    track2/insession_stream9.RobustHeadsP, for unrecognised, partly recognised and recognised streams."""
    from track2 import insession_stream9 as ref9
    from track2.proteus_submission import RobustHeadsX
    rng = np.random.default_rng(3)
    T, dims, xd, sd = 70, dict(O=200, D=30, A=150, E=40), dict(osc=120, sh=150, slow=60), 50
    y = rng.integers(3, size=T)
    run = np.arange(T) // 18
    mu = {v: rng.normal(size=(3, n)) * 0.4 for v, n in {**dims, **xd}.items()}
    off = {v: rng.normal(size=(run.max() + 1, n)) * 0.6 for v, n in xd.items()}
    S = rng.normal(size=(run.max() + 1, sd))[run] + 0.3 * rng.normal(size=(T, sd))
    F = [{v: mu[v][y[i]] + rng.normal(size=n) for v, n in dims.items()} for i in range(T)]
    XF = [{v: mu[v][y[i]] + off[v][run[i]] + rng.normal(size=n) for v, n in xd.items()} for i in range(T)]
    P = rng.dirichlet(np.ones(3) * 2, size=(T, 2)) * 0.6 + 0.4 * np.eye(3)[y][:, None, :]
    P /= P.sum(-1, keepdims=True)
    G = {"stranger": np.zeros(T), "mixed": rng.uniform(0.3, 1.0, size=T), "recognised": np.ones(T)}[gate]
    o = {"xpart": dict(xpart=4), "back": dict(back=0.5, back_iters=3), "recommended": dict(xpart=4, back=0.5, back_iters=6),
         "r11b": dict(xpart=4, back=0.5, back_iters=6, ocw=0.25)}[opts]
    cfg = dict(gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, known_shrink=0.75, gate_lo=0.6, gate_width=0.3,
               state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05, retro="gated",
               xheads=[dict(view="osc", lam=0.3, alpha=0.3, norm="cz"), dict(view="sh", lam=0.3, alpha=0.15),
                       dict(view="slow", lam=0.3, alpha=0.15, norm="cz")], **o)
    heads = [("O", None, dict(lam=0.1, alpha=0.75)), ("D", np.ones(30, bool), dict(part="diag", lam=0.3, alpha=0.3)),
             ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off"))]
    mine = RobustHeadsX(cfg, heads)
    ref = ref9.RobustHeadsP(xspec=ref9.XSPEC, gate_lo=0.6, gate_width=0.3, bal_step=0.05, **o)
    a = np.array([mine.step(F[i], S[i], P[i, 0], P[i, 1], G[i], XF[i]) for i in range(T)])
    b = np.array([ref.step(F[i], S[i], P[i, 0], P[i, 1], G[i], XF[i]) for i in range(T)])
    assert np.isfinite(a).all() and np.allclose(a, b, atol=1e-9)


def test_identical_nonzero_windows_do_not_raise(data):
    """A stream of one repeated non-zero window: the centred kernels are rounding noise and, scaled by an absolute
    threshold, could become exactly singular (v26 review, defect D2). The heads must abstain, not raise."""
    X, _ = data
    xh = [dict(view="osc", lam=0.3, alpha=0.3, norm="cz"), dict(view="sh", lam=0.3, alpha=0.15),
          dict(view="slow", lam=0.3, alpha=0.15, norm="cz")]
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.6, gate_width=0.3, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3),
                      dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
                      dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off")],
               xheads=xh, retro="gated", state_unscaled=True, xpart=4, back=0.5, back_iters=6, amp_guard=8.0)
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    for k in range(0, 60, 5):
        m = model(W, {"insession": ins})
        m.pop = FakePopX()
        P = run(m, np.concatenate([np.repeat(X[k:k + 1], 30, 0), X[:30]]))
        assert np.isfinite(P).all() and not m._ins_fail
        assert len(set(P[30:].argmax(1).tolist())) > 1


def test_heads_failure_falls_back_to_the_package(data, monkeypatch):
    """If the in-session step raises a numerical error, the stream is answered by the package alone from then on."""
    from track2 import proteus_submission as ps
    X, _ = data
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.6, gate_width=0.3, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3)], retro="gated")
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    m = model(W, {"insession": ins})
    m.pop = FakePopX()
    calls = {"n": 0}
    real = ps.RobustHeadsX.step

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 20:
            raise np.linalg.LinAlgError("Singular matrix")
        return real(self, *a, **k)

    monkeypatch.setattr(ps.RobustHeadsX, "step", flaky)
    P = run(m, X[:40])
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0) and m._ins_fail and calls["n"] == 20


@pytest.mark.parametrize("gate", ["stranger", "mixed", "recognised"])
@pytest.mark.parametrize("opts", ["prod", "xknown", "wmap", "v27"])
def test_robust_heads_x_v27_match_reference(gate, opts):
    """RobustHeadsX with the v27 options (product teacher, known_shrink, xknown, population metric) ==
    track2/insession_stream12.RobustHeadsV27."""
    from track2 import insession_stream12 as ref12
    from track2.proteus_submission import RobustHeadsX
    rng = np.random.default_rng(5)
    T, dims, xd, sd = 70, dict(O=200, D=30, A=150, E=40), dict(osc=120, sh=150, slow=60), 50
    y = rng.integers(3, size=T)
    run = np.arange(T) // 18
    mu = {v: rng.normal(size=(3, n)) * 0.4 for v, n in {**dims, **xd}.items()}
    off = {v: rng.normal(size=(run.max() + 1, n)) * 0.6 for v, n in xd.items()}
    S = rng.normal(size=(run.max() + 1, sd))[run] + 0.3 * rng.normal(size=(T, sd))
    F = [{v: mu[v][y[i]] + rng.normal(size=n) for v, n in dims.items()} for i in range(T)]
    XF = [{v: mu[v][y[i]] + off[v][run[i]] + rng.normal(size=n) for v, n in xd.items()} for i in range(T)]
    P = rng.dirichlet(np.ones(3) * 2, size=(T, 2)) * 0.6 + 0.4 * np.eye(3)[y][:, None, :]
    P /= P.sum(-1, keepdims=True)
    G = {"stranger": np.zeros(T), "mixed": rng.uniform(0.3, 1.0, size=T), "recognised": np.ones(T)}[gate]
    wm = {v: (np.linalg.qr(rng.normal(size=(dims[v], 8)))[0], rng.uniform(0.2, 0.8, size=8)) for v in ("O", "D", "E")}
    o = {"prod": dict(known_teacher="prod"), "xknown": dict(xknown=0.5), "wmap": {},
         "v27": dict(known_teacher="prod", known_shrink=0.6, xknown=0.5)}[opts]
    use_map = opts in ("wmap", "v27")
    cfg = dict(gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, known_shrink=0.75, gate_lo=0.6, gate_width=0.3,
               state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05, retro="gated", xpart=4, back=0.5, back_iters=6,
               ocw=0.25, xheads=[dict(view="osc", lam=0.3, alpha=0.3, norm="cz"), dict(view="sh", lam=0.3, alpha=0.15),
                                 dict(view="slow", lam=0.3, alpha=0.15, norm="cz")])
    cfg.update(o)
    heads = [("O", None, dict(lam=0.1, alpha=0.75)), ("D", np.ones(30, bool), dict(part="diag", lam=0.3, alpha=0.3)),
             ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off"))]
    mine = RobustHeadsX(cfg, heads, wmap={0: wm["O"], 1: wm["D"], 3: wm["E"]} if use_map else None)
    ref = ref12.RobustHeadsV27(bal_step=0.05, wmap=wm if use_map else None,
                               **{**ref12.RECOMMENDED_11B, "known_teacher": "mix", **o})
    a = np.array([mine.step(F[i], S[i], P[i, 0], P[i, 1], G[i], XF[i]) for i in range(T)])
    b = np.array([ref.step(F[i], S[i], P[i, 0], P[i, 1], G[i], XF[i]) for i in range(T)])
    assert np.isfinite(a).all() and np.allclose(a, b, atol=1e-9)


def test_population_metric_fit_matches_reference(data):
    """cfg insession.wmap: the builder's metric (wmap_V_j, wmap_a_j) equals track2/insession_r13_metric.fit_metric on
    the head inputs the package itself produces for the training windows, and the model applies it to those heads."""
    from track2.insession_r13_metric import fit_metric
    X, meta = data
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.6, gate_lo=0.6, gate_width=0.3, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3),
                      dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
                      dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off")],
               retro="gated", state_unscaled=True, ocw=0.25, wmap=dict(rank=6, c=10.0))
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    assert all(f"wmap_V_{j}" in W for j in (0, 1, 3)) and "wmap_V_2" not in W
    m = model(W, {"insession": ins})
    m.pop = FakePopX()
    assert sorted(m.co.wmap) == [0, 1, 3]
    F = []
    for i in range(len(X)):
        m.decision(X[i:i + 1])
        F.append({k: v.copy() for k, v in m._ins_feats.items()})
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    Z = {"O": np.array([f["tsg"][~dg] for f in F]), "D": np.array([f["tsg"][dg] for f in F]), "E": np.array([f["erp"] for f in F])}
    grp = np.unique(np.array([f"{a}|{b}|{k}" for a, b, k in zip(meta["subject"], meta["session"], meta["y"])]), return_inverse=True)[1]
    ref = fit_metric(Z, grp, rank=6, c=10.0)
    for j, v in ((0, "O"), (1, "D"), (3, "E")):
        Vp, ap = np.asarray(W[f"wmap_V_{j}"], np.float64), np.asarray(W[f"wmap_a_{j}"], np.float64)
        Vr, ar = np.asarray(ref[v][0], np.float64), np.asarray(ref[v][1], np.float64)
        assert np.allclose((Vp * ap) @ Vp.T, (Vr * ar) @ Vr.T, atol=1e-5)


def test_rank_reduced_view_and_two_view_heads_match_reference(data):
    """Head view "tsgk" (round 15) == track2/insession_stream15.rank_view, and the six-head configuration with the
    population metric shared between the full-rank and the rank-reduced heads == RobustHeadsV27 with SPEC_2V."""
    from track2 import insession_stream4 as ref4
    from track2 import insession_stream8 as ref8
    from track2 import insession_stream12 as ref12
    from track2 import insession_stream15 as ref15
    X, _ = data
    X = X[:50]
    k = min(6, len(CH) - 2)
    xh = [dict(view="osc", lam=0.3, alpha=0.3, norm="cz"), dict(view="sh", lam=0.3, alpha=0.15),
          dict(view="slow", lam=0.3, alpha=0.15, norm="cz")]
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.6, gate_width=0.3, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.375), dict(part="diag", lam=0.3, alpha=0.15),
                      dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
                      dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off"),
                      dict(view="tsgk", part="offdiag", lam=0.1, alpha=0.375), dict(view="tsgk", part="diag", lam=0.3, alpha=0.15)],
               xheads=xh, retro="gated", state_unscaled=True, xpart=4, back=0.5, back_iters=6, ocw=0.25,
               wmap=dict(rank=6, c=10.0), rank_k=k)
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    assert all(f"wmap_V_{j}" in W for j in (0, 1, 3, 4, 5))
    assert np.array_equal(W["wmap_V_4"], W["wmap_V_0"]) and np.array_equal(W["wmap_V_5"], W["wmap_V_1"])
    P_raw = run(model(W, {"insession": None, "bal_step": 0.}), X)
    m = model(W, {"insession": ins})
    m.pop = FakePopX()
    F, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        F.append({kk: v.copy() for kk, v in m._ins_feats.items()})
        Kn.append(m._known)
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    iu2 = np.triu_indices(2 * len(CH))
    dg2 = np.tile(iu2[0] == iu2[1], 3)
    for i in (0, 7, 31):
        rv = ref15.rank_view(np.asarray(X[i], np.float64), W["tsg_ts_ref"], W["tsg_pool_sd"], k=k)
        assert np.allclose(F[i]["tsgk"][~dg], rv["Ok"], atol=1e-9) and np.allclose(F[i]["tsgk"][dg], rv["Dk"], atol=1e-9)
    wm = {"O": (W["wmap_V_0"], W["wmap_a_0"]), "D": (W["wmap_V_1"], W["wmap_a_1"]), "E": (W["wmap_V_3"], W["wmap_a_3"])}
    ref = ref12.RobustHeadsV27(bal_step=0.05, spec=ref15.SPEC_2V, wmap=ref15.two_view_wmap(wm), **ref12.RECOMMENDED_11B)
    pop = FakePopX()
    out = np.empty_like(P_raw)
    for i in range(len(X)):
        f = {"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"],
             "Ok": F[i]["tsgk"][~dg], "Dk": F[i]["tsgk"][dg]}
        x = np.asarray(X[i], np.float64)
        st = ref8.state_vector_unscaled(x, W["state_ref_isqrt"], W["state_sd"])
        tp = pop.step_raw(x)["fused"]
        out[i] = ref.step(f, st, P_raw[i], tp / tp.sum(), Kn[i], pop.feats)
    assert np.allclose(out, np.array(P_ins), atol=1e-8)


def test_failure_in_head_views_falls_back_to_the_package(data, monkeypatch):
    """A numerical failure while the teacher or the head views are computed (before the heads' own step) also hands
    the rest of the stream to the package (v28 review)."""
    X, _ = data
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.75, gate_lo=0.6, gate_width=0.3, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3)], retro="gated")
    W = fitted(data, views=["le", "tsg", "erp"], insession=ins)
    m = model(W, {"insession": ins})

    class Flaky(FakePopX):
        n = 0

        def step_raw(self, x):
            Flaky.n += 1
            if Flaky.n == 15:
                raise np.linalg.LinAlgError("Eigenvalues did not converge")
            return super().step_raw(x)

    m.pop = Flaky()
    P = run(m, X[:40])
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0) and m._ins_fail and Flaky.n == 15
