"""v31: (a) the adaptive opening of the in-session heads on recognised streams (configuration key "agate"; form A75 of
reports/track2/returning-bed.md, follow-up 2, part 5) against its references: track2/retbed_lib.coherence and
adaptive_gate, the replay hook track2/retbed_prep.py (which realises the gate by rewriting the raw gate of an unchanged
engine), the streaming reference heads and the replay engine on recorded recognised streams;
(b) the sharpened open-set statistic of the recogniser (rec.sharp; reports/track2/v31-recgap.md) against
track2/v31_recgap_lib.nn_stream / rec_gate and track2/v31_recgap_stage2b.rule_stats."""

import copy
import json
import os

import numpy as np
import pytest

from track2 import proteus_submission as ps
from track2.proteus_submission import RobustHeadsX
from test_track2_insession import CH, data, run  # noqa: F401  (data is a fixture)
from test_track2_v29 import HCFG, HEADS, REC, _stranger, _synthetic, sched_b
from test_track2_v30 import OPENINGS, WM, XH_R, FakePopW, _model_b, _ref30, bed  # noqa: F401  (bed is a fixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A75 = {"lo": 0.15, "hi": 0.272, "gmin": 0.75, "t_min": 30, "c": 0.0}        # the form asked for (reproduce.V31_AGATE)
A50 = {"lo": 0.15, "hi": 0.277, "gmin": 0.5, "t_min": 30}
A50C = dict(A50, c=0.5)
MID = {"lo": 0.22, "hi": 0.30, "gmin": 0.4, "t_min": 12, "c": 0.0}            # thresholds inside the synthetic streams' range
FORMS = {"A75": A75, "A50": A50, "A50c": A50C, "mid": MID}
HOOK_FULL = "F=new;P=new.fused;E=1;S=1"                                        # the full v29k composition of the cloud replay


def _spec(form):
    return "A=%r,%r,%r,%d" % (float(form["lo"]), float(form["hi"]), float(form["gmin"]), int(form["t_min"])) + (",%r" % float(form["c"]) if form.get("c") else "")


def _hook(monkeypatch, form, gate, TS, lo=0.6, wd=0.3):
    """track2/retbed_prep.py itself, on one session, with an inner hook that changes nothing -> the rewritten raw gate
    (to be used with gate_lo 0, gate_width 1), and the hook's own g' computed from its two library functions."""
    from track2 import fresh4_hard_prep, retbed_prep
    from track2.retbed_lib import adaptive_gate, coherence
    monkeypatch.setattr(fresh4_hard_prep, "make", lambda spec: (lambda ss, kw, *a: (ss, kw)))
    TS = np.asarray(TS, np.float64)
    ss, kw = retbed_prep.make(_spec(form) + ";F=new")([dict(gate=np.asarray(gate, float), teachers=dict(osc=TS[:, 0], sh=TS[:, 1], slow=TS[:, 2]))],
                                                      dict(gate_lo=lo, gate_width=wd), "x", "chrono", 0)
    assert kw["gate_lo"] == 0.0 and kw["gate_width"] == 1.0
    n = len(gate)
    g = np.clip((np.cumsum(np.asarray(gate, float)) / np.arange(1, n + 1) - lo) / wd, 0, 1)
    d = coherence(TS, TS.shape[2])
    g2, raw = adaptive_gate(d, g, form)
    assert np.array_equal(raw, ss[0]["gate"])
    return ss[0]["gate"], g, d, g2


def _tstreams(seed, T, a=(0.25, 0.22, 0.18)):
    """three stream posteriors per window that agree in part: (T, 3, 3). Seed 13: running agreement 0.21 to 0.30 from
    window 30 (inside the thresholds of A75 and A50), 0.17 to 0.39 over windows 12 to 29."""
    rng = np.random.default_rng(seed)
    y = rng.integers(3, size=T)
    return np.stack([rng.dirichlet(np.ones(3) * 2, size=T) * (1 - ai) + ai * np.eye(3)[y] for ai in a], 1)


def _gates(rng, T):
    late = np.r_[np.zeros(T // 3), np.ones(T - T // 3)]
    return {"stranger": np.zeros(T), "below": np.full(T, 0.55), "half": np.full(T, 0.75), "mixed": rng.uniform(0.3, 1.0, size=T) + 0.1,
            "late": late, "recognised": np.ones(T)}


def _heads(comp, d, agate=None, **cfg):
    wmap = {0: d["wm"]["O"], 1: d["wm"]["D"], 3: d["wm"]["E"], 4: d["wm"]["O"], 5: d["wm"]["D"]}
    c = {**HCFG, **cfg}
    if comp == "v30":
        c["xheads"] = XH_R
    return RobustHeadsX(c, HEADS, wmap=wmap, rid=True, sched=sched_b(), wm=WM if comp == "v30" else None, **({} if agate is None else {"agate": agate}))


def _run(h, comp, d, o, G, TS=None, FR=None, Q=None):
    out = []
    for k, i in enumerate(o):
        xf = dict(d["XF"][i], fR=FR[i]) if comp == "v30" else d["XF"][i]
        kw = dict(state2=d["S2"][i])
        if comp == "v30":
            kw["wmq"] = Q[i]
        if TS is not None:
            kw["tstreams"] = TS[k]
        out.append(h.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[k], xf, **kw))
    return np.array(out)


# ---------------------------------------------------------------- the statistic

def test_statistic_is_the_running_stream_agreement_of_the_references():
    """d_t of the production heads == track2/retbed_lib.coherence == the round-19 guard's statistic
    (track2/stack_v29_lib._Guard._rb + _Kappa), on float32 stream posteriors as the teacher returns them; updated on every
    window whatever the gate is."""
    from track2.retbed_lib import coherence
    d = _synthetic(5, T=120)
    T = d["T"]
    TS = _tstreams(13, T).astype(np.float32)
    G = np.r_[np.zeros(40), np.ones(40), np.zeros(40)]
    h = _heads("v29", d, A75)
    _run(h, "v29", d, np.arange(T), G, TS)
    ref = coherence(TS.astype(np.float64), 3)
    assert h.ag_n == T and np.abs(np.array(h.ag_d) - ref).max() < 1e-12
    assert 0.1 < ref[30:].min() and ref[30:].max() < 0.6 and np.ptp(ref[30:]) > 0.03      # a stream inside the thresholds' range
    assert h.ag_s[:30] == [0.0] * 30 and max(h.ag_s) > 0                                # no opening before window index t_min
    try:                    # the round-19 guard's module imports a library that creates a folder of the development machine
        from track2.stack_v29_lib import GUARD, _Guard, _Kappa
    except (ImportError, FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"the round-19 guard reference is Mac only (the checks against retbed_lib above passed): {e!r}")
    gd, ks, old = _Guard(GUARD), [_Kappa() for _ in range(3)], []
    for i in range(T):
        oa, sa, la = (gd._rb(2 + j, TS[i, j]) for j in range(3))
        old.append((ks[0].add(oa, sa) + ks[1].add(oa, la) + ks[2].add(sa, la)) / 3.0)
    assert np.abs(np.array(h.ag_d) - np.array(old)).max() < 1e-12


# ---------------------------------------------------------------- heads against the hook's definition (synthetic)

@pytest.mark.parametrize("gate", ["below", "half", "mixed", "late", "recognised"])
@pytest.mark.parametrize("form", ["A75", "A50", "A50c", "mid"])
def test_agate_heads_match_the_replay_hook(monkeypatch, form, gate):
    """RobustHeadsX with agate on the v30 heads (v29k + window-mean multiplier + REVE-feature head) ==
    (1) the same production heads WITHOUT the key fed the raw gate track2/retbed_prep.py writes (gate_lo 0, gate_width 1)
    and (2) the streaming reference track2/insession_stream30.RobustHeadsV30 fed the same, both to 1e-9; the gate the
    heads keep is the hook's g'. Streams recognised from the start, half recognised, with a gate that moves, recognised
    late, and one whose raw gate stays below the gate's lower threshold (g = 0: nothing changes, bit for bit)."""
    f = FORMS[form]
    d = _synthetic(13)
    T, rng = d["T"], d["rng"]
    y = rng.integers(3, size=T)
    FR = rng.normal(size=(3, 400))[y] * 0.5 + rng.normal(size=(T, 400))
    Q = rng.dirichlet(np.ones(3) * 3, size=T)
    TS = _tstreams(13, T)
    G = _gates(rng, T)[gate]
    o = np.arange(T)
    raw2, g, dd, g2 = _hook(monkeypatch, f, G, TS)
    mine = _heads("v30", d, f)
    a = _run(mine, "v30", d, o, G, TS, FR, Q)
    b = _run(_heads("v30", d, None, gate_lo=0.0, gate_width=1.0), "v30", d, o, raw2, None, FR, Q)
    ref = _ref30(d["wm"])
    ref.gate_lo, ref.gate_width = 0.0, 1.0
    c = np.array([ref.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], raw2[i], dict(d["XF"][i], fR=FR[i]), state2=d["S2"][i], q_wm=Q[i]) for i in o])
    assert np.isfinite(a).all() and np.abs(a - b).max() < 1e-9 and np.abs(a - c).max() < 1e-9
    assert np.abs(np.array(mine.Gt) - g2).max() < 1e-12 and np.abs(np.array(mine.ag_d) - dd).max() < 1e-12
    plain = _run(_heads("v30", d), "v30", d, o, G, None, FR, Q)
    acts = bool(((g - g2) > 1e-6).any())
    assert acts == (gate != "below")
    if acts:
        assert np.abs(a - plain).max() > 1e-4
    else:
        assert np.array_equal(a, plain)


@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("comp", ["v29", "v30"])
def test_agate_on_both_compositions_and_orders(monkeypatch, comp, order):
    """The same for A75 on the v29k heads (reference track2/insession_stream23.RobustHeadsV29) and the v30 heads, in
    recording order and under a random permutation, with a gate that moves."""
    from track2 import insession_stream15 as ref15
    from track2 import insession_stream23 as ref23
    d = _synthetic(17)
    T, rng = d["T"], d["rng"]
    FR, Q, TS = rng.normal(size=(T, 300)), rng.dirichlet(np.ones(3) * 3, size=T), _tstreams(17, T)
    o = np.arange(T) if order == "chrono" else np.random.default_rng(5).permutation(T)
    G = _gates(rng, T)["mixed"]
    raw2, g, dd, g2 = _hook(monkeypatch, A75, G, TS[o])
    mine = _heads(comp, d, A75)
    a = _run(mine, comp, d, o, G, TS[o], FR, Q)
    if comp == "v30":
        ref = _ref30(d["wm"])
    else:
        ref = ref23.RobustHeadsV29(bal_step=0.05, wmap=ref15.two_view_wmap(d["wm"]), **ref23.RECOMMENDED_V29)
    ref.gate_lo, ref.gate_width = 0.0, 1.0
    c = []
    for k, i in enumerate(o):
        if comp == "v30":
            c.append(ref.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], raw2[k], dict(d["XF"][i], fR=FR[i]), state2=d["S2"][i], q_wm=Q[i]))
        else:
            c.append(ref.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], raw2[k], d["XF"][i], state2=d["S2"][i]))
    assert np.abs(a - np.array(c)).max() < 1e-9 and np.abs(np.array(mine.Gt) - g2).max() < 1e-12
    assert ((g - g2) > 1e-3).any() and np.abs(a - _run(_heads(comp, d), comp, d, o, G, None, FR, Q)).max() > 1e-4


def test_agate_absent_null_or_neutral_is_bit_identical():
    """No key, null, an empty value; stream posteriors handed to heads without the key; and the two neutral settings
    (gmin 1; thresholds above every stream, the replay's control A0): the v30 heads' outputs, bit for bit."""
    d = _synthetic(3, T=60)
    T, rng = d["T"], d["rng"]
    FR, Q, TS = rng.normal(size=(T, 300)), rng.dirichlet(np.ones(3) * 3, size=T), _tstreams(13, T)
    G, o = np.full(T, 0.8), np.arange(T)
    base = _run(_heads("v30", d), "v30", d, o, G, None, FR, Q)
    assert np.array_equal(base, _run(_heads("v30", d), "v30", d, o, G, TS, FR, Q))
    for off in (None, {}, False):
        h = RobustHeadsX({**HCFG, "xheads": XH_R}, HEADS, wmap={0: d["wm"]["O"], 1: d["wm"]["D"], 3: d["wm"]["E"], 4: d["wm"]["O"], 5: d["wm"]["D"]},
                         rid=True, sched=sched_b(), wm=WM, agate=off)
        assert h.ag is None and np.array_equal(base, _run(h, "v30", d, o, G, TS, FR, Q)) and h.ag_d == []
    for neutral in (dict(A75, gmin=1.0, t_min=5, lo=0.0, hi=0.01), dict(A75, lo=2.0, hi=3.0, t_min=0)):
        h = _heads("v30", d, neutral)
        assert np.array_equal(base, _run(h, "v30", d, o, G, TS, FR, Q)) and h.ag_n == T
    h = _heads("v30", d, dict(A75, t_min=12, lo=0.0, hi=0.01))
    assert not np.array_equal(base, _run(h, "v30", d, o, G, TS, FR, Q)) and max(h.ag_s) == 1.0
    for bad in (dict(A75, hi=0.15), dict(A75, gmin=1.5), dict(A75, gmin=-0.1), dict(A75, lo=float("nan"))):
        with pytest.raises(ValueError):
            _heads("v30", d, bad)


@pytest.mark.parametrize("form", ["A75", "A50", "mid"])
@pytest.mark.parametrize("comp", ["v29", "v30"])
def test_unrecognised_stream_is_untouched_bit_for_bit(comp, form):
    """Recognition gate 0 on every window (raw gate 0, or below the lower threshold): outputs identical bit for bit with
    the key on, although the statistic is updated and the opening is at its maximum."""
    d = _synthetic(7, T=80)
    T, rng = d["T"], d["rng"]
    FR, Q = rng.normal(size=(T, 300)), rng.dirichlet(np.ones(3) * 3, size=T)
    TS = np.tile(np.array([[0.8, 0.1, 0.1]]), (T, 3, 1))
    TS[::2] = TS[::2][:, :, [1, 0, 2]]                               # the three streams always agree: kappa 1 from the second window
    o = np.random.default_rng(2).permutation(T)
    for G in (np.zeros(T), np.full(T, 0.55), np.r_[np.ones(3), np.zeros(T - 3)] * 0.9):
        h = _heads(comp, d, FORMS[form])
        a = _run(h, comp, d, o, G, TS, FR, Q)
        if G[0] > 0.6:                                              # three recognised windows at the start, then none: g > 0
            assert max(h.Gt[:3]) > 0 and max(h.Gt[int(FORMS[form]["t_min"]):]) == 0      # only before the opening may act
        else:
            assert max(h.Gt) == 0.0
        assert h.ag_n == T and h.ag_s[-1] == 1.0 and h.ag_d[-1] > 0.99
        assert np.array_equal(a, _run(_heads(comp, d), comp, d, o, G, None, FR, Q))


def test_window_without_stream_posteriors_leaves_statistic_and_gate_alone():
    """Missing, non-finite or misshapen stream posteriors for a window: its gate is the unchanged gate, the statistic
    skips the window and goes on as if it had not been delivered; nothing fails."""
    from track2.retbed_lib import coherence
    d = _synthetic(11, T=90)
    T, rng = d["T"], d["rng"]
    TS = list(_tstreams(13, T))
    bad = {40: None, 50: np.full((3, 3), np.nan), 60: np.ones((2, 3)) / 3, 70: np.array([0.2, 0.3, 0.5])}
    for i, v in bad.items():
        TS[i] = v
    G, o = np.ones(T), np.arange(T)
    h = _heads("v29", d, MID)
    a = _run(h, "v29", d, o, G, TS)
    keep = [i for i in range(T) if i not in bad]
    ref = coherence(np.array([TS[i] for i in keep]), 3)
    assert np.isfinite(a).all() and h.ag_n == T - len(bad)
    assert np.abs(np.array([h.ag_d[i] for i in keep]) - ref).max() < 1e-12
    assert all(h.ag_d[i] is None and h.ag_s[i] == 0.0 and h.Gt[i] == 1.0 for i in bad)
    assert min(h.Gt[i] for i in keep if i >= 12) < 1.0
    none = _heads("v29", d, MID)                                    # a teacher that never hands its streams: the v29k heads, bit for bit
    assert np.array_equal(_run(none, "v29", d, o, G, [None] * T), _run(_heads("v29", d), "v29", d, o, G)) and none.ag_n == 0


# ---------------------------------------------------------------- recorded recognised streams: production against the replay hook

@pytest.mark.parametrize("fold,mode,seed", [("S1k2", "chrono", 0), ("S1k2", "shuffle", 0), ("S1k3", "chrono", 0), ("S1k3", "shuffle", 0), ("S1k3", "runshuffle", 0)])
def test_agate_matches_the_replay_hook_on_recorded_recognised_streams(monkeypatch, fold, mode, seed):
    """Every session of the recorded passes of the two replayable recognised splits: the production heads (v29k heads +
    agate A75, fed the recorded raw gate and v29k's teacher's three stream posteriors) == the cloud replay's engine behind
    the hook  track2.retbed_prep:A=0.15,0.272,0.75,30;F=new;P=new.fused;E=1;S=1  (the arm behind the request's numbers)
    to 1e-9. Mac only; the hook's inputs come from pnpl-track2-fresh4:/hard/teach and pnpl-track2-known:/R11/runid.
    Streams are replayed from surrogate vectors with the recordings' Gram matrices and a random population metric on both
    sides, as in the tests of v29 and v30."""
    try:
        from track2 import fresh4_hard_prep, retbed_prep
        from track2.insession_stream8 import XSPEC
        from track2.stack_v29_lib import engine, prep
        monkeypatch.setattr(fresh4_hard_prep, "SRC", ROOT + "/.cache/track2/hard/teach")
        monkeypatch.setattr(fresh4_hard_prep, "RUNID", ROOT + "/.cache/track2/hard/runid")
        ss0, kw0 = prep(fold, mode, seed)                                                     # = track2/cloud_replay.inputs
        s1, kw1 = fresh4_hard_prep.make(HOOK_FULL)([dict(s) for s in ss0], dict(kw0), fold, mode, seed)      # v29k
        s2, kw2 = retbed_prep.make(_spec(A75) + ";" + HOOK_FULL)([dict(s) for s in ss0], dict(kw0), fold, mode, seed)
    except (ImportError, FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"recorded streams or the hook's inputs are not on this machine: {e!r}")
    from track2.retbed_lib import adaptive_gate, coherence
    assert kw2["gate_lo"] == 0.0 and kw2["gate_width"] == 1.0 and kw1["gate_lo"] == 0.6 and kw1["gate_width"] == 0.3 and kw1["rid"] == "SR"
    HV, XV = ("O", "D", "A", "E", "Ok", "Dk"), ("osc", "sh", "slow")
    xh = [dict(view=k, lam=l, alpha=a) for k, (l, a, n) in XSPEC.items()]

    def surrogate(G):
        ev, U = np.linalg.eigh(G)
        return U * np.sqrt(np.maximum(ev, 0))

    rng = np.random.default_rng(0)
    worst = base = moved = 0.0
    fac = []
    for j in range(len(s1)):
        s, sh = s1[j], s2[j]
        n = len(s["p"])
        TS = np.stack([np.asarray(s["teachers"][k], np.float64) for k in XV], 1)
        g = np.clip((np.cumsum(s["gate"]) / np.arange(1, n + 1) - 0.6) / 0.3, 0, 1)
        g2, raw2 = adaptive_gate(coherence(TS, 3), g, A75)
        assert np.array_equal(raw2, sh["gate"]) and all(np.array_equal(s["G"][v], sh["G"][v]) for v in HV + XV + ("S", "SR"))
        cs_, cd = np.sqrt(n / s["nS"]), np.sqrt(n / s["nD"])
        F = {v: surrogate(s["G"][v]) for v in HV + XV + ("S", "SR")}
        wm_, Ga = {}, {}
        for v in "ODE":
            Vm = np.linalg.qr(rng.normal(size=(n, 8)))[0]
            am = rng.uniform(0.3, 0.9, 8)
            wm_[v] = (Vm, am)
            Zm = F[v] - (F[v] @ Vm) * am @ Vm.T
            Ga[v] = Zm @ Zm.T
        e0 = engine(dict(s, Galt=Ga), **kw1)[0]
        e = engine(dict(sh, Galt=Ga), **kw2)[0]
        full = np.ones(n, bool)
        heads = [("O", None, dict(lam=0.1, alpha=0.375)), ("D", full, dict(part="diag", lam=0.3, alpha=0.15)),
                 ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off")),
                 ("Ok", None, dict(lam=0.1, alpha=0.375)), ("Dk", full, dict(part="diag", lam=0.3, alpha=0.15))]
        outs = {}
        for name, ag in (("on", A75), ("off", None)):
            mine = RobustHeadsX({**HCFG, "xheads": xh}, heads, wmap={0: wm_["O"], 1: wm_["D"], 3: wm_["E"]}, rid=True, sched=sched_b(), agate=ag)
            T3 = s["teachers"]["t3"]
            outs[name] = np.array([mine.step({v: F[v][i] * (cd if v == "D" else 1.0) for v in HV}, F["S"][i] * cs_, s["p"][i], T3[i], s["gate"][i],
                                             {v: F[v][i] for v in XV}, state2=F["SR"][i], tstreams=TS[i].astype(np.float32).astype(np.float64)) for i in range(n)])
            if ag:
                assert np.abs(np.array(mine.Gt) - g2).max() < 1e-12
        worst, base = max(worst, float(np.abs(outs["on"] - e).max())), max(base, float(np.abs(outs["off"] - e0).max()))
        moved = max(moved, float(np.abs(e - e0).max()))
        fac.append(round(float((g2[30:] / np.maximum(g[30:], 1e-12)).mean()) if g[30:].min() > 0 else float("nan"), 3))
    print(fold, mode, seed, "max |production - engine behind the hook| %.1e (key off against v29k's engine %.1e); factor on the gate from window 30, per session %s; "
          "the gate moves the output by up to %.3f" % (worst, base, fac, moved))
    assert worst < 1e-9 and base < 1e-9 and moved > 1e-3


# ---------------------------------------------------------------- whole model on the six-channel test bed

class FakePop3(FakePopW):
    """FakePopW that also returns three stream posteriors (float32, as PopBranch.step does), deterministic functions of
    the raw window that agree in part."""

    def step_raw(self, x):
        o = super().step_raw(x)
        x = np.asarray(x, np.float64)
        e = np.log(x.reshape(len(x), 4, 120).var(-1) + 1e-3)
        f = np.log(o["fused"])
        for k, z, a in (("osc", e[:3, 0] - e[:3, 2], 8.0), ("sh", e[1:4, 1] - e[1:4, 3], 6.0), ("slow", e[2:5, 0] - e[2:5, 1], 4.0)):
            l = a * f + 3.0 * z
            p = np.exp(l - l.max())
            o[k] = (p / p.sum()).astype(np.float32)
        return o


BED = {"lo": 0.30, "hi": 0.45, "gmin": 0.5, "t_min": 20, "c": 0.0}             # thresholds inside the test bed's range (0.29 to 0.54)


def _model_c(bed, agate=A75, pop=FakePop3, **kw):
    """v30 (v29k + window-mean multiplier + REVE-feature head) + agate on the test bed, with a teacher that returns its streams."""
    m = _model_b(bed, agate=agate, **kw)
    m.pop = pop(bed[2])
    m.reset_state()
    return m


def _trace(m, X):
    P, Kn, TS = [], [], []
    for i in range(len(X)):
        P.append(m.decision(X[i:i + 1])[0])
        Kn.append(m._known)
        TS.append(None if m._tstreams is None else np.array(m._tstreams, np.float64))
    return np.array(P), np.array(Kn), TS


@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("form", ["A75", "bed"])
def test_agate_model_matches_the_replay_hook(data, bed, monkeypatch, form, order):
    """Whole model (v30 + agate) on a recognised stream: output == the same model WITHOUT the key, gate thresholds 0 / 1,
    whose heads are handed the raw gate track2/retbed_prep.py writes from the model's own raw gate and teacher streams."""
    f = A75 if form == "A75" else BED
    X = data[0][:80]
    if order == "permuted":
        X = X[np.random.default_rng(3).permutation(len(X))]
    m = _model_c(bed, f)
    P, Kn, TS = _trace(m, X)
    assert not m._ins_fail and m.co.ag_n == len(X) and len(m.co.xspec) == 4 and m.co.wm_w == 0.15
    raw2, g, d, g2 = _hook(monkeypatch, f, Kn, np.array(TS))
    assert np.abs(np.array(m.co.Gt) - g2).max() < 1e-12 and g[30:].max() > 0.1          # a stream recognised in part (the gate moves between 0 and 1)
    ins = dict(json.loads(str(bed[0]["config_json"]))["insession"], gate_lo=0.0, gate_width=1.0)
    ref = _model_c(bed, None, insession=ins)
    orig, k = ref.co.step, [0]

    def step(feats, state, p, t, gate_raw, *a, **kw):
        assert gate_raw == Kn[k[0]]                                  # the raw gate does not depend on the key
        k[0] += 1
        return orig(feats, state, p, t, raw2[k[0] - 1], *a, **kw)
    ref.co.step = step
    assert np.abs(run(ref, X) - P).max() < 1e-9 and k[0] == len(X)
    off = run(_model_c(bed, None), X)
    if form == "bed":
        assert any(0.0 < v < 1.0 for v in m.co.ag_s) and (order == "permuted" or min(m.co.ag_s[20:]) == 0.0)        # partly open, at times closed
        assert ((g - g2) > 1e-3).any() and np.abs(off - P).max() > 1e-4          # the piece acts
    print(form, order, "agreement from window 30: %.3f to %.3f; gate factor %.3f to %.3f; changes the output by up to %.4f"
          % (min(d[30:]), max(d[30:]), (g2[30:] / g[30:]).min(), (g2[30:] / g[30:]).max(), np.abs(off - P).max()))


def test_agate_absent_or_null_is_v30_bit_for_bit(data, bed):
    """No key, null (the fold packages' override {"agate": null}) and a teacher object that returns no streams: the v30
    model, bit for bit, on a recognised and an unrecognised stream."""
    for X in (data[0][:50], _stranger()[:50]):
        v30 = run(_model_b(bed), X)                                  # the teacher of the v30 tests (no stream posteriors), no key
        assert np.array_equal(v30, run(_model_c(bed, None), X))
        m = _model_c(bed, False)
        assert np.array_equal(v30, run(m, X)) and m.agate is None and m.co.ag is None
        m = _model_c(bed, BED, pop=FakePopW)                         # key on, but nothing to read
        assert np.array_equal(v30, run(m, X)) and not m._ins_fail and m.co.ag_n == 0 and m.co.ag_d == [None] * len(X)
    assert not np.array_equal(run(_model_c(bed, BED), data[0][:50]), run(_model_c(bed, None), data[0][:50]))


def test_agate_does_not_touch_an_unrecognised_stream(data, bed):
    """Key on, a stream the recognition rejects (the heads' gate is 0 from the fourth window on; the test bed's fake
    person classifier fires on the first): outputs bit-identical to the model without the key, with the form asked for
    and with the widest opening there is (gate fully open from the fourth window whatever the agreement)."""
    X = _stranger()
    off = _model_c(bed, None, person=1)
    P0 = run(off, X)
    assert max(off.co.Gt[3:]) == 0.0
    widest = dict(lo=-1.0, hi=-0.5, gmin=0.0, t_min=3, c=0.0)
    for f in (A75, BED, widest):
        m = _model_c(bed, f, person=1)
        assert np.array_equal(P0, run(m, X)) and m.co.Gt == off.co.Gt and m.co.ag_n == len(X) and not m._ins_fail
    assert min(m.co.ag_s[3:]) == 1.0


@pytest.mark.parametrize("opening", OPENINGS)
def test_agate_survives_degenerate_openings(data, bed, opening):
    """Flat, constant, repeated and non-finite openings, a window near and beyond 8x the stream's amplitude, on a
    recognised stream: finite outputs, the real windows are decoded, the same windows reach the heads as without the key,
    and the statistic has seen exactly the windows the heads saw."""
    X = data[0][:60]
    lead = {"zeros": np.zeros_like(X[:12]), "constant": np.full_like(X[:12], 7.0), "repeated": np.repeat(X[3:4], 12, axis=0),
            "repeated30": np.repeat(X[8:9], 30, axis=0), "nan": np.full_like(X[:12], np.nan), "loud7": X[:12], "loud9": X[:12],
            "tiny": X[:12] * 1e-6}[opening]
    S = np.concatenate([lead, X[:48]]).copy()
    if opening in ("loud7", "loud9"):
        S[40] *= 7.0 if opening == "loud7" else 9.0
    res = {}
    for name, f in (("on", BED), ("off", None)):
        m = _model_c(bed, f)
        P = run(m, S)
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6), name
        assert len(set(P[len(lead):].argmax(1).tolist())) > 1, name
        res[name] = (m._ins_fail, m.co.t)
        if name == "on" and not m._ins_fail:
            assert m.co.ag_n == m.co.t == len(m.co.ag_s) and all(np.isfinite(v) for v in m.co.ag_d)
    assert res["on"] == res["off"], res
    if opening == "loud9":
        assert res["on"] == (False, len(S) - 1)                      # the guarded window reaches neither the heads nor the statistic


def test_agate_state_resets_between_streams(data, bed):
    A, B = _stranger(), data[0][:60]
    alone = run(_model_c(bed, BED), B)
    m = _model_c(bed, BED)
    base = copy.deepcopy(m)
    run(m, A)
    assert m.co.ag_n == len(A) and m._tstreams is not None
    m.reset_state()
    assert m.co.ag_n == 0 and m.co.ag_sum is None and m.co.ag_d == [] and m.co.ag_s == [] and m._tstreams is None
    assert np.array_equal(run(m, B), alone)
    for _ in range(2):                                               # the worker: one deep copy of the loaded model per stream
        c = copy.deepcopy(base)
        c.reset_state()
        run(c, A[:25])
        c = copy.deepcopy(base)
        c.reset_state()
        assert np.array_equal(run(c, B), alone)


def test_non_finite_teacher_streams_do_not_end_the_in_session_step(data, bed):
    """One window whose stream posteriors are not finite (the fused posterior is): the gate of that window is the
    unchanged gate, the heads go on, the package's fallback is not taken."""
    X = data[0][:60]

    class Flaky(FakePop3):
        n = 0

        def step_raw(self, x):
            o = super().step_raw(x)
            self.n += 1
            if self.n == 41:
                o["sh"] = np.full(3, np.nan, np.float32)
            return o

    m = _model_c(bed, BED, pop=Flaky)
    P = run(m, X)
    off = _model_c(bed, None)
    run(off, X)
    assert np.isfinite(P).all() and not m._ins_fail and m.co.t == len(X) and m.co.ag_n == len(X) - 1
    assert m.co.ag_d[40] is None and m.co.Gt[40] == off.co.Gt[40] and m.co.Gt[45] < off.co.Gt[45]


def test_agate_load_checks(data, bed):
    W = bed[0]
    from test_track2_v29 import _v29_model
    with pytest.raises(ValueError):
        _v29_model(W, agate=dict(A75, lo=0.3))                       # lo >= hi
    with pytest.raises(ValueError):
        _v29_model(W, agate=dict(A75, gmin=2.0))
    ins = dict(json.loads(str(W["config_json"]))["insession"], robust=False)
    with pytest.raises(ValueError):
        _v29_model(W, agate=A75, insession=ins, rid=None, sched=None, wm=None)
    m = _v29_model(W, agate=True)                                    # the bare switch = the form asked for
    assert m.agate == A75 and m.co.ag == (0.15, 0.272, 0.75, 30, 0.0)
    from track2 import reproduce as rp
    assert rp.V31_AGATE == A75 and rp.V31_REC_SHARP == {"sharp": 1.0, "tau": [0.251, 0.314]}


def test_cost_of_the_gate_per_window():
    import time
    h = RobustHeadsX.__new__(RobustHeadsX)
    h.ag, h.ag_sum, h.ag_n, h.ag_agree, h.ag_cnt, h.ag_d, h.ag_s = (0.15, 0.272, 0.75, 30, 0.0), None, 0, None, None, [], []
    h.ag_exempt, h.ag_id, h.ag_mixed = frozenset([3]), None, False
    TS = _tstreams(0, 2000).astype(np.float32)
    t0 = time.perf_counter()
    for t in range(len(TS)):
        h._agate(1.0, TS[t], t, 1.0, 9)
    us = 1e6 * (time.perf_counter() - t0) / len(TS)
    print("adaptive gate: %.0f microseconds per window" % us)
    assert us < 2000


# ---------------------------------------------------------------- the sharpened open-set statistic (rec.sharp)

SHARP = dict(REC, sharp=1.0, tau=[0.251, 0.314])


def _rec_trace(m, X):
    F, G, R, J = [], [], [], []
    orig = m.step

    def step(feats, raw=None):
        F.append(np.asarray(feats["le_car"], np.float64).copy())
        return orig(feats, raw)
    m.step = step
    P = []
    for i in range(len(X)):
        P.append(m.decision(X[i:i + 1])[0])
        G.append(m._rec_gate)
        R.append(m._rec_ratio)
        J.append(m._rec_top)
    return np.array(P), np.array(F), np.array(G), np.array(R), np.array(J)


@pytest.mark.parametrize("stream", ["returning", "returning permuted", "stranger"])
@pytest.mark.parametrize("tau", ["asked", "wide"])
def test_sharpened_recogniser_matches_reference(data, bed, stream, tau):
    """rec.sharp 1: the recogniser's gate of every window == track2/v31_recgap_lib.rec_gate of u = r1 * r1 / r2 with
    r1, r2 from v31_recgap_lib.nn_stream (as track2/v31_recgap_proteus.py computes it) and == rule 'e|b1' of
    track2/v31_recgap_stage2b.rule_stats; the kept ratio stays r1; the arrays are the package's."""
    from track2 import v31_recgap_lib as L
    from track2.v31_recgap_stage2b import rule_stats
    W = bed[0]
    rc = dict(SHARP) if tau == "asked" else dict(SHARP, tau=[0.5, 4.0])
    X = _stranger() if stream == "stranger" else data[0][:60]
    if stream.endswith("permuted"):
        X = X[np.random.default_rng(4).permutation(len(X))]
    m = _model_c(bed, None, rec=rc)
    P, F, G, R, J = _rec_trace(m, X)
    Y = ((F[:, W["rec_idx"]] - W["rec_mu"]) / W["rec_sd"]) @ W["rec_T"]
    top, r1, d2 = L.nn_stream(Y, W["rec_M"], float(W["rec_R"]))
    r2 = np.sort(d2, 1)[:, 1] / float(W["rec_R"])
    u = r1 * r1 / np.maximum(r2, 1e-9)
    assert np.abs(rule_stats(dict(e1=r1, e2=r2, ok_e=None), "e|b1")[0] - u).max() < 1e-12
    assert np.abs(G - L.rec_gate(u, rc["tau"])).max() < 1e-9 and np.abs(R - r1).max() < 1e-9 * max(1.0, r1.max()) and (J == top).all()
    P0, _, G0, R0, _ = _rec_trace(_model_c(bed, None), X)
    assert np.abs(G0 - L.rec_gate(r1, REC["tau"])).max() < 1e-9 and np.array_equal(R, R0)
    print(stream, tau, "ratio %.2f to %.2f, second %.2f to %.2f, u %.3f to %.3f; gate mean: package %.2f, sharpened %.2f"
          % (r1[1:].min(), r1[1:].max(), r2[1:].min(), r2[1:].max(), u[1:].min(), u[1:].max(), G0.mean(), G.mean()))
    if tau == "wide" or stream == "returning":
        assert np.abs(G - G0).max() > 0.05                          # the rule changes the gate


def test_sharp_absent_or_zero_is_bit_identical(data, bed):
    for X in (data[0][:40], _stranger()[:40]):
        a = run(_model_c(bed, BED), X)
        for off in (dict(REC, sharp=0.0), dict(REC, sharp=None), dict(REC, sharp=0)):
            assert np.array_equal(a, run(_model_c(bed, BED, rec=off), X))
    wide = dict(REC, tau=[0.5, 4.0])
    X = data[0][:40]
    assert not np.array_equal(run(_model_c(bed, BED, rec=wide), X), run(_model_c(bed, BED, rec=dict(wide, sharp=1.0)), X))


# ---------------------------------------------------------------- agate.exempt: people whose recognised streams keep the unopened gate

P04, P10 = 3, 9                                                     # indices in the order of the fold packages' people (P01 .. P10)
WIDE = {"lo": 0.05, "hi": 0.15, "gmin": 0.4, "t_min": 12, "c": 0.0}    # open on every window from the 13th on the synthetic streams


def _exempt_run(d, G, TS, ids, agate):
    h = _heads("v29", d, agate)
    out = np.array([h.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], d["XF"][i], state2=d["S2"][i], tstreams=TS[i], known_id=ids[i])
                    for i in range(d["T"])])
    return out, h


def test_exempt_absent_or_empty_is_the_gate_without_a_list_bit_for_bit():
    d = _synthetic(19, T=70)
    T = d["T"]
    TS, G = _tstreams(13, T), np.full(T, 0.9)
    on, _ = _exempt_run(d, G, TS, [None] * T, WIDE)
    for ex in (None, [], ()):
        for ids in ([None] * T, [P04] * T, [P10] * T):               # an identity handed to heads without a list is not read
            a, h = _exempt_run(d, G, TS, ids, dict(WIDE, exempt=ex))
            assert np.array_equal(a, on) and h.ag_exempt is None and h.ag_id is None


@pytest.mark.parametrize("gate", ["recognised", "half", "mixed", "late", "gaps"])
def test_exempt_person_keeps_the_unopened_gate_and_every_other_person_the_opened_one(gate):
    """exempt = [P04]: a stream recognised as P04 == agate off, bit for bit; a stream recognised as P10 == agate on
    without a list, bit for bit; on streams recognised from the start, half recognised, with a moving gate, recognised
    late, and with windows on which nobody is recognised (raw gate 0, no person: they do not count)."""
    d = _synthetic(23, T=90)
    T, rng = d["T"], d["rng"]
    TS = _tstreams(13, T)
    G = dict(_gates(rng, T), gaps=np.where(np.arange(T) % 7 == 3, 0.0, 1.0))[gate]
    off, h0 = _exempt_run(d, G, TS, [None] * T, None)
    on, h1 = _exempt_run(d, G, TS, [None] * T, WIDE)
    assert not np.array_equal(on, off)
    ids = lambda p: [p if G[i] > 0 else None for i in range(T)]
    a, h = _exempt_run(d, G, TS, ids(P04), dict(WIDE, exempt=[P04]))
    assert np.array_equal(a, off) and h.Gt == h0.Gt and h.ag_id == P04 and not h.ag_mixed and max(h.ag_s) == 0.0 and h.ag_n == T
    b, h = _exempt_run(d, G, TS, ids(P10), dict(WIDE, exempt=[P04]))
    assert np.array_equal(b, on) and h.Gt == h1.Gt and h.ag_id == P10 and not h.ag_mixed
    c, h = _exempt_run(d, G, TS, ids(P10), dict(WIDE, exempt=[P04, P10, 0]))
    assert np.array_equal(c, off)


def test_uncertain_identity_keeps_the_unopened_gate():
    """No person with an open gate; two people in one stream (the second named at window 40, or a few windows at the
    start); an exempt person named once: from that window on the gate is the unopened one for the rest of the stream.
    Before it, the stream is what it was (the outputs up to the window are those of the opened gate)."""
    d = _synthetic(29, T=90)
    T = d["T"]
    TS, G = _tstreams(13, T), np.ones(T)
    off, h0 = _exempt_run(d, G, TS, [None] * T, None)
    on, h1 = _exempt_run(d, G, TS, [None] * T, WIDE)
    ex = dict(WIDE, exempt=[P04])
    a, h = _exempt_run(d, G, TS, [None] * T, ex)                     # gate open, nobody named
    assert np.array_equal(a, off) and h.ag_mixed
    for other in (2, P04):                                          # a second person / the exempt person at window 40, once
        ids = [P10] * T
        ids[40] = other
        a, h = _exempt_run(d, G, TS, ids, ex)
        assert h.ag_mixed and h.Gt[:40] == h1.Gt[:40] and h.Gt[40:] == h0.Gt[40:] and min(h1.Gt[12:40]) < 1.0
        assert np.array_equal(a[:40], on[:40]) and not np.array_equal(a[40:], on[40:]) and max(h.ag_s[40:]) == 0.0
    ids = [2] * 6 + [P10] * (T - 6)                                   # another person on the first six windows (before any opening)
    a, h = _exempt_run(d, G, TS, ids, ex)
    assert np.array_equal(a, off) and h.ag_mixed
    ids = [P10] * T
    ids[50] = None                                                  # one window with the gate open and no person
    a, h = _exempt_run(d, G, TS, ids, ex)
    assert h.ag_mixed and np.array_equal(a[:50], on[:50]) and h.Gt[50:] == h0.Gt[50:]
    G0 = np.zeros(T)                                                # unrecognised stream: nothing to exempt, nothing changes
    u_off, _ = _exempt_run(d, G0, TS, [None] * T, None)
    for ids in ([None] * T, [P04] * T, [P10] * T):
        a, h = _exempt_run(d, G0, TS, ids, ex)
        assert np.array_equal(a, u_off) and h.ag_id is None and not h.ag_mixed and h.ag_n == T


@pytest.mark.parametrize("fold,mode", [("S1k2", "chrono"), ("S1k2", "shuffle"), ("S1k3", "chrono"), ("S1k3", "shuffle")])
def test_exempt_on_recorded_recognised_streams_of_the_real_fold_packages(monkeypatch, fold, mode):
    """Recorded streams of the real fold packages (o-v30b on the recognised splits; raw gate and the deep person
    classifier's person of every window as the package recorded them, pnpl-track2-known:/<fold>/stream/o-v30b__<order>.json,
    first pass), heads' inputs of the same pass as in the test above. With exempt = [P04]: every P04 session is
    bit-identical to agate off, every P10 session bit-identical to agate on without a list. Mac only."""
    try:
        from track2 import fresh4_hard_prep
        from track2.insession_stream8 import XSPEC
        from track2.stack_v29_lib import prep
        monkeypatch.setattr(fresh4_hard_prep, "SRC", ROOT + "/.cache/track2/hard/teach")
        monkeypatch.setattr(fresh4_hard_prep, "RUNID", ROOT + "/.cache/track2/hard/runid")
        ss0, kw0 = prep(fold, mode, 0)
        s1, _ = fresh4_hard_prep.make(HOOK_FULL)([dict(s) for s in ss0], dict(kw0), fold, mode, 0)
        rec = json.load(open(f"{ROOT}/.cache/track2/v31-exempt/{fold}-{mode}.json"))
        dat = np.load(ROOT + "/data/track2/official/proteus_windows_uv.npz")
    except (ImportError, FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"recorded streams are not on this machine: {e!r}")
    assert rec["people"] == ["P%02d" % i for i in range(1, 11)] and rec["variant"] == "o-v30b"
    p0 = rec["passes"][0]
    rows = np.array(p0["rows"])
    assert (rows == np.concatenate([np.asarray(s["rows"]) for s in s1])).all()        # the same windows in the same order
    known, top = np.array(p0["known"], np.float64), np.array(p0["sf_top"], int)
    subj = np.array([str(s).split("/")[-1] for s in dat["subject"]])
    HV, XV = ("O", "D", "A", "E", "Ok", "Dk"), ("osc", "sh", "slow")
    xh = [dict(view=k, lam=l, alpha=a) for k, (l, a, n) in XSPEC.items()]

    def surrogate(G):
        ev, U = np.linalg.eigh(G)
        return U * np.sqrt(np.maximum(ev, 0))

    rng, a0, seen = np.random.default_rng(0), 0, []
    for s in s1:
        n = len(s["p"])
        person = subj[s["rows"][0]]
        gate, ids = known[a0:a0 + n], [int(top[a0 + i]) if known[a0 + i] > 0 else None for i in range(n)]
        a0 += n
        TS = np.stack([np.asarray(s["teachers"][k], np.float64) for k in XV], 1)
        cs_, cd = np.sqrt(n / s["nS"]), np.sqrt(n / s["nD"])
        F = {v: surrogate(s["G"][v]) for v in HV + XV + ("S", "SR")}
        wm_ = {v: (np.linalg.qr(rng.normal(size=(n, 8)))[0], rng.uniform(0.3, 0.9, 8)) for v in "ODE"}
        full = np.ones(n, bool)
        heads = [("O", None, dict(lam=0.1, alpha=0.375)), ("D", full, dict(part="diag", lam=0.3, alpha=0.15)),
                 ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off")),
                 ("Ok", None, dict(lam=0.1, alpha=0.375)), ("Dk", full, dict(part="diag", lam=0.3, alpha=0.15))]
        outs, hs = {}, {}
        for name, ag in (("off", None), ("on", A75), ("exempt", dict(A75, exempt=[P04]))):
            h = RobustHeadsX({**HCFG, "xheads": xh}, heads, wmap={0: wm_["O"], 1: wm_["D"], 3: wm_["E"]}, rid=True, sched=sched_b(), agate=ag)
            outs[name] = np.array([h.step({v: F[v][i] * (cd if v == "D" else 1.0) for v in HV}, F["S"][i] * cs_, s["p"][i], s["teachers"]["t3"][i], gate[i],
                                          {v: F[v][i] for v in XV}, state2=F["SR"][i], tstreams=TS[i], **({"known_id": ids[i]} if name == "exempt" else {})) for i in range(n)])
            hs[name] = h
        named = sorted({i for i in ids if i is not None})
        moved = float(np.abs(outs["on"] - outs["off"]).max())
        seen.append((person, n, int((gate > 0).sum()), named, round(float(np.mean(hs["on"].ag_s[30:])), 2), round(moved, 4)))
        assert moved > 1e-3                                           # the gate does open on this stream without the list
        if person == "P04":
            assert named == [P04] and np.array_equal(outs["exempt"], outs["off"]) and hs["exempt"].Gt == hs["off"].Gt
        else:
            assert person == "P10" and named == [P10] and np.array_equal(outs["exempt"], outs["on"]) and hs["exempt"].Gt == hs["on"].Gt
            assert not hs["exempt"].ag_mixed
    print(fold, mode, "per session (person, windows, windows with the gate open, people named, mean opening from window 30 without the list, largest change by the gate):", seen)
    assert {p for p, *_ in seen} == {"P04", "P10"}


def _trace_ids(m, X):
    P, rows = [], []
    for i in range(len(X)):
        P.append(m.decision(X[i:i + 1])[0])
        post = ps.softmax(m.E)
        rows.append((m._known, m._known_id, int(np.argmax(m.pcond2.post_sf)), int(np.argmax(post)), m._rec_top, m._rec_gate))
    return np.array(P), rows


def test_identity_the_model_hands_to_the_heads(data, bed):
    """StreamModel._known_id, the person behind the window's recognition gate _known: with the shipped setting (rec.known
    "or") the gate is above 0 only if the router or the recogniser names the deep person classifier's person, and that
    person is the identity; where recogniser and deep classifier name different people the recogniser contributes nothing;
    where nobody agrees with the deep classifier the gate is 0 and no identity reaches the heads."""
    n_open = n_disagree = 0
    for X, person in ((data[0][:60], 0), (_stranger(), 1), (data[0][60:120], 1)):
        m = _model_c(bed, dict(BED, exempt=[0]), person=person)
        _, rows = _trace_ids(m, X)
        for known, kid, top, router, rtop, rgate in rows:
            assert kid == top
            if known > 0:
                assert router == top or (rtop == top and rgate > 0)
                n_open += 1
            if rtop != top:
                n_disagree += 1
                assert known == 0 or router == top
            if router != top and rtop != top:
                assert known == 0
        given = [None if k <= 0 else i for k, i, *_ in rows]
        if not m._ins_fail:
            named = {i for i in given if i is not None}
            assert m.co.ag_id == (given[[i is not None for i in given].index(True)] if named else None) and m.co.ag_mixed == (len(named) > 1)
    assert n_open > 20 and n_disagree > 5


def test_exempt_model(data, bed):
    """Whole model: a stream recognised as an exempt person == agate off bit for bit; the same stream with another person
    exempt == agate on bit for bit; an unrecognised stream is untouched either way; the list survives a reset and a
    deep copy per stream."""
    X = data[0][:60]                                                 # the first person's windows
    off_m = _model_c(bed, None)
    off, on = run(off_m, X), run(_model_c(bed, BED), X)
    assert not np.array_equal(off, on)
    m = _model_c(bed, dict(BED, exempt=[0]))
    _, rows = _trace_ids(copy.deepcopy(m), X)
    named = sorted({i for k, i, *_ in rows if k > 0})
    assert named == [0], named                                       # on this stream the recognition names one person: the first
    a = run(m, X)
    assert np.array_equal(a, off) and m.co.ag_id == 0 and not m.co.ag_mixed and m.agate["exempt"] == [0]
    for ex in ([1], [2, 1]):
        m = _model_c(bed, dict(BED, exempt=ex))
        assert np.array_equal(run(m, X), on) and m.co.ag_id == 0 and not m.co.ag_mixed
    assert np.array_equal(run(_model_c(bed, dict(BED, exempt=[])), X), on)
    X2 = data[0][:70]                                                # ... followed by ten windows of the second person: two people named
    off2_m = _model_c(bed, None)
    off2, on2 = run(off2_m, X2), run(_model_c(bed, BED), X2)
    m = _model_c(bed, dict(BED, exempt=[2]))                         # neither of them exempt: uncertain from the first window that names the second
    _, rows = _trace_ids(copy.deepcopy(m), X2)
    k = next(i for i, (kn, kid, *_) in enumerate(rows) if kn > 0 and kid != 0)
    a = run(m, X2)
    assert 60 <= k < 70 and m.co.ag_mixed and np.array_equal(a[:k], on2[:k]) and m.co.Gt[k:] == off2_m.co.Gt[k:] and max(m.co.ag_s[k:]) == 0.0
    assert not np.array_equal(a[:k], off2[:k])
    S = _stranger()
    s_off = run(_model_c(bed, None, person=1), S)
    for ex in ([0], [1], [0, 1, 2]):
        assert np.array_equal(run(_model_c(bed, dict(BED, exempt=ex), person=1), S), s_off)
    m = _model_c(bed, dict(BED, exempt=[0]))
    base = copy.deepcopy(m)
    run(m, S[:30])
    m.reset_state()
    assert m.co.ag_id is None and not m.co.ag_mixed and m._known_id is None and np.array_equal(run(m, X), off)
    c = copy.deepcopy(base)
    c.reset_state()
    assert np.array_equal(run(c, X), off)


def test_exempt_load_checks_and_builder(data, bed):
    from test_track2_insession import fitted
    from test_track2_v29 import V28_INS, _v29_model
    from track2 import proteus_package as pk
    W = bed[0]
    S = len(json.loads(str(W["config_json"]))["people"])
    for bad in ([S], [-1], [0.5], ["P04"], [True]):
        with pytest.raises(ValueError):
            _v29_model(W, agate=dict(A75, exempt=bad))
    assert _v29_model(W, agate=dict(A75, exempt=[1, 0, 1])).agate["exempt"] == [0, 1]
    assert "exempt" not in _v29_model(W, agate=dict(A75, exempt=[])).agate
    people = [str(p).split("/")[-1] for p in json.loads(str(W["config_json"]))["people"]]
    base = dict(views=["le", "tsg", "erp", "le_car"], router_view="le_car", insession=V28_INS)
    cfg = lambda W_: json.loads(str(W_["config_json"]))
    c = cfg(fitted(data, **base, agate=dict(A75)))                   # no list
    assert c["agate"] == A75 and "agate_exempt" not in c
    why = "the one person whose teacher is at chance on online windows"
    c = cfg(fitted(data, **base, agate=dict(A75, exempt={"people": [people[1], "P99"], "reason": why})))      # explicit list; P99 is not in this build
    assert c["agate"] == dict(A75, exempt=[1]) and c["agate_exempt"] == dict(people=[people[1]], indices=[1], reason=why, rule="explicit list",
                                                                           listed=[people[1], "P99"], not_in_this_build=["P99"])
    vals = {p: 0.3 + 0.01 * i for i, p in enumerate(people)}
    vals[people[2]], vals[people[0]] = 0.17, 0.2
    c = cfg(fitted(data, **base, agate=dict(A75, exempt={"statistic": "stream agreement as a stranger", "values": vals, "at_or_below": 0.2, "reason": why})))
    assert c["agate"]["exempt"] == [0, 2] and c["agate_exempt"]["people"] == [people[0], people[2]] and c["agate_exempt"]["rule"] == "stream agreement as a stranger <= 0.2"
    assert c["agate_exempt"]["values"] == vals and c["agate_exempt"]["reason"] == why
    c = cfg(fitted(data, **base, agate=dict(A75, exempt={"statistic": "x", "values": vals, "at_or_below": 0.1, "reason": why})))      # the rule exempts nobody
    assert "exempt" not in c["agate"] and c["agate_exempt"]["people"] == []
    for bad in ([people[0]], {"people": [people[0]]}, {"people": [], "reason": why}, {"people": [people[0]], "values": vals, "reason": why},
                {"statistic": "x", "values": {people[0]: 0.1}, "at_or_below": 0.2, "reason": why}, {"values": vals, "at_or_below": 0.2, "reason": why},
                {"statistic": "x", "values": vals, "reason": why}):
        with pytest.raises(ValueError):
            fitted(data, **base, agate=dict(A75, exempt=bad))
    with pytest.raises(ValueError):
        fitted(data, views=["le", "tsg"], router_view="le", agate=dict(A75))        # no order-robust heads
    d = pk.declarations(dict(agate=dict(A75, exempt={"people": ["P04"], "reason": why})))
    assert d["recognised_stream_opening"]["exemption_as_defined"] == {"people": ["P04"], "reason": why}
    assert pk.declarations(dict(agate=dict(A75)))["recognised_stream_opening"]["exempt_people"] == "none" and "recognised_stream_opening" not in pk.declarations({})


def test_builder_refuses_keys_the_inference_file_does_not_read(data, bed):
    """proteus_package.check_blocks: a key inside a configuration block that the inference file does not read (a typo, or a
    key of a later inference file such as agate.exempt on o-v31pa) stops the build; every block of the built packages passes."""
    import io
    import zipfile
    from test_track2_insession import fitted
    from test_track2_v29 import V28_INS
    from track2 import proteus_package as pk
    base = dict(views=["le", "tsg", "erp", "le_car"], router_view="le_car", insession=V28_INS)
    assert json.loads(str(fitted(data, **base, agate=dict(A75))["config_json"]))["agate"] == A75
    for bad in (dict(base, agate=dict(A75, gmn=0.5)), dict(base, wm={"w": 0.15, "gates": True}), dict(base, rec=dict(REC, sharpen=1.0)),
                dict(base, sf_recognise={"thr": 0.97, "nmin": 20, "route": True, "know": True})):
        with pytest.raises(ValueError, match="does not read"):
            fitted(data, **bad)
    with pytest.raises(ValueError, match="does not read"):
        pk.check_blocks({"rvh": {"lam": 0.3, "alpha": 0.15, "known": 1.0, "part": False}})
    with pytest.raises(ValueError, match="does not read"):
        pk.check_blocks({"rid": {"nb": True, "cs": 500.0, "partial": True}})
    with pytest.raises(ValueError, match="does not read"):
        pk.check_blocks({"sched": {"head": [0.0] * 7, "pkg": [1.0] * 7, "teach": [0.0] * 7, "deth": True}})
    pk.check_blocks({"agate": None, "wm": True, "rvh": {}})
    seen = 0
    for name in ("pnpl-proteus-gated-v29k", "pnpl-proteus-gated-v30", "pnpl-proteus-gated-v31", "pnpl-proteus-warmup-v30h"):
        fp = os.path.join(ROOT, "artifacts/track2", name, "weights.npz")
        if os.path.exists(fp):
            with np.load(fp, allow_pickle=False) as w:
                pk.check_blocks(json.loads(str(w["config_json"])))
            seen += 1
    if not seen:
        pytest.skip("no built package on this machine")

