"""gated-v29 / v29k: run-identity vector ("rid"), product schedule ("sched") and either-or recogniser ("rec") of the
PROTEUS stream model, against their reference implementations (track2/insession_stream23.RobustHeadsV29,
track2/runid_plain.rvec, track2/known4_rec.GaussRec, track2/known4_submission.py)."""

import copy
import json
import os

import numpy as np
import pytest

from track2 import proteus_package as pk
from track2 import proteus_submission as ps
from track2.proteus_submission import RobustHeadsX, StreamModel
from test_track2_insession import CH, FakePopX, data, fitted, model, run  # noqa: F401  (data is a fixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XH = [dict(view="osc", lam=0.3, alpha=0.3, norm="cz"), dict(view="sh", lam=0.3, alpha=0.15),
      dict(view="slow", lam=0.3, alpha=0.15, norm="cz")]
# the v28 heads' configuration (track2/reproduce.py "pnpl-proteus-gated-v28", insession) on the six-channel test bed
V28_HEADS = [dict(part="offdiag", lam=0.1, alpha=0.375), dict(part="diag", lam=0.3, alpha=0.15),
             dict(view="aug", part="offdiag", lam=0.3, alpha=0.3, known="off"),
             dict(view="erp", part="all", lam=1.0, alpha=0.15, known="off"),
             dict(view="tsgk", part="offdiag", lam=0.1, alpha=0.375), dict(view="tsgk", part="diag", lam=0.3, alpha=0.15)]
V28_INS = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.6, gate_lo=0.6, gate_width=0.3, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=V28_HEADS, xheads=XH, retro="gated", state_unscaled=True, xpart=4, back=0.5, back_iters=6, ocw=0.25,
               wmap=dict(rank=6, c=10.0), rank_k=4, known_teacher="prod", xknown=0.5, amp_guard=8.0)
REC = {"view": "le_car", "tau": [0.4, 0.5], "route": "or", "known": "or", "keep_sf": False, "deep_gate": False}


def sched_b():
    from track2.insession_stream23 import SCHED_B
    return {k: list(v) for k, v in SCHED_B.items()}


# ---------------------------------------------------------------- heads against the streaming reference (synthetic)

def _synthetic(seed, T=100):
    """A stream with run structure in the state vectors (so the order detector fires in recording order)."""
    from track2.insession_stream14 import sr_vector
    rng = np.random.default_rng(seed)
    dims, xd, sd, rd = dict(O=200, D=30, A=150, E=40, Ok=200, Dk=30), dict(osc=120, sh=150, slow=60), 50, 60
    y = rng.integers(3, size=T)
    rn = np.arange(T) // 25
    mu = {v: rng.normal(size=(3, n)) * 0.4 for v, n in {**dims, **xd}.items()}
    off = {v: rng.normal(size=(rn.max() + 1, n)) * 0.6 for v, n in xd.items()}
    S = (rng.normal(size=(rn.max() + 1, sd))[rn] + 0.3 * rng.normal(size=(T, sd))) * 12.0
    R = (rng.normal(size=(rn.max() + 1, rd))[rn] * 0.5 + 0.4 * rng.normal(size=(T, rd)))
    F = [{v: mu[v][y[i]] + rng.normal(size=n) + (0.5 * rn[i] if v in ("D", "Dk") else 0.) for v, n in dims.items()} for i in range(T)]
    XF = [{v: mu[v][y[i]] + off[v][rn[i]] + rng.normal(size=n) for v, n in xd.items()} for i in range(T)]
    P = rng.dirichlet(np.ones(3) * 2, size=(T, 2)) * 0.6 + 0.4 * np.eye(3)[y][:, None, :]
    P /= P.sum(-1, keepdims=True)
    S2 = [sr_vector(S[i], R[i]) for i in range(T)]
    wm = {v: (np.linalg.qr(rng.normal(size=(dims[v], 8)))[0], rng.uniform(0.2, 0.8, size=8)) for v in ("O", "D", "E")}
    return dict(T=T, F=F, XF=XF, S=S, S2=S2, P=P, wm=wm, rng=rng)


HCFG = dict(gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, known_shrink=0.6, gate_lo=0.6, gate_width=0.3,
            state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05, retro="gated", xpart=4, back=0.5, back_iters=6,
            ocw=0.25, known_teacher="prod", xknown=0.5, xheads=XH)
HEADS = [("O", None, dict(lam=0.1, alpha=0.375)), ("D", np.ones(30, bool), dict(part="diag", lam=0.3, alpha=0.15)),
         ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off")),
         ("Ok", None, dict(lam=0.1, alpha=0.375)), ("Dk", np.ones(30, bool), dict(part="diag", lam=0.3, alpha=0.15))]
# option name -> (production: cfg additions, rid, sched; reference: keyword arguments of RobustHeadsV29)
OPTS = {
    "rid": (dict(), True, False, dict(rid=True)),
    "sched": (dict(), None, True, dict(sched=True)),
    "v29": (dict(), True, True, dict(rid=True, sched=True)),
    "v29 dict": (dict(), dict(nb=True, part=True, cs=500.0), True, dict(rid=True, sched=True)),
    "part_known_off": (dict(), dict(part_known_off=True), True, dict(rid=True, rid_part_known_off=True, sched=True)),
    "known_off": (dict(), dict(known_off=True), False, dict(rid=True, rid_known_off=True)),
    "nb only": (dict(), dict(part=False), False, dict(rid=True, rid_part=False)),
    "part only": (dict(), dict(nb=False), False, dict(rid=True, rid_nb=False)),
    "gated": (dict(zg=5.0), dict(gate=True), "det", dict(zg=5.0, rid=True, rid_gate=True, sched="det")),
    "gated, balancing only": (dict(zg=5.0), dict(gate=True, part=False), False, dict(zg=5.0, rid=True, rid_gate=True, rid_part=False)),
}


def _pair(opt, wm):
    """(production heads, reference heads) for an option of OPTS."""
    from track2 import insession_stream15 as ref15
    from track2 import insession_stream23 as ref23
    extra, rid, sched, rk = OPTS[opt]
    sb = sched_b()
    psched = None if not sched else ({**sb, "det": True} if sched == "det" else sb)
    rk = dict(rk)
    if "sched" in rk:
        rk["sched"] = dict(ref23.SCHED_B, det=True) if rk["sched"] == "det" else ref23.SCHED_B
    mine = RobustHeadsX({**HCFG, **extra}, HEADS, wmap={0: wm["O"], 1: wm["D"], 3: wm["E"], 4: wm["O"], 5: wm["D"]}, rid=rid, sched=psched)
    ref = ref23.RobustHeadsV29(bal_step=0.05, wmap=ref15.two_view_wmap(wm), **{**ref23.V28, **rk})
    return mine, ref


@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("gate", ["stranger", "mixed", "recognised"])
@pytest.mark.parametrize("opt", list(OPTS))
def test_v29_heads_match_reference(opt, gate, order):
    """RobustHeadsX with rid / sched (and their switches) == track2/insession_stream23.RobustHeadsV29 to 1e-9, for
    unrecognised, partly recognised and recognised streams, in recording order and under a random permutation."""
    d = _synthetic(7)
    T, rng = d["T"], d["rng"]
    G = {"stranger": np.zeros(T), "mixed": rng.uniform(0.3, 1.0, size=T), "recognised": np.ones(T)}[gate]
    o = np.arange(T) if order == "chrono" else np.random.default_rng(11).permutation(T)
    mine, ref = _pair(opt, d["wm"])
    a = np.array([mine.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], d["XF"][i], state2=d["S2"][i]) for i in o])
    b = np.array([ref.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], d["XF"][i], state2=d["S2"][i]) for i in o])
    assert np.isfinite(a).all() and np.abs(a - b).max() < 1e-9
    if order == "chrono":       # the hard gate of the "gated" options is exercised: the detector passes it in recording order
        assert mine.z >= 5.0
    else:
        assert mine.z < 5.0


def test_v29_options_off_are_the_v28_heads_bit_for_bit():
    """rid / sched absent, None or False: the outputs equal those of the heads without the arguments, bit for bit, and
    the v28 reference (insession_stream12.RobustHeadsV27 with SPEC_2V) to 1e-9."""
    from track2 import insession_stream12 as ref12
    from track2 import insession_stream15 as ref15
    d = _synthetic(3, T=70)
    wmap = {0: d["wm"]["O"], 1: d["wm"]["D"], 3: d["wm"]["E"], 4: d["wm"]["O"], 5: d["wm"]["D"]}
    G = d["rng"].uniform(0.3, 1.0, size=d["T"])
    outs = []
    for kw in (dict(), dict(rid=None, sched=None), dict(rid=False, sched={})):
        h = RobustHeadsX(HCFG, HEADS, wmap=wmap, **kw)
        outs.append(np.array([h.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], d["XF"][i]) for i in range(d["T"])]))
    assert np.array_equal(outs[0], outs[1]) and np.array_equal(outs[0], outs[2])
    ref = ref12.RobustHeadsV27(bal_step=0.05, spec=ref15.SPEC_2V, wmap=ref15.two_view_wmap(d["wm"]), **ref12.RECOMMENDED_V27)
    b = np.array([ref.step(d["F"][i], d["S"][i], d["P"][i, 0], d["P"][i, 1], G[i], d["XF"][i]) for i in range(d["T"])])
    assert np.abs(outs[0] - b).max() < 1e-9


def test_v29_heads_need_the_second_state_vector():
    d = _synthetic(3, T=20)
    h = RobustHeadsX(HCFG, HEADS, rid=True)
    with pytest.raises(ValueError):
        h.step(d["F"][0], d["S"][0], d["P"][0, 0], d["P"][0, 1], 0., d["XF"][0])


RECORDED = [("LOSO-P09", "chrono", 0), ("LOSO-P03", "shuffle", 1), ("S1k2", "shuffle", 0), ("S1k2", "chrono", 0),
            ("LOSO-P10", "runshuffle", 2)]


@pytest.mark.parametrize("fold,mode,seed", RECORDED)
def test_v29_heads_match_reference_on_recorded_streams(fold, mode, seed):
    """The same on recorded streams of the real fold packages (strangers and recognised sessions; recording order,
    random permutation, runs shuffled), replayed from their Gram matrices as in the reference's own self-test.
    Skipped where the recordings are not on the machine."""
    if not os.path.isdir(ROOT + "/.cache/track2/runid/q-spd1-t05"):
        pytest.skip("recorded streams are not on this machine")
    from track2 import insession_stream15 as ref15
    from track2 import insession_stream23 as ref23
    from track2.insession_stream8 import XSPEC
    try:
        from track2.stack_v29_lib import prep
        ss, _ = prep(fold, mode, seed, emb="q-spd1-t05")
    except (FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"recorded streams are not on this machine: {e!r}")
    HV, XV = ("O", "D", "A", "E", "Ok", "Dk"), ("osc", "sh", "slow")
    xs0 = {k: (l, a, "") for k, (l, a, n) in XSPEC.items()}          # the recorded x views are already normalised
    xh = [dict(view=k, lam=l, alpha=a) for k, (l, a, n) in XSPEC.items()]
    rng = np.random.default_rng(0)

    def surrogate(G):
        ev, U = np.linalg.eigh(G)
        return U * np.sqrt(np.maximum(ev, 0))                         # vectors with the same Gram matrix

    worst, gates = 0.0, []
    for s in ss[:2]:
        n = len(s["p"])
        cs, cd = np.sqrt(n / s["nS"]), np.sqrt(n / s["nD"])           # the detector divides squared distances by the vector length
        F = {v: surrogate(s["G"][v]) for v in HV + XV + ("S", "SR")}
        wm = {v: (np.linalg.qr(rng.normal(size=(n, 8)))[0], rng.uniform(0.3, 0.9, 8)) for v in "ODE"}
        full = np.ones(n, bool)
        heads = [("O", None, dict(lam=0.1, alpha=0.375)), ("D", full, dict(part="diag", lam=0.3, alpha=0.15)),
                 ("A", None, dict(lam=0.3, alpha=0.3, known="off")), ("E", None, dict(lam=1.0, alpha=0.15, known="off")),
                 ("Ok", None, dict(lam=0.1, alpha=0.375)), ("Dk", full, dict(part="diag", lam=0.3, alpha=0.15))]
        mine = RobustHeadsX({**HCFG, "xheads": xh}, heads, wmap={0: wm["O"], 1: wm["D"], 3: wm["E"], 4: wm["O"], 5: wm["D"]},
                            rid=True, sched=sched_b())
        ref = ref23.RobustHeadsV29(bal_step=0.05, wmap=ref15.two_view_wmap(wm), **{**ref23.RECOMMENDED_V29, "xspec": xs0})
        T3 = s["teachers"]["t3"]
        for i in range(n):
            a = ({v: F[v][i] * (cd if v == "D" else 1.0) for v in HV}, F["S"][i] * cs, s["p"][i], T3[i], s["gate"][i], {v: F[v][i] for v in XV})
            worst = max(worst, float(np.abs(mine.step(*a, state2=F["SR"][i]) - ref.step(*a, state2=F["SR"][i])).max()))
        gates.append(float(np.mean(mine.Gt)))
    assert worst < 1e-9, worst
    assert (max(gates) > 0.5) == (fold == "S1k2")                    # recognised sessions really ran with the gate open


# ---------------------------------------------------------------- run-identity vector

def _rid_arrays(n_ch, rng):
    """Synthetic encoder weights in the layout of track2/runid_plain.export_plain (any channel count)."""
    iu = np.triu_indices(n_ch)
    t = np.arange(65) - 32
    h = np.cos(2 * np.pi * 48 / 120 * t) * np.hanning(65) / 16 + 0.01 * rng.normal(size=65)
    A = rng.normal(size=(n_ch, n_ch)) * 0.2 + np.eye(n_ch)
    w, U = np.linalg.eigh(A @ A.T)
    return dict(h=h, scale=np.float64(10.0), shrink=np.float64(0.0006), isq=(U / np.sqrt(w)) @ U.T * 3.0,
                mu=rng.normal(size=len(iu[0])) * 0.3, sd=np.float64(0.8),
                wgt=np.where(iu[0] == iu[1], 0.7, 1.0) * 0.21, sq2=np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)))


def _as_R(W):
    return dict(h=np.asarray(W["h"], np.float32), scale=float(W["scale"]), shrink=float(W["shrink"]), isq=np.asarray(W["isq"], np.float64),
                mu=np.asarray(W["mu"], np.float64), sd=float(W["sd"]), wgt=np.asarray(W["wgt"], np.float64),
                sq2=np.asarray(W["sq2"], np.float64), iu=np.triu_indices(len(W["isq"])))


def test_runid_vector_matches_reference_synthetic_weights():
    from track2 import runid_plain
    rng = np.random.default_rng(1)
    W = _rid_arrays(41, rng)
    X = (rng.normal(size=(40, 41, 480)) * 12).astype(np.float32)
    X[5] *= 8.0
    X[6] = 0.0
    X[7] = 3.0
    for x in X:
        ref = runid_plain.rvec(x, W)
        for xin in (x, x.astype(np.float64)):       # the model hands the window over as float64
            assert np.array_equal(ps.runid_vector(xin, _as_R(W)), ref)
        assert np.isfinite(ref).all() and ref.shape == (861,)


def test_runid_vector_matches_reference_shipped_encoder():
    """The all-people encoder of the package (when on this machine) on random and, when present, released windows."""
    import torch
    from track2 import runid_plain
    path = ROOT + "/.cache/track2/runid/q-spd1-t05/ALL.pt"
    if not os.path.exists(path):
        pytest.skip("encoder not on this machine")
    W = runid_plain.export_plain(torch.load(path, map_location="cpu", weights_only=False))
    rng = np.random.default_rng(2)
    X = (rng.normal(size=(20, 41, 480)) * 15).astype(np.float32)
    npz = ROOT + "/data/track2/official/proteus_windows_uv.npz"
    if os.path.exists(npz):
        from track2.deep_common import load
        Xr = load()[0]
        X = np.concatenate([X, np.asarray(Xr[rng.choice(len(Xr), 60, replace=False)], np.float32)])
    worst = max(float(np.abs(ps.runid_vector(np.asarray(x, np.float64), _as_R(W)) - runid_plain.rvec(x, W)).max()) for x in X)
    assert worst < 1e-9, worst


def _blob(n_ch=41, seed=4):
    """A torch blob in the format of track2/runid_modal.py / runid_net.export (one-filter 'spd' / 'eye' encoder)."""
    import torch
    rng = np.random.default_rng(seed)
    A = _rid_arrays(n_ch, rng)
    return dict(cfg=dict(kind="spd", head="eye", bands=[[38, 58]], scale=10.0),
                state={"temp.weight": torch.as_tensor(A["h"], dtype=torch.float32).reshape(1, 1, 1, -1), "dw": torch.tensor([-0.3]),
                       "bw": torch.tensor([0.2]), "out_scale": torch.tensor(0.9), "log_shrink": torch.tensor(float(np.log(0.0006)))},
                isq=torch.as_tensor(A["isq"], dtype=torch.float64).reshape(1, 1, n_ch, n_ch),
                mu=torch.as_tensor(rng.normal(size=(1, n_ch * (n_ch + 1) // 2)) * 0.3, dtype=torch.float32), sd=torch.tensor([[0.8]]))


def test_builder_ships_the_encoder_and_the_model_uses_it(tmp_path):
    """proteus_package.fit with cfg "rid" (41 channels): rid_* == runid_plain.export_plain of the blob, the config
    records the source, and the vector the model hands to the heads == sr_vector(state, rvec(window))."""
    import torch
    from track2 import runid_plain
    from track2.insession_stream8 import state_vector_unscaled
    from track2.insession_stream14 import sr_vector
    real = ROOT + "/.cache/track2/runid/q-spd1-t05/ALL.pt"
    path = str(tmp_path / "enc.pt")
    blob = torch.load(real, map_location="cpu", weights_only=False) if os.path.exists(real) else _blob()
    torch.save(blob, path)
    Wp = runid_plain.export_plain(blob)
    rng = np.random.default_rng(5)
    ch = [f"E{i}" for i in range(41)]
    n = 48
    X = (rng.normal(size=(n, 41, 480)) * 10).astype(np.float32)
    meta = dict(subject=np.array(["P01"] * (n // 2) + ["P02"] * (n // 2)), session=np.array(["1"] * n),
                run=np.array([str(1 + (i % (n // 2)) // 12) for i in range(n)]), start=np.arange(n, dtype=float), y=np.arange(n) % 3)
    ins = dict(view="tsg", gamma=4.0, beta=3.0, min_n=12, t_full=90.0, sinkhorn=8, teacher="pop", co=True, robust=True,
               known_shrink=0.6, gate_lo=0.6, gate_width=0.3, state_k=10, auto=True, z0=2.0, z1=4.0, auto_bal_step=0.05,
               heads=[dict(part="offdiag", lam=0.1, alpha=0.75), dict(part="diag", lam=0.3, alpha=0.3)],
               xheads=XH, retro="gated", state_unscaled=True, xpart=4)
    cfg = dict(views=["le", "tsg"], router_view="le", w_max=0.5, C_router=0.01, deep_w=0., insession=ins, rid=path, sched=sched_b())
    W = pk.fit(X, meta, np.arange(n), 120., ch, cfg, log=lambda *a: None)
    for k, v in Wp.items():
        assert np.array_equal(W[f"rid_{k}"], np.asarray(v, np.float64)), k
    c = json.loads(str(W["config_json"]))
    assert c["rid"] == {"nb": True, "part": True, "cs": 500.0} and c["rid_source"] == path and c["sched"] == sched_b()
    m = StreamModel(W, dict(sfreq=120., n_chans=41, n_times=480, n_classes=3, device="cpu"))
    m.pop = FakePopX()
    seen = []
    real_step = m.co.step.__func__

    def spy(self, *a, **k):
        seen.append((np.array(a[1]), np.array(k["state2"])))
        return real_step(self, *a, **k)

    P = []
    for i in range(30):
        m.co.step = spy.__get__(m.co)
        P.append(m.decision(X[i:i + 1])[0])
    assert np.isfinite(np.array(P)).all() and not m._ins_fail and len(seen) == 30
    for i in (0, 9, 29):
        x = np.asarray(X[i], np.float64)
        st = state_vector_unscaled(x, W["state_ref_isqrt"], W["state_sd"])
        assert np.allclose(seen[i][0], st, atol=1e-9)
        assert np.abs(seen[i][1] - sr_vector(st, runid_plain.rvec(x, Wp))).max() < 1e-9


# ---------------------------------------------------------------- whole model on the six-channel test bed

def _add_rid(W, seed=9):
    W = dict(W)
    A = _rid_arrays(len(CH), np.random.default_rng(seed))
    W.update({f"rid_{k}": np.asarray(v, np.float64) for k, v in A.items()})
    return W, A


class FakeQ:
    """Stands in for PCond2Branch (person-conditioned networks): deterministic outputs from the raw window; its person
    classifier names `person` on the windows where the first channel's mean is positive, another person otherwise."""
    keys = ("S", "F")

    def __init__(self, S, person):
        self.S, self.person, self.ext_gate, self.seen_ext = S, person, None, []

    def reset_state(self):
        self.seen_ext = []

    def align(self, raw):
        self.raw = np.asarray(raw, np.float64)
        self.seen_ext.append(self.ext_gate)

    def step_sf(self):
        x = self.raw
        v = np.abs(x[:3]).mean(1) + 0.1
        w = (x[:3] ** 2).mean(1) + 0.1
        top = self.person if x[0, :240].mean() > -0.02 else (self.person + 1) % self.S
        self.post_sf = np.full(self.S, 0.1 / (self.S - 1))
        self.post_sf[top] = 0.9
        self.g_sf = float(np.clip(0.5 + 4.0 * x[1, :120].mean(), 0., 1.))
        return v / v.sum(), w / w.sum()


def _v29_model(W, cls=StreamModel, person=0, sf=True, **cfg_update):
    """Model with the fake teacher and fake person-conditioned networks, so the v15 composition path (the recogniser's
    routing and the heads' recognition gate) runs on the test bed."""
    W = dict(W)
    cfg = json.loads(str(W["config_json"]))
    cfg.update(cfg_update)
    W["config_json"] = np.array(json.dumps(cfg))
    m = cls(W, dict(sfreq=120., n_chans=len(CH), n_times=480, n_classes=3, device="cpu"))
    m.cfg.update(deep_w=0., fbc_w=0.25, pcond2_agree=True)
    if sf:
        m.cfg["sf_recognise"] = {"thr": 0.5, "nmin": 5, "route": True, "known": True}
    m.pop = FakePopX()
    m.pcond2 = FakeQ(m.S, person)
    m.reset_state()
    return m


@pytest.fixture(scope="module")
def bed(data):
    """v28 heads + recogniser weights on the six-channel data, plus synthetic encoder weights."""
    W = fitted(data, views=["le", "tsg", "erp", "le_car"], router_view="le_car", insession=V28_INS, rec=REC, sched=sched_b())
    W, A = _add_rid(W)
    cfg = json.loads(str(W["config_json"]))
    cfg["rid"] = {"nb": True, "part": True, "cs": 500.0}
    W["config_json"] = np.array(json.dumps(cfg))
    return W, A


def _stranger(seed=21, n=60):
    rng = np.random.default_rng(seed)
    mix = np.eye(len(CH)) * 2.5 + 0.9 * rng.normal(size=(len(CH), len(CH)))
    X = []
    for _ in range(n):
        y = int(rng.integers(3))
        x = rng.normal(size=(len(CH), 480))
        x[y] += np.sin(2 * np.pi * (8 + 4 * y) * np.arange(480) / 120)
        X.append(mix @ x)
    return np.array(X, np.float32)


@pytest.mark.parametrize("order", ["chrono", "permuted"])
@pytest.mark.parametrize("stream", ["recognised", "stranger"])
def test_v29_model_matches_reference_heads(data, bed, monkeypatch, stream, order):
    """Whole model with rid + sched (+ rec for the recognition gate): the output == RobustHeadsV29(RECOMMENDED_V29)
    fed with the model's own head views, the package posterior, the teacher, the recorded recognition gate and
    sr_vector(state, runid_plain.rvec(window)); recognised and unrecognised streams, two delivery orders."""
    from track2 import insession_stream8 as ref8
    from track2 import insession_stream15 as ref15
    from track2 import insession_stream23 as ref23
    from track2 import runid_plain
    from track2.insession_stream14 import sr_vector
    W, A = bed
    X = data[0][:60] if stream == "recognised" else _stranger()
    if order == "permuted":
        X = X[np.random.default_rng(3).permutation(len(X))]
    raw_model = _v29_model(W, insession=None, bal_step=0., rid=None, sched=None)      # the package posterior before the heads
    P_raw = run(raw_model, X)
    m = _v29_model(W)
    F, P_ins, Kn = [], [], []
    for i in range(len(X)):
        P_ins.append(m.decision(X[i:i + 1])[0])
        F.append({k: v.copy() for k, v in m._ins_feats.items()})
        Kn.append(m._known)
    assert not m._ins_fail and m.co.rid and m.co.sched is not None
    assert (np.mean(Kn) > 0.5) == (stream == "recognised")
    iu = np.triu_indices(len(CH))
    dg = np.tile(iu[0] == iu[1], 7)
    iu2 = np.triu_indices(2 * len(CH))
    dg2 = np.tile(iu2[0] == iu2[1], 3)
    wm = {"O": (W["wmap_V_0"], W["wmap_a_0"]), "D": (W["wmap_V_1"], W["wmap_a_1"]), "E": (W["wmap_V_3"], W["wmap_a_3"])}
    ref = ref23.RobustHeadsV29(bal_step=0.05, wmap=ref15.two_view_wmap(wm), **ref23.RECOMMENDED_V29)
    monkeypatch.setattr(runid_plain, "IU", iu)        # the reference's index is written for 41 channels
    pop = FakePopX()
    out = np.empty_like(P_raw)
    for i in range(len(X)):
        f = {"O": F[i]["tsg"][~dg], "D": F[i]["tsg"][dg], "A": F[i]["aug"][~dg2], "E": F[i]["erp"],
             "Ok": F[i]["tsgk"][~dg], "Dk": F[i]["tsgk"][dg]}
        x = np.asarray(X[i], np.float64)
        st = ref8.state_vector_unscaled(x, W["state_ref_isqrt"], W["state_sd"])
        tp = pop.step_raw(x)["fused"]
        out[i] = ref.step(f, st, P_raw[i], tp / tp.sum(), Kn[i], pop.feats, state2=sr_vector(st, runid_plain.rvec(x, A)))
    assert np.abs(out - np.array(P_ins)).max() < 1e-8


def test_new_keys_absent_or_null_are_bit_identical(data, bed):
    """rid / sched / rec absent == null == a package that never had the weights: the v28 arithmetic."""
    W, _ = bed
    X = data[0][:50]
    c0 = json.loads(str(W["config_json"]))
    W0 = {k: v for k, v in W.items() if not k.startswith(("rid_", "rec_"))}
    W0["config_json"] = np.array(json.dumps({k: v for k, v in c0.items() if k not in ("rid", "sched", "rec")}))
    a = run(_v29_model(W0), X)
    b = run(_v29_model(W, rid=None, sched=None, rec=None), X)
    assert np.array_equal(a, b)
    full = run(_v29_model(W), X)
    assert not np.array_equal(a, full)
    for off in ("rid", "sched", "rec"):                       # each key switches its own ingredient
        assert not np.array_equal(run(_v29_model(W, **{off: None}), X), full), off


def test_recogniser_weights_and_gate_match_reference(data, bed):
    """Builder: rec_* == track2/known4_fit.rec_weights on the training windows' router view. Model: per window the
    recogniser's person, ratio and gate == track2/known4_rec.GaussRec.stream_nn on the same features."""
    from track2.known4_fit import pow_index, rec_weights
    from track2.known4_rec import GaussRec
    W, _ = bed
    X, meta = data
    F = pk.raw_features(X, 120., ["le_car"], {})["le_car"]
    rw, people = rec_weights(F, meta["subject"], meta["session"], meta["run"].astype(int), n_ch=len(CH))
    assert people == json.loads(str(W["config_json"]))["people"]
    for k, v in rw.items():
        assert np.allclose(W[k], v, rtol=1e-9, atol=1e-12), k
    assert W["rec_idx"].dtype == np.int64
    idx = pow_index(F.shape[1], len(CH))
    rec = GaussRec(k=min(100, len(idx))).fit(F[:, idx].astype(np.float64), meta["subject"], meta["session"], meta["run"].astype(int))
    seen = set()
    for name, S, person in (("P02 again", X[60:120][::-1], 1), ("stranger", _stranger(), None)):
        m = _v29_model(W, rid=None, sched=None, insession=None)
        got = []
        for i in range(len(S)):
            m.decision(S[i:i + 1])
            got.append((m._rec_top, m._rec_ratio, m._rec_gate))
        # the model computes its views from the float64 window, one window at a time
        nn = rec.stream_nn(rec.project(pk.raw_features(S.astype(np.float64), 120., ["le_car"], {})["le_car"][:, idx]))
        gate = np.clip((0.5 - nn["ratio"]) / 0.1, 0, 1)
        gate[0] = 0.0
        assert [g[0] for g in got] == nn["top"].tolist(), name
        dr, dgate = np.abs(np.array([g[1] for g in got]) - nn["ratio"]), np.abs(np.array([g[2] for g in got]) - gate)
        print(name, "max |ratio - reference| %.1e (relative %.1e), max |gate - reference| %.1e" % (dr.max(), (dr / np.maximum(nn["ratio"], 1e-6)).max(), dgate.max()))
        assert (dr <= 1e-9 * np.maximum(1.0, nn["ratio"])).all() and dgate.max() < 1e-8, name
        seen.update(np.round([g[2] for g in got[1:]], 6).tolist())
        if person is not None:
            assert got[-1][0] == person and got[-1][2] == 1.0    # a released person is named and the gate is open
    assert 0.0 in seen and 1.0 in seen                           # both states of the gate were compared


@pytest.mark.parametrize("variant", ["or", "rec", "or + deep_gate", "or + keep_sf"])
@pytest.mark.parametrize("stream", ["recognised", "other person named by the networks", "stranger"])
def test_recogniser_port_equals_the_known4_reference_file(data, bed, variant, stream):
    """The six replacements of track2/known4_patch.py in the production file: with cfg "rec" the model's outputs and
    its recognition gate equal track2/known4_submission.py (the patch's own output) answer for answer, through the
    v15 composition (routing, heads' gate, sf_recognise, deep gate)."""
    from track2 import known4_submission as k4
    W, _ = bed
    X = {"recognised": data[0][:60], "other person named by the networks": data[0][120:180], "stranger": _stranger()}[stream]
    rc = {"or": REC, "rec": {**REC, "route": "rec", "known": "rec x deep"}, "or + deep_gate": {**REC, "deep_gate": True},
          "or + keep_sf": {**REC, "keep_sf": True}}[variant]
    person = {"recognised": 0, "other person named by the networks": 0, "stranger": 1}[stream]
    out = []
    for cls in (StreamModel, k4.StreamModel):
        m = _v29_model(W, cls=cls, person=person, rid=None, sched=None, rec=rc)
        if cls is k4.StreamModel:
            m.pop = FakePopX()
        P, Kn = [], []
        for i in range(len(X)):
            P.append(m.decision(X[i:i + 1])[0])
            Kn.append((m._known, m._rec_gate, m._rec_top, m._sf_person))
        out.append((np.array(P), Kn, list(m.pcond2.seen_ext)))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1] == out[1][1] and out[0][2] == out[1][2]
    if variant == "or + deep_gate":
        assert any(g is not None for g in out[0][2])


OPENINGS = ["zeros", "constant", "repeated", "repeated30", "nan", "loud7", "loud9", "tiny"]


@pytest.mark.parametrize("opening", OPENINGS)
def test_v29_survives_degenerate_openings(data, bed, opening):
    """The stress cases that bit earlier versions, with rid + sched + rec on: 12 identical opening windows (flat,
    constant, one window repeated, non-finite), identical non-zero windows, a window near and beyond 8x the median
    amplitude. Every output is finite, the real windows that follow are decoded, and the new keys never cost the
    in-session heads where the v28 configuration keeps them."""
    W, _ = bed
    X = data[0]
    lead = {"zeros": np.zeros_like(X[:12]), "constant": np.full_like(X[:12], 7.0), "repeated": np.repeat(X[3:4], 12, axis=0),
            "repeated30": np.repeat(X[8:9], 30, axis=0), "nan": np.full_like(X[:12], np.nan), "loud7": X[:12], "loud9": X[:12],
            "tiny": X[:12] * 1e-6}[opening]
    S = np.concatenate([lead, X[:60]]).copy()
    if opening in ("loud7", "loud9"):
        S[40] *= 7.0 if opening == "loud7" else 9.0
    res = {}
    for name, kw in (("v29k", {}), ("v28", dict(rid=None, sched=None, rec=None))):
        m = _v29_model(W, **kw)
        P = run(m, S)
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6), name
        assert len(set(P[len(lead):].argmax(1).tolist())) > 1, name
        res[name] = (m._ins_fail, m.co.t)
    assert res["v29k"] == res["v28"], res                    # same windows reach the heads, same fallback state
    if opening in ("repeated", "repeated30", "loud7", "loud9"):
        assert not res["v29k"][0]
    if opening == "loud9":
        assert res["v29k"][1] == len(S) - 1                  # the extreme window never reached the heads


def test_v29_state_resets_between_streams(data, bed):
    """Stream A, reset, stream B == stream B alone, bit for bit (heads, second state store, recogniser, teacher), with
    reset_state() and with the worker's deepcopy + reset_state()."""
    W, _ = bed
    A, B = data[0][:60], data[0][60:120][::-1].copy()
    alone = run(_v29_model(W, person=1), B)
    m = _v29_model(W, person=1)
    base = copy.deepcopy(m)
    run(m, A)
    assert m.co.t == len(A) and m._rec_n == len(A) and len(m.co.ss2) == len(A)
    m.reset_state()
    assert m.co.t == 0 and m._rec_n == 0 and m.co.S2a == [None] and m._rec_gate is None and not m.co.ss2
    assert np.array_equal(run(m, B), alone)
    for _ in range(2):                                       # the worker: one deep copy of the loaded model per stream
        c = copy.deepcopy(base)
        c.reset_state()
        run(c, A[:20])
        c = copy.deepcopy(base)
        c.reset_state()
        assert np.array_equal(run(c, B), alone)


@pytest.mark.parametrize("fault", ["raises", "nan"])
def test_failure_in_the_run_identity_vector_falls_back_to_the_package(data, bed, monkeypatch, fault):
    """A numerical failure or a non-finite value in the run-identity vector hands the rest of the stream to the
    package, exactly as a failure in the heads does."""
    W, _ = bed
    X = data[0][:40]
    calls = {"n": 0}
    real = ps.runid_vector

    def flaky(x, R):
        calls["n"] += 1
        if calls["n"] == 15:
            if fault == "raises":
                raise np.linalg.LinAlgError("Eigenvalues did not converge")
            return np.full_like(real(x, R), np.nan)
        return real(x, R)

    monkeypatch.setattr(ps, "runid_vector", flaky)
    m = _v29_model(W)
    P = run(m, X)
    base = run(_v29_model(W, insession=None, bal_step=0., rid=None, sched=None), X)
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0) and m._ins_fail and calls["n"] == 15
    assert np.allclose(P[14:], base[14:] / base[14:].sum(1, keepdims=True), atol=1e-12)     # the package answers alone


def test_recogniser_failure_closes_its_gate(data, bed):
    """Non-finite recogniser input: the gate stays closed and the stream goes on (the package's own recognition acts)."""
    W, _ = bed
    Wb = dict(W)
    Wb["rec_sd"] = np.zeros_like(W["rec_sd"])                # division by zero -> non-finite profile
    with np.errstate(all="ignore"):
        m = _v29_model(Wb)
        P = run(m, data[0][:30])
    assert np.isfinite(P).all() and m._rec_gate == 0.0


def test_load_checks_for_the_new_weights(data, bed):
    W, _ = bed
    with pytest.raises((KeyError, ValueError)):
        _v29_model({k: v for k, v in W.items() if not k.startswith("rid_")})
    with pytest.raises((KeyError, ValueError)):
        _v29_model({k: v for k, v in W.items() if not k.startswith("rec_")})
