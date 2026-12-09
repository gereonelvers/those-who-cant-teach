"""spread-big (reports/track2/spread-big.md): bold teacher-weight candidates on the v32sa composition, in lock-step against
the unchanged gated-v31 composition. Imports track2/spread_lib.py, track2/v32s_lib.py and track2/v31_pexp_lib.py and edits
none of them; nothing in the package is changed on disk.

Arms (every one a change of an arm copy only, applied after deepcopy and before reset_state):
  N0    null: spread_lib.make_arm(..., "N0") (the package's own mix of the base copy's read-outs; must equal base bit for bit)
  Sma   proof only: spread_lib.make_arm(..., "Sma") (= V with the fixed opening instead of A50)
  V     v32sa: teacher alignment prior ea_k0 5 + X6 for unrecognised streams + opening A50 (agate lo 0.15, hi 0.277,
        gmin 0.5; t_min, c, exemption [P04] and latch as shipped)
  T3 / T4 / T6   V + the schedule's teacher term (sched "teach", seven knots) x 3 / x 4 / x 6
  T4H7  V + teacher term x 4 + the schedule's head term (sched "head", seven knots) x 0.7
  T10   V + teacher term x 10 (added after the proof run, see the report)
"""
import copy
import time

import numpy as np

from track2 import spread_lib as SP
from track2 import v32s_lib as V

EA_K0 = 5.0
A50 = dict(lo=0.15, hi=0.277, gmin=0.5)
# arm -> (teacher multiplier, head multiplier)
CAND = {"V": (1.0, 1.0), "T3": (3.0, 1.0), "T4": (4.0, 1.0), "T6": (6.0, 1.0), "T4H7": (4.0, 0.7), "T10": (10.0, 1.0)}
ARMS = ["N0", "V", "T3", "T4", "T6", "T4H7", "T10"]


def make_arm(model, Q0, arm):
    if arm in SP.ARMS:
        return SP.make_arm(model, Q0, arm)
    tm, hm = CAND[arm]
    m = copy.deepcopy(model)
    if tm != 1.0 or hm != 1.0:
        sc = dict(m.cfg["sched"])
        sc["teach"] = [float(v) * tm for v in sc["teach"]]
        sc["head"] = [float(v) * hm for v in sc["head"]]
        m.cfg = dict(m.cfg, sched=sc)
    assert m.pop is not model.pop
    m.pop.ea_k0 = EA_K0
    if m.agate is None:
        raise ValueError("A50 needs the package's agate")
    m.agate = dict(m.agate, **A50)
    m.reset_state()
    V.install_arm2(m, Q0, None, "X6")
    return m


def describe(model, m):
    d = SP.describe(model, m)
    d["head"] = [round(float(v), 6) for v in m.co.sched[0]] if m.co.sched is not None else None
    d["head_base"] = [round(float(v), 6) for v in model.co.sched[0]] if model.co.sched is not None else None
    return d


def stream_lockstep(model, mod, X, arms):
    """One stream (X: (n, C, T) in delivery order). Returns ({"base": P, arm: P}, info)."""
    import torch
    from track2 import v31_pexp_lib as L
    m0 = copy.deepcopy(model)
    m0.reset_state()
    Q0 = m0.pcond2
    L.install_base(Q0)
    copies = {a: make_arm(model, Q0, a) for a in arms}
    desc = {a: describe(m0, m) for a, m in copies.items()}
    out = {k: np.empty((len(X), m0.K)) for k in ["base", *copies]}
    sec = {k: 0. for k in ["base", *copies]}
    hg = {k: 0 for k in ["base", *copies]}
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    rec_open = 0
    with torch.inference_mode():
        for i in range(len(X)):
            Xp = m0._prepare(X[i:i + 1])
            F = mod.block_features(Xp, m0.sfreq, m0.views, m0.ts_isqrt, m0.threads)
            feats = {b: F[b][0] for b in m0.views}
            Q0._pexp = {}
            t0 = time.perf_counter()
            out["base"][i] = m0.step({b: v.copy() for b, v in feats.items()}, Xp[0])
            sync()
            sec["base"] += time.perf_counter() - t0
            rec_open += int(m0._rec_gate is not None and float(m0._rec_gate) > 0)
            for a, m in copies.items():
                t0 = time.perf_counter()
                out[a][i] = m.step({b: v.copy() for b, v in feats.items()}, Xp[0])
                sync()
                sec[a] += time.perf_counter() - t0
    for a, m in [("base", m0), *copies.items()]:
        gt = getattr(m.co, "Gt", None) or []
        hg[a] = int(sum(1 for g in gt if g > 0))          # windows with the heads' gate open (recognised path)
    info = dict(sec={k: round(v, 3) for k, v in sec.items()}, desc=desc, base_ea_k0=float(m0.pop.ea_k0),
                base_agate=m0.co.ag, rec_open=rec_open, heads_gate_open=hg)
    return out, info
