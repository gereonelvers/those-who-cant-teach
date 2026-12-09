"""spread-package (reports/track2/spread-package.md): four small pieces on the gated-v31 composition, together (S) and
with each one left out, in lock-step against the unchanged package. Imports track2/v32s_lib.py and track2/v31_pexp_lib.py
and edits neither; nothing in the package is changed on disk.

Pieces (every one is a change of an arm copy only, applied after deepcopy and before reset_state):
  a  teacher term x 1.5: cfg "sched"["teach"] (seven knots) x 1.5            -> RobustHeadsX rebuilt by reset_state
  b  teacher's alignment prior 5: PopBranch.ea_k0 2 -> 5 (pop.pt "ea_k0")     -> PopBranch.reset_state
  c  fixed opening 0.5 for recognised people other than P04: model.agate = v31's with gmin 0.5 and lo / hi so far
     below any agreement that the opening s is 1 from t_min on (same t_min 30, same exemption and latch)
  d  X6 for unrecognised streams: per network r * package mix + (1 - r) * X6 mix (track2/v32s_lib.install_arm2, arm
     "X6"); arms without d take the same path with arm "N0" (the package's mix of the base copy's read-outs)

The base copy runs the four person-conditioned networks (v31_pexp_lib.install_base records their read-outs); every arm
copy's branch takes the base's per-window state (functions of the input alone). Teacher, heads, schedule, opening and the
window-mean multiplier run in each copy on its own state.
"""
import copy
import time

import numpy as np

from track2 import v31_pexp_lib as L
from track2 import v32s_lib as V

PIECES = "abcd"
# arm -> pieces on
ARMS = {"N0": "", "S": "abcd", "Sma": "bcd", "Smb": "acd", "Smc": "abd", "Smd": "abc"}
TEACH_MULT = 1.5
EA_K0 = 5.0
GATE_FIXED = dict(lo=-1000.0, hi=-999.0, gmin=0.5)     # s = clip((d - lo) / (hi - lo), 0, 1) = 1 for any kappa above -999


def make_arm(model, Q0, arm):
    """Fresh copy of the loaded model with the arm's pieces; its PCond2Branch reads the base copy Q0."""
    on = ARMS[arm]
    m = copy.deepcopy(model)
    if "a" in on:
        sc = dict(m.cfg["sched"])
        sc["teach"] = [float(v) * TEACH_MULT for v in sc["teach"]]
        m.cfg = dict(m.cfg, sched=sc)
    if "b" in on:
        assert m.pop is not model.pop
        m.pop.ea_k0 = float(EA_K0)
    if "c" in on:
        if m.agate is None:
            raise ValueError("piece c needs the package's agate")
        m.agate = dict(m.agate, **GATE_FIXED)
    m.reset_state()
    V.install_arm2(m, Q0, None, "X6" if "d" in on else "N0")
    return m


def describe(model, m):
    """What the arm copy holds against the base (for the record)."""
    return dict(teach=[round(float(v), 6) for v in m.co.sched[2]] if m.co.sched is not None else None,
                teach_base=[round(float(v), 6) for v in model.co.sched[2]] if model.co.sched is not None else None,
                ea_k0=float(m.pop.ea_k0), ea_k0_base=float(model.pop.ea_k0), ea_n0=float(m.pop.ea_n),
                agate=m.co.ag, agate_exempt=sorted(m.co.ag_exempt) if m.co.ag_exempt else None, agate_base=model.co.ag)


def stream_lockstep(model, mod, X, arms):
    """One stream (X: (n, C, T) in delivery order). Returns ({"base": P, arm: P}, diag, info)."""
    import torch
    m0 = copy.deepcopy(model)
    m0.reset_state()
    Q0 = m0.pcond2
    L.install_base(Q0)
    copies = {a: make_arm(model, Q0, a) for a in arms}
    desc = {a: describe(m0, m) for a, m in copies.items()}
    out = {k: np.empty((len(X), m0.K)) for k in ["base", *copies]}
    diag = dict(rec_gate=[], heads_g={a: [] for a in ["base", *copies]})
    sec = {k: 0. for k in ["base", *copies]}
    nlen = {k: 0 for k in ["base", *copies]}
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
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
            diag["rec_gate"].append(0. if m0._rec_gate is None else float(m0._rec_gate))
            for a, m in [("base", m0), *copies.items()]:
                if a != "base":
                    t0 = time.perf_counter()
                    out[a][i] = m.step({b: v.copy() for b, v in feats.items()}, Xp[0])
                    sync()
                    sec[a] += time.perf_counter() - t0
                gt = getattr(m.co, "Gt", None) or []
                diag["heads_g"][a].append(float(gt[-1]) if len(gt) > nlen[a] else None)     # None: heads not stepped
                nlen[a] = len(gt)
    info = dict(sec={k: round(v, 3) for k, v in sec.items()}, desc=desc, base_ea_k0=float(m0.pop.ea_k0),
                base_agate=m0.co.ag)
    return out, diag, info
