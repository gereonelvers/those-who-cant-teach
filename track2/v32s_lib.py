"""v32-stranger-stack (reports/track2/v32-stranger-stack.md): X6 (v31-pexp) and A2 (norm-stats-adapt), each and together, for
unrecognised streams, in lock-step against the unchanged gated-v31 composition. Imports track2/v31_pexp_lib.py and
track2/adabn_core.py and edits neither.

Per stream: base copy (the package, records what its PCond2Branch hands to _mix, as v31_pexp_lib.install_base); helper branch H
(adabn_core's AQ class, arm A2: BN statistics of S, F, I mixed 0.5 with the stream's own at checkpoints) advanced with the base's
raw aligned input and run on S, F, I once more per window -> the A2 read-outs; one copy per arm whose branch takes the base's state
and answers r * pkg + (1 - r) * arm per network (r = StreamModel._rec_gate of the window, 0 when None).
"""
import copy
import types

import numpy as np

from track2 import adabn_core as AB
from track2 import v31_pexp_lib as L

# arm -> (person weights X6?, A2 read-outs for S, F, I?)
ARMS = {"N0": (False, False), "X6": (True, False), "A2u": (False, True), "XA": (True, True)}
X6SPEC = L.ARMS["X6"]


def make_helper(mod, Q0):
    """Helper branch H: adabn_core's AQ (arm A2) without r23b's memo (RAW = the module's own unpatched functions)."""
    AB.RAW[id(mod)] = {n: getattr(mod, n) for n in ("shallow_features_bn", "fbcnet_features_bn", "inception_features_fused")}
    AQ = AB.make_aq(mod)
    H = AB.new_q(AQ, Q0, "A2")
    H.ext_gate = None
    L.install_base(H)
    return H


def install_base_x(Q0):
    """Base copy: record its _mix inputs (v31_pexp_lib.install_base) and the raw input of align (for H)."""
    L.install_base(Q0)
    orig = Q0.align
    Q0._v32_x = None

    def align(x):
        Q0._v32_x = np.array(x, copy=True)
        return orig(x)
    Q0.align = align


def install_arm2(m, Q0, H, arm):
    """Arm copy m: branch reads the base's state; per network r * package mix + (1 - r) * arm mix."""
    Q = m.pcond2
    cls_mix = type(Q)._mix
    x6, a2 = ARMS[arm]
    m._v32_touch = 0

    def r_now():
        r = m._rec_gate
        return 0. if r is None else float(r)

    def amix(key):
        shared_b, person_b, post = Q0._pexp[key]
        pkg = cls_mix(Q, shared_b, person_b, post)
        if not (x6 or a2):
            return pkg
        r = r_now()
        if r >= 1.:
            return pkg
        if key == "S":
            m._v32_touch += 1
        shared, person = (H._pexp[key][0], H._pexp[key][1]) if (a2 and key in H._pexp) else (shared_b, person_b)
        if x6:
            g_b = Q._gate(post)
            if getattr(Q, "ext_gate", None) is not None:
                g_b = g_b * Q.ext_gate
            g, pw = L.arm_weights(X6SPEC, post, Q.prune, g_b)
            arm_p = (1. - g) * L._probs(shared) + g * (pw @ L._probs(person))
        else:
            arm_p = cls_mix(Q, shared, person, post)
        return arm_p if r <= 0. else r * pkg + (1. - r) * arm_p

    def align(self, x):
        self.A, self.n, self.fn = Q0.A.copy(), Q0.n, Q0.fn
        self.a = Q0.a
        self.lp = {}
        return self.a

    def step_sf(self):
        self.E = {k: v.copy() for k, v in Q0.E.items()}
        self.post_sf, self.g_sf = Q0.post_sf.copy(), Q0.g_sf
        return amix("S"), amix("F")

    def step_inc(self):
        return amix("I")

    def step_reve(self, bf16=False):
        if self.keep_rfeat:
            self.rfeat = None if Q0.rfeat is None else Q0.rfeat.copy()
        return amix("R")

    for name, f in (("align", align), ("step_sf", step_sf), ("step_inc", step_inc), ("step_reve", step_reve)):
        setattr(Q, name, types.MethodType(f, Q))


def stream_lockstep(model, mod, X, arms, pexp_arms=()):
    """One stream (X: (n, C, T) in delivery order). arms: names in ARMS; pexp_arms: v31_pexp_lib arms (proof of identity).
    Returns ({"base": P, arm: P}, diag, info)."""
    import time
    import torch
    m0 = copy.deepcopy(model)
    m0.reset_state()
    Q0 = m0.pcond2
    H = make_helper(mod, Q0)        # before the base's wrappers: H is a shallow copy of the pristine branch
    install_base_x(Q0)
    copies = {}
    for a in arms:
        m = copy.deepcopy(model)
        m.reset_state()
        install_arm2(m, Q0, H, a)
        copies[a] = m
    for a in pexp_arms:
        m = copy.deepcopy(model)
        m.reset_state()
        L.install_arm(m, Q0, L.ARMS[a], mod)
        copies["p" + a] = m
    out = {k: np.empty((len(X), m0.K)) for k in ["base", *copies]}
    diag = dict(rec_gate=[], deep=[], ea_diff=[])
    h_s = 0.
    with torch.inference_mode():
        for i in range(len(X)):
            Xp = m0._prepare(X[i:i + 1])
            F = mod.block_features(Xp, m0.sfreq, m0.views, m0.ts_isqrt, m0.threads)
            feats = {b: F[b][0] for b in m0.views}
            Q0._pexp, Q0._v32_x = {}, None
            out["base"][i] = m0.step({b: v.copy() for b, v in feats.items()}, Xp[0])
            diag["rec_gate"].append(0. if m0._rec_gate is None else float(m0._rec_gate))
            H._pexp = {}
            stepped = Q0._v32_x is not None
            diag["deep"].append(int(stepped))
            if stepped:
                t0 = time.perf_counter()
                H.align(Q0._v32_x)
                H.step_sf()
                if "I" in H.keys:
                    H.step_inc()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                h_s += time.perf_counter() - t0
                diag["ea_diff"].append(float(np.abs(np.asarray(H.a) - np.asarray(Q0.a)).max()))
            for a, m in copies.items():
                out[a][i] = m.step({b: v.copy() for b, v in feats.items()}, Xp[0])
    info = dict(touch={a: int(getattr(m, "_v32_touch", -1)) for a, m in copies.items()}, helper_s=round(h_s, 2),
                ckpt_s=round(float(H.ck_s), 2), ea_diff_max=float(max(diag["ea_diff"])) if diag["ea_diff"] else None)
    diag.pop("ea_diff")
    return out, diag, info
