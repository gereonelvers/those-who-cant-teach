"""v31-pexp (reports/track2/v31-person-experts.md): a looser / softer deep person gate for unrecognised streams, streamed
in lock-step against the unchanged package. Nothing in the package is changed on disk; every arm is a set of instance
attributes on its own stream copy.

Lock-step: per stream one fresh copy (copy.deepcopy + reset_state, as benchmark_utils/streaming.py) of the loaded model
for the unchanged package ("base") and one per arm. Per window the window is prepared and its features computed once
(StreamModel._prepare + block_features, exactly what StreamModel.decision does), then every copy's StreamModel.step is
called with them, base first. The base copy runs the four person-conditioned networks; its PCond2Branch records, per
network, the (shared, person, post) handed to _mix. An arm copy's PCond2Branch does not run the networks: its align /
step_sf / step_inc / step_reve take the base copy's per-window state (EA, evidence, post_sf, g_sf, REVE read-out
features: all functions of the input alone) and return the arm's own mix of the recorded read-outs. Null arm N0 returns
the package's own mix through this path and must equal the base copy bit for bit.

Restriction to unrecognised streams: r = the open-set recogniser's gate of the current window (StreamModel._rec_gate,
set in StreamModel.step before the deep step; 0 when None). A deep arm answers r * package mix + (1 - r) * arm mix
(r >= 1: the package mix exactly; r <= 0: the arm mix exactly). X7 multiplies the classical routing gate by r.
"""
import copy
import types

import numpy as np

# arm -> spec; g: ("base",) | ("lin", g0, g_pow) | ("floor", f) | ("const", c); pw: ("base",) | ("soft", T, k|None) | ("uniform",)
ARMS = {
    "N0": dict(g=("base",), pw=("base",)),
    "X1": dict(g=("lin", 0.6, 1.0), pw=("base",)),
    "X2": dict(g=("floor", 0.5), pw=("base",)),
    "X3": dict(g=("const", 0.5), pw=("soft", 5., 3)),
    "X4": dict(g=("const", 0.5), pw=("soft", 5., None)),
    "X5": dict(g=("const", 0.5), pw=("uniform",)),
    "X6": dict(g=("const", 1.0), pw=("soft", 5., 3)),
    "X7": dict(cls_off=True),
    # R48 (pool-size slope, on the package's own gate): G0 = gate shut (shared head only); H<k><d> = the package's gate and
    # pruned weights on the posterior restricted to a random subset of k training people (draw d), renormalised
    "G0": dict(g=("const", 0.), pw=("base",)),
    **{f"H{k}{d}": dict(pool=(k, i)) for k in (5, 7) for i, d in enumerate("abc")},
}


def pool_subset(P, k, draw, seed):
    """Random subset of k of the P training people, fixed per (fold seed, k, draw)."""
    return np.sort(np.random.default_rng([int(seed), int(k), int(draw)]).choice(P, size=k, replace=False))


def restrict(post, subset):
    """post restricted to subset and renormalised (in the log domain: softmax of the evidence over the subset)."""
    lp = np.full(len(post), -np.inf)
    lp[subset] = np.log(np.maximum(np.asarray(post, np.float64)[subset], 1e-300))
    w = np.exp(lp - lp.max())
    return w / w.sum()


def arm_weights(spec, post, prune, g_base):
    """(g, pw) of an arm for one network's posterior post (numpy, sums to 1)."""
    post = np.asarray(post, np.float64)
    gk = spec["g"]
    if gk[0] == "base":
        g = g_base
    elif gk[0] == "lin":
        g = float(np.clip((post.max() - gk[1]) / (1. - gk[1]), 0., 1.) ** gk[2])
    elif gk[0] == "floor":
        g = max(g_base, float(gk[1]))
    elif gk[0] == "const":
        g = float(gk[1])
    else:
        raise ValueError(gk)
    pk = spec["pw"]
    if pk[0] == "base":
        keep = (post >= prune) | (post == post.max())
        pw = np.where(keep, post, 0.)
    elif pk[0] == "uniform":
        pw = np.ones_like(post)
    elif pk[0] == "soft":
        lp = np.log(np.maximum(post, 1e-300)) / float(pk[1])
        if pk[2] is not None and pk[2] < len(post):
            cut = np.sort(lp)[-int(pk[2])]
            lp = np.where(lp >= cut, lp, -np.inf)
        pw = np.exp(lp - lp.max())
    else:
        raise ValueError(pk)
    return g, pw / pw.sum()


def _probs(t):
    import torch
    return torch.softmax(t.mean(0), -1).mean(0).double().cpu().numpy()


def install_base(Q):
    """Record, per network key, what the base copy's PCond2Branch hands to _mix."""
    Q._pexp = {}
    orig_heads, orig_mix = Q._heads, Q._mix

    def heads(k, f, f_id=None):
        Q._pexp_k = k
        return orig_heads(k, f, f_id)

    def mix(shared, person, post):
        Q._pexp[Q._pexp_k] = (shared, person, post)
        return orig_mix(shared, person, post)
    Q._heads, Q._mix = heads, mix


def install_arm(m, Q0, spec, mod, pool_seed=0):
    """Arm copy m: its PCond2Branch reads the base copy's state and read-outs; deep arms mix their own way."""
    Q = m.pcond2
    cls_mix = type(Q)._mix
    deep_arm = "g" in spec and spec["g"] != ("base",) or "pw" in spec and spec["pw"] != ("base",) or "pool" in spec
    subset = pool_subset(Q.P, spec["pool"][0], spec["pool"][1], pool_seed) if "pool" in spec else None
    m._pexp_subset = None if subset is None else subset.tolist()
    if subset is not None:
        spec = dict(g=("base",), pw=("base",))

    def r_now():
        r = m._rec_gate
        return 0. if r is None else float(r)

    def amix(key, post=None):
        shared, person, p0 = Q0._pexp[key]
        post = p0 if post is None else post
        pkg = cls_mix(Q, shared, person, post)          # the package's own formula on this copy (ext_gate as set)
        if not deep_arm:
            return pkg
        r = r_now()
        if r >= 1.:
            return pkg
        if subset is not None:
            post = restrict(post, subset)
        g_b = Q._gate(post)
        if getattr(Q, "ext_gate", None) is not None:
            g_b = g_b * Q.ext_gate
        g, pw = arm_weights(spec, post, Q.prune, g_b)
        sh, pe = _probs(shared), _probs(person)
        arm = (1. - g) * sh + g * (pw @ pe)
        m._pexp_g.append(g)
        return arm if r <= 0. else r * pkg + (1. - r) * arm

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
        return amix("I", Q0.post_sf)

    def step_reve(self, bf16=False):
        if self.keep_rfeat:
            self.rfeat = None if Q0.rfeat is None else Q0.rfeat.copy()
        return amix("R", Q0.post_sf)

    for name, f in (("align", align), ("step_sf", step_sf), ("step_inc", step_inc), ("step_reve", step_reve)):
        setattr(Q, name, types.MethodType(f, Q))
    m._pexp_g = []
    if spec.get("cls_off"):
        orig = m._step_pcond2

        def step_pcond2(c, heads, pool, post, g, raw, B, clock):
            r = r_now()
            return orig(c, heads, pool, post, g if r >= 1. else g * r, raw, B, clock)
        m._step_pcond2 = step_pcond2


def stream_lockstep(model, mod, X, arms, pool_seed=0):
    """One stream (X: (n, C, T) in delivery order) through the base copy and one copy per arm.
    Returns {"base": P, arm: P, ...} (n, K) float64 and per-window diagnostics."""
    import torch
    m0 = copy.deepcopy(model)
    m0.reset_state()
    install_base(m0.pcond2)
    copies = {}
    for a in arms:
        m = copy.deepcopy(model)
        m.reset_state()
        install_arm(m, m0.pcond2, ARMS[a], mod, pool_seed)
        copies[a] = m
    out = {k: np.empty((len(X), m0.K)) for k in ["base", *arms]}
    diag = dict(rec_gate=[], g_sf=[], gS=[], gF=[], gI=[], gR=[])
    with torch.inference_mode():
        for i in range(len(X)):
            Xp = m0._prepare(X[i:i + 1])
            F = mod.block_features(Xp, m0.sfreq, m0.views, m0.ts_isqrt, m0.threads)
            feats = {b: F[b][0] for b in m0.views}
            m0.pcond2._pexp = {}
            out["base"][i] = m0.step({b: v.copy() for b, v in feats.items()}, Xp[0])
            Q0 = m0.pcond2
            diag["rec_gate"].append(0. if m0._rec_gate is None else float(m0._rec_gate))
            diag["g_sf"].append(float(Q0.g_sf))
            for k in "SFIR":
                if k in Q0._pexp:
                    diag["g" + k].append(Q0._gate(Q0._pexp[k][2]))
            for a, m in copies.items():
                out[a][i] = m.step({b: v.copy() for b, v in feats.items()}, Xp[0])
    gm = {a: float(np.mean(m._pexp_g)) if m._pexp_g else None for a, m in copies.items()}
    return out, diag, gm
