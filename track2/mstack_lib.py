"""maxstack (reports/track2/maxstack.md): v32sa + every further piece positive under a random permutation and portable by
configuration or a small code path (M), M minus each piece (leave-one-out), v32sa itself (V) and the package's null (N0), in
lock-step against the unchanged gated-v31 composition. Imports track2/spread_lib.py, track2/sbig_lib.py, track2/v32s_lib.py and
track2/v31_pexp_lib.py and edits none of them; nothing in the package is changed on disk.

Pieces (each a change of an arm copy only, applied after deepcopy; reset_state is called once, after the configuration pieces):
  v32sa's three (as track2/sbig_lib.make_arm builds V):
    b  teacher alignment prior: PopBranch.ea_k0 2 -> 5
    g  A50 opening of the heads for recognised people: agate lo 0.15, hi 0.277, gmin 0.5 (t_min, c, exemption [P04], latch as shipped)
    d  X6 for unrecognised windows (v32s_lib.install_arm2 arm "X6")
  added:
    a  teacher term x 1.5: cfg "sched"["teach"] (seven knots) x 1.5 (spread-package piece a)
    u  A2u for unrecognised windows: S, F, I read-outs with BatchNorm statistics mixed 0.5 with the stream's own at checkpoints
       (adabn_core arm A2 via v32s_lib's helper H); with d on, install_arm2 arm "XA" (X6 weights on the A2 read-outs), else "A2u"
    k  K3P: the teacher's fused posterior is the mean over the three crops of the per-crop posteriors (osc and sh streams; slow has
       one view) instead of the posterior of the crop-mean logits (v31-tta); the stream posteriors read by agate and the x-head
       features are the package's (unchanged)
    e  B01: the four deep weights (deep_w, fbc_w, reve_w, inc_w) x interp(n, [0, 12, 30], [2, 2, 1]), n = windows delivered
       before this one (perf-audit-v30 arm B01, track2/audit_modal.py's deep_sched patch, applied to the arm copy only)
    s  half-strength target balancing: every Sinkhorn iteration of the heads' soft targets scales columns by
       ((n / K) / column mass) ** 0.5 instead of ** 1 (fresh5-play "sink rho.5"), applied to the arm copy's heads (m.co._targets)
"""
import copy
import time
import types

import numpy as np

from track2 import sbig_lib as SB
from track2 import v31_pexp_lib as L
from track2 import v32s_lib as V

EA_K0 = 5.0
A50 = dict(lo=0.15, hi=0.277, gmin=0.5)
TEACH_MULT = 1.5
B01 = (np.array([0., 12., 30.]), np.array([2., 2., 1.]))
DEEP_KEYS = ("deep_w", "fbc_w", "reve_w", "inc_w")
SINK_RHO = 0.5
BASEP = "bgd"           # v32sa
ADDED = "aukes"         # pieces added by M
MP = BASEP + ADDED
ARMS = {"N0": None, "V": BASEP, "M": MP}
for _p in MP:
    ARMS[f"M-{_p}"] = MP.replace(_p, "")
FULL_ARMS = list(ARMS)          # N0, V, M, M-b, M-g, M-d, M-a, M-u, M-k, M-e, M-s


def _k3p_step(mod):
    """PopBranch.step with the K3P fused posterior (per-crop softmax, crop mean) for osc and sh; stream outputs and feats as the
    package's own step returns them (computed from the same tensors)."""
    torch, F = mod.torch, mod.F
    POP_T, POP_CROP, POP_SEG = mod.POP_T, mod.POP_CROP, mod.POP_SEG

    def step(self, x_aligned):
        with torch.inference_mode():
            S = self.S
            x = torch.as_tensor(np.asarray(x_aligned, np.float32), device=self.device)
            Xf = torch.fft.rfft(x, dim=-1)
            xb = torch.fft.irfft(Xf[None] * self.fb[:, None, :], n=POP_T, dim=-1)
            h = torch.bmm(self.osc_w, xb)
            nb, m = h.shape[0], h.shape[1] // S
            h = h.reshape(nb, S, m, POP_T).permute(1, 0, 2, 3).reshape(S, nb * m, POP_T) + self.osc_b[:, :, None]
            h = F.silu(h)
            hc = torch.stack([h[:, :, o:o + POP_CROP] for o in self.offsets])
            f = torch.log(torch.clamp(hc.reshape(len(self.offsets), S, nb * m, POP_SEG, POP_CROP // POP_SEG).var(-1), 1e-6, 1e6))
            f_osc = f.reshape(len(self.offsets), S, -1).mean(0)
            ec = torch.einsum("csf,skf->csk", f.reshape(len(self.offsets), S, -1), self.osc_head_w)
            z_osc = ec.mean(0) + self.osc_head_b                          # exactly the package's expression
            zc_osc = ec + self.osc_head_b
            x0 = x - x.mean(-1, keepdim=True)
            g = F.conv1d(x0[None], self.sh_w, self.sh_b)[0]
            Lc = POP_CROP - self.sh_w.shape[-1] + 1
            gc = torch.stack([g[:, o:o + Lc] for o in self.offsets])
            f = torch.log(torch.clamp(F.avg_pool1d(gc * gc, 36, 7), min=1e-6))
            f_sh = f.reshape(len(self.offsets), S, -1).mean(0)
            ec = torch.einsum("csf,skf->csk", f.reshape(len(self.offsets), S, -1), self.sh_head_w)
            z_sh = ec.mean(0) + self.sh_head_b
            zc_sh = ec + self.sh_head_b
            xs = torch.fft.irfft(Xf * self.lp, n=POP_T, dim=-1)[:, ::mod.POP_STEP]
            f = F.avg_pool1d(torch.matmul(self.slow_w, xs) + self.slow_b[:, :, None], 2)
            z_slow = torch.einsum("sf,skf->sk", f.reshape(S, -1), self.slow_head_w) + self.slow_head_b
            p = [torch.softmax(z, -1) for z in (z_osc, z_sh, z_slow)]                    # package rule (stream outputs)
            pk = [torch.softmax(zc_osc, -1).mean(0), torch.softmax(zc_sh, -1).mean(0), p[2]]    # K3P rule
            fused = sum(w * q for w, q in zip(self.stream_w, pk)) / self.wsum
            out = torch.stack([q.mean(0) for q in p] + [fused.mean(0)]).cpu().numpy()
            self.feats = dict(osc=f_osc.flatten().cpu().numpy(), sh=f_sh.flatten().cpu().numpy(),
                              slow=f.reshape(S, -1).flatten().cpu().numpy())
            self._k3p_calls = getattr(self, "_k3p_calls", 0) + 1
            return dict(osc=out[0], sh=out[1], slow=out[2], fused=out[3])
    return step


def _sink_targets(rho):
    def _targets(self, P, K):
        q = np.maximum(P, 1e-6) ** self.gamma
        q /= q.sum(1, keepdims=True)
        n = len(q)
        for _ in range(self.sink):
            q = q * ((n / K) / q.sum(0, keepdims=True)) ** rho
            q = q / q.sum(1, keepdims=True)
        self._sink_calls = getattr(self, "_sink_calls", 0) + 1
        return q - q.mean(0)
    return _targets


def _b01_step(m):
    orig = m.step               # bound method of the class
    base = {k: float(m.cfg[k]) for k in DEEP_KEYS}

    def step(feats, raw=None):
        f = float(np.interp(m.n, B01[0], B01[1]))
        for k, v in base.items():
            m.cfg[k] = v * f
        return orig(feats, raw)
    m.step = step


def pieces_of(arm):
    """Arm name -> pieces ("S-<pieces>" names any subset, e.g. the pruned version P*)."""
    if arm in ARMS:
        return ARMS[arm]
    if arm.startswith("S-") and set(arm[2:]) <= set(MP):
        return arm[2:]
    raise KeyError(arm)


def make_arm(model, mod, Q0, H, arm):
    """Fresh copy of the loaded model with the arm's pieces; its PCond2Branch reads the base copy Q0 (and H for u)."""
    on = pieces_of(arm)
    if on is None:
        m = copy.deepcopy(model)
        m.reset_state()
        V.install_arm2(m, Q0, None, "N0")
        return m
    m = copy.deepcopy(model)
    cfg = dict(m.cfg)
    if "a" in on:
        sc = dict(cfg["sched"])
        sc["teach"] = [float(v) * TEACH_MULT for v in sc["teach"]]
        cfg["sched"] = sc
    m.cfg = cfg
    assert m.pop is not model.pop
    if "b" in on:
        m.pop.ea_k0 = EA_K0
    if "g" in on:
        if m.agate is None:
            raise ValueError("g needs the package's agate")
        m.agate = dict(m.agate, **A50)
    m.reset_state()
    x6, a2 = "d" in on, "u" in on
    if a2 and H is None:
        raise ValueError("u needs the helper branch")
    V.install_arm2(m, Q0, H if a2 else None, {(0, 0): "N0", (1, 0): "X6", (0, 1): "A2u", (1, 1): "XA"}[(int(x6), int(a2))])
    if "k" in on:
        m.pop.step = types.MethodType(_k3p_step(mod), m.pop)
    if "s" in on:
        m.co._targets = types.MethodType(_sink_targets(SINK_RHO), m.co)
    if "e" in on:
        _b01_step(m)
    m._mstack_arm = arm
    return m


def describe(model, m):
    d = dict(teach=[round(float(v), 6) for v in m.co.sched[2]] if m.co.sched is not None else None,
             ea_k0=float(m.pop.ea_k0), agate=m.co.ag, agate_exempt=sorted(m.co.ag_exempt) if m.co.ag_exempt else None,
             k3p="step" in vars(m.pop), sink="_targets" in vars(m.co), b01="step" in vars(m),
             deep_w={k: float(m.cfg[k]) for k in DEEP_KEYS})
    return d


def selftest(model, mod, X):
    """K3P step against the package's PopBranch.step on the first windows of a stream (aligned as step_raw aligns): stream
    outputs and feats must be identical, the fused posterior may differ. Sink rho 1 must equal the package's _targets."""
    p0 = copy.deepcopy(model.pop)
    p0.ea_k0 = EA_K0
    p0.reset_state()
    p1 = copy.deepcopy(p0)
    p1.step = types.MethodType(_k3p_step(mod), p1)
    d_stream, d_feat, d_fused = 0., 0., 0.
    for i in range(min(len(X), 5)):
        a, b = p0.step_raw(X[i]), p1.step_raw(X[i])
        d_stream = max(d_stream, max(float(np.abs(a[k] - b[k]).max()) for k in ("osc", "sh", "slow")))
        d_feat = max(d_feat, max(float(np.abs(p0.feats[k] - p1.feats[k]).max()) for k in p0.feats))
        d_fused = max(d_fused, float(np.abs(a["fused"] - b["fused"]).max()))
    m = copy.deepcopy(model)
    m.reset_state()
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(3), size=40)
    t1 = types.MethodType(_sink_targets(1.0), m.co)(P, 3)
    t0 = m.co._targets(P, 3)
    return dict(k3p_stream_maxdiff=d_stream, k3p_feats_maxdiff=d_feat, k3p_fused_maxdiff=d_fused,
                sink_rho1_vs_package=float(np.abs(t1 - t0).max()))


def stream_lockstep(model, mod, X, arms, proof_sbig=False):
    """One stream (X: (n, C, T) in delivery order). Returns ({"base": P, arm: P}, info).
    proof_sbig: add "Vs" = track2/sbig_lib.make_arm(..., "V") (must equal V bit for bit)."""
    import torch
    m0 = copy.deepcopy(model)
    m0.reset_state()
    Q0 = m0.pcond2
    need_h = any(pieces_of(a) is not None and "u" in pieces_of(a) for a in arms)
    H = V.make_helper(mod, Q0) if need_h else None      # before the base's wrappers (as v32s_lib.stream_lockstep)
    V.install_base_x(Q0)
    copies = {a: make_arm(model, mod, Q0, H, a) for a in arms}
    if proof_sbig:
        copies["Vs"] = SB.make_arm(model, Q0, "V")
    desc = {a: describe(m0, m) for a, m in copies.items()}
    out = {k: np.empty((len(X), m0.K)) for k in ["base", *copies]}
    sec = {k: 0. for k in ["base", "H", *copies]}
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    rec_open = 0
    with torch.inference_mode():
        for i in range(len(X)):
            Xp = m0._prepare(X[i:i + 1])
            F_ = mod.block_features(Xp, m0.sfreq, m0.views, m0.ts_isqrt, m0.threads)
            feats = {b: F_[b][0] for b in m0.views}
            Q0._pexp, Q0._v32_x = {}, None
            t0 = time.perf_counter()
            out["base"][i] = m0.step({b: v.copy() for b, v in feats.items()}, Xp[0])
            sync()
            sec["base"] += time.perf_counter() - t0
            rec_open += int(m0._rec_gate is not None and float(m0._rec_gate) > 0)
            if H is not None:
                H._pexp = {}
                if Q0._v32_x is not None:
                    t0 = time.perf_counter()
                    H.align(Q0._v32_x)
                    H.step_sf()
                    if "I" in H.keys:
                        H.step_inc()
                    sync()
                    sec["H"] += time.perf_counter() - t0
            for a, m in copies.items():
                t0 = time.perf_counter()
                out[a][i] = m.step({b: v.copy() for b, v in feats.items()}, Xp[0])
                sync()
                sec[a] += time.perf_counter() - t0
    hg = {}
    for a, m in [("base", m0), *copies.items()]:
        gt = getattr(m.co, "Gt", None) or []
        hg[a] = int(sum(1 for g in gt if g > 0))
    calls = {a: dict(k3p=int(getattr(m.pop, "_k3p_calls", 0)), sink=int(getattr(m.co, "_sink_calls", 0)),
                     touch=int(getattr(m, "_v32_touch", 0))) for a, m in copies.items()}
    info = dict(sec={k: round(v, 3) for k, v in sec.items()}, ckpt_s=round(float(getattr(H, "ck_s", 0.)), 3) if H is not None else 0.,
                desc=desc, calls=calls, base_ea_k0=float(m0.pop.ea_k0), base_agate=m0.co.ag, rec_open=rec_open, heads_gate_open=hg)
    return out, info
