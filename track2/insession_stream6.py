"""Streaming reference, round 8: SELF-REFINED TEACHER (population track: track2/pop_teacher.self_refine), order-robust form.

Per delivered window the teacher (tri3) gives its posterior t3 (before balancing) and the inputs of its stream heads (PopBranch.step_features:
"osc" S*1152, "sh" S*2280, "slow" S*640, seeds concatenated).  Co-taught kernel heads are fitted on those features of the EARLIER windows of the
stream with the teacher's own balanced posteriors as targets and multiply the teacher's posterior of the current window:
    Tb_t   = balance(t3_t)                                   'state'  : state-local (K nearest delivered windows in state space, as RobustHeads)
                                                             'running': the package's running balance (bal_step)   'auto': w * running + (1 - w) * state
    z_v    = feature view v, 'cz' = running z-score over the delivered windows (cumulative mean / sd; not time-local), '' = as is
    round 1: H1_v(t) = softmax(beta * k_v(t) (K_v + lam_v I)^-1 targets(Tb_past))                targets = Sinkhorn_8(P ** sharpen) - mean
    round 2: H2_v(t) from targets(T2_v,past),  T2_v(t) = normalise(Tb_t * prod_{u != v} H1_u(t) ** (a_u r_t))
    refined_t = normalise(t3_t * prod_v H_v(t) ** (a_v r_t)),   H = H2 (rounds = 2) or H1 (rounds = 1),   r_t = min(1, t / ramp); heads uniform before min_n.
The refined posterior replaces t3 as the teacher input of RobustHeads.step(feats, state, p_pkg, t3, gate).  Label-free; the delivery index is used only
as a count (ramp, minimum number of windows, cumulative z-score).
gate=True (with balance='auto'): the heads' exponents are multiplied by the order-detector weight w, so the refinement acts only when delivery is time-coherent.
  python -m track2.insession_stream6      'running' balance + the z-score floor of pop_ceiling.causal_z == track2.pop_teacher.self_refine (one fold, chronological)"""
import numpy as np
SPEC = {'osc': (0.3, 0.6, 'cz'), 'sh': (0.3, 0.3, ''), 'slow': (0.3, 0.3, 'cz')}        # view: (ridge, exponent, normalisation)

class SelfRefinedTeacher:
    def __init__(self, spec=SPEC, balance='state', K=10, bal_step=0.05, rounds=2, sharpen=4.0, beta=3.0, min_n=12, ramp=90.0, z0=2.0, z1=4.0, z_floor=None, gate=False, cap=256):
        self.spec, self.mode, self.K, self.bal_step, self.rounds, self.sharpen, self.beta, self.min_n, self.ramp = spec, balance, K, bal_step, rounds, sharpen, beta, min_n, ramp
        self.z0, self.z1, self.z_floor, self.gate = z0, z1, z_floor or {}, gate      # gate (with balance='auto'): the refinement's exponents are scaled by the detector weight w
        self.t = 0; self.Z = {v: [] for v in spec}; self.G = {v: np.zeros((cap, cap)) for v in spec}; self.T = []; self.T2 = {v: [] for v in spec}; self.raw = []
        self.S = []; self.ss = []; self.qt = np.full(3, 1 / 3); self.s1 = {}; self.s2 = {}; self.sdsum = {}; self.nsd = 0
        self.Sd = 0.0; self.m = 0; self.w = 0.0; self.Dh = []; self.dd = []

    def _targets(self, P):
        q = np.maximum(P, 1e-6) ** self.sharpen; q /= q.sum(1, keepdims=True); t = len(q)
        for _ in range(8): q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
        return q - q.mean(0)

    def _lsm(self, s):
        z = self.beta * s; z = z - z.max(); return z - np.log(np.exp(z).sum())

    def _norm(self, v, f, kind):
        if kind != 'cz': return f
        n = self.t + 1; self.s1[v] = self.s1.get(v, 0.0) + f; self.s2[v] = self.s2.get(v, 0.0) + f * f; m = self.s1[v] / n
        sd = np.sqrt(np.maximum(self.s2[v] / n - m * m, 0.0)) if n > 1 else np.ones_like(f)
        if v in self.z_floor: floor = self.z_floor[v]                                   # replica of pop_ceiling.causal_z (uses the whole stream)
        else:                                                                           # causal floor: 0.1 x mean of the running sd over the delivered windows (from the 6th on)
            if n > 5: self.sdsum[v] = self.sdsum.get(v, 0.0) + sd
            floor = 0.1 * np.maximum(self.sdsum[v] / (n - 5) if n > 5 else sd, 1e-6)
        return (f - m) / np.maximum(sd, floor)

    def step(self, feats, state, t3, dfeat=None):
        t = self.t; t3 = np.asarray(t3, np.float64); t3 = t3 / t3.sum(); u = np.full(3, 1 / 3)
        self.qt = self.qt + max(1.0 / (3.0 + t + 1), self.bal_step) * (t3 - self.qt); q = self.qt
        if self.mode != 'running':
            s = np.asarray(state, np.float64); d2 = (np.array(self.ss) + s @ s - 2.0 * (np.array(self.S) @ s)) if t else np.zeros(0)
            nb = np.arange(t) if t <= self.K else np.argpartition(d2, self.K - 1)[:self.K]; qs = (3.0 * u + t3 + (np.array(self.raw)[nb].sum(0) if len(nb) else 0.0)) / (3.0 + 1 + len(nb)); q = qs
            if self.mode == 'auto':
                if t >= 3:
                    D = d2 / len(s)
                    if dfeat is not None: d = np.asarray(dfeat, np.float64); D = D + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dh) @ d)) / len(d)
                    self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.w = float(np.clip((self.Sd / np.sqrt(self.m / 12.0) - self.z0) / (self.z1 - self.z0), 0, 1))
                q = self.w * self.qt + (1 - self.w) * qs
                if dfeat is not None: d = np.asarray(dfeat, np.float64); self.Dh.append(d); self.dd.append(float(d @ d))
            self.S.append(s); self.ss.append(float(s @ s))
        Tb = t3 / np.maximum(q, 1e-6); Tb = Tb / Tb.sum(); r = min(1.0, t / self.ramp) if self.ramp else 1.0; act = t >= self.min_n
        H1 = {v: np.full(3, np.log(1 / 3)) for v in self.spec}; H2 = dict(H1); fits = {}
        if act: q1 = self._targets(np.array(self.T))
        for v, (lam, a, kind) in self.spec.items():
            z = self._norm(v, np.asarray(feats[v], np.float64), kind); Gv = self.G[v]; gk = np.array(self.Z[v]) @ z if t else np.zeros(0)
            if act:
                Gp = Gv[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t; kq = (gk - m0 - gk.mean() + mm) / sc
                tg = [q1] + ([self._targets(np.array(self.T2[v]))] if self.rounds > 1 else []); A = np.linalg.solve(Kc / sc + lam * np.eye(t), np.hstack(tg)); sco = kq @ A
                H1[v] = self._lsm(sco[:3]); H2[v] = self._lsm(sco[3:]) if self.rounds > 1 else H1[v]
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2); G2[:t, :t] = Gv[:t, :t]; self.G[v] = Gv = G2
            Gv[t, :t] = gk; Gv[:t, t] = gk; Gv[t, t] = z @ z; self.Z[v].append(z)
        L1 = {v: a * r * H1[v] for v, (lam, a, kind) in self.spec.items()}; tot = sum(L1.values())
        for v in self.spec:
            l2 = np.log(Tb) + tot - L1[v]; e = np.exp(l2 - l2.max()); self.T2[v].append(e / e.sum())
        self.T.append(Tb); self.raw.append(t3); self.t += 1
        g = self.w if self.gate else 1.0
        lp = np.log(np.maximum(t3, 1e-300)) + g * sum(a * r * H2[v] for v, (lam, a, kind) in self.spec.items()); e = np.exp(lp - lp.max()); return e / e.sum()

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from track2 import pop_teacher
    from track2.pop_ceiling import causal_z
    from track2.insession_lib import S3, base, streams, C, R
    k = 'S3-P03'; N = 4785; T = np.full((N, 3), 1 / 3); F = {}
    for kk in S3:
        z = np.load(R + f'/.cache/track2/pop-feats/tri3-{kk[3:]}.npz'); pos = {int(r_): i for i, r_ in enumerate(z['idx'])}; rows = np.array([pos[int(r_)] for r_ in base(kk)['ite']])
        T[base(kk)['ite']] = z['p_fused'].astype(np.float64).mean(0)[rows]
        if kk == k: F = {v: np.concatenate(list(z[v]), 1)[rows].astype(np.float64) for v in ('osc', 'sh', 'slow')}
    ref = pop_teacher.self_refine(T)[base(k)['ite']]; d = base(k); floors = {}
    for v in ('osc', 'slow'):
        n = np.arange(1, len(F[v]) + 1)[:, None]; m = np.cumsum(F[v], 0) / n; sd = np.sqrt(np.maximum(np.cumsum(F[v] ** 2, 0) / n - m * m, 0)); sd[0] = 1.0; floors[v] = np.maximum(np.median(sd[min(5, len(sd) - 1):], 0), 1e-6) * 0.1
    h = SelfRefinedTeacher(balance='running', bal_step=float(d['bal_step']), z_floor=floors); out = np.array([h.step({v: F[v][i] for v in F}, None, T[d['ite'][i]]) for i in range(len(d['ite']))])
    print('fold %s, chronological: max |streaming (running balance, causal_z floor) - pop_teacher.self_refine| = %.1e' % (k, np.abs(out - ref).max()))
    h2 = SelfRefinedTeacher(balance='running', bal_step=float(d['bal_step'])); out2 = np.array([h2.step({v: F[v][i] for v in F}, None, T[d['ite'][i]]) for i in range(len(d['ite']))]); y = d['y']
    print('causal z-score floor instead: max difference %.1e, arg-max agreement %.3f | accuracy plain %.3f, refined (reference) %.3f, refined (causal floor) %.3f' % (np.abs(out2 - ref).max(), (out2.argmax(1) == ref.argmax(1)).mean(), (T[d['ite']].argmax(1) == y).mean(), (ref.argmax(1) == y).mean(), (out2.argmax(1) == y).mean()))
