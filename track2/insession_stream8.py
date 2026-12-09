"""Streaming reference, round 10: RobustHeadsX = RobustHeads with the order detector (insession_stream4.RobustHeadsAuto, the v22 heads; unchanged
when xspec is empty) + HEADS ON THE TEACHER NETWORK'S FEATURES, taught with the roles swapped, + optional retrospective re-balancing.

X heads.  Per delivered window tri3 also returns the inputs of its three stream heads (track2.pop_plain.PopBranch.step_features: "osc" S*1152,
"sh" S*2280, "slow" S*640, seeds concatenated; no extra forward pass).  Kernel-ridge heads on those vectors are fitted on the EARLIER windows and
multiply the output like the covariance heads.  Their targets are NOT tri3's posterior alone (a kernel head on tri3's own features would mostly
repeat tri3's read-out) but   teacher x CONSENSUS OF THE COVARIANCE HEADS,   the consensus being the covariance heads' LEAVE-ONE-OUT outputs under
the fit of the current step (every earlier window scored by heads that were not fitted on it):
    cov head v, second round (as v22):  Q_v = targets(T2_v[:t]),  A_v = (K_v + lam_v I)^-1 Q_v,  H2_v(t) = lsm(beta k_v A_v)
    leave-one-out for the earlier windows:  LOO_v(i) = lsm(beta (Q_v(i) - A_v(i) / [(K_v + lam_v I)^-1]_ii))
    consensus(i) = sum_v a_v r_t tw_v LOO_v(i)                 tw_v = 1 for O / D, (1 - g_t) for the strangers-only heads (as v22's co-teaching)
    Px(i) = normalise(T(i) * exp(consensus(i))),   Qx = Sinkhorn_8(Px ** xgamma) - mean
    x head u:  Hx_u(t) = lsm(beta k_u (K_u + lam_u I)^-1 Qx);   log output += a_u r_t (1 - g_t) Hx_u(t)       (strangers only, like A / E)
  The x heads teach nobody (feeding them back into the covariance heads' targets helps in time-coherent orders and hurts under a random
  permutation; reports/track2/insession-search-r10.json), and the package output stays out of everything the heads teach each other.
  Feature normalisation: "osc" and "slow" by a running z-score over the delivered windows (cumulative mean / sd with the causal floor of
  insession_stream6.SelfRefinedTeacher), "sh" as is.  Nothing uses the delivery index as time.
retro='gated' (RETROSPECTIVE RE-BALANCING, detector-gated).  v22 keeps the teacher target computed when a window arrived, balanced over its K nearest
  EARLIER windows in state space; under a random permutation the early windows had almost no same-run neighbours then.  At every step the target
  of EVERY earlier window i is recomputed:
      q_i = (K0 u + P_i + sum of raw tri3 posteriors over the K nearest windows of i among ALL delivered windows, the current one included) / (K0 + 1 + K)
      retro_i = (1 - g_i) normalise(P_i / q_i) + g_i Pb_i                (g_i, Pb_i: the gate and balanced package posterior stored at arrival)
      target_i = w_t * (target made at arrival) + (1 - w_t) * retro_i    (w_t: the order detector's weight now; time-coherent delivery keeps v22's targets)
  retro=True is the ungated form (retro_i with the recomputed time-local mean blended in by w_t): better under a random permutation only.
STATE VECTOR (recommended change outside this class): feed  state = T * c  instead of  T / sd_hi,  T = the 38-58 Hz tangent vector of
  insession_stream4.state_vector before the division, c = 1 / sqrt(mean(sd_hi ** 2)) (one scalar, keeps the detector's scale).  Dividing every
  coordinate by its training sd lowers the share of same-run windows among the 10 nearest neighbours from 0.74 to 0.60 (ten strangers).

RECOMMENDED configuration of round 10:  RobustHeadsX(bal_step=<package bal_step>, **RECOMMENDED)  with  state = state_vector_unscaled(raw window).
Evidence: reports/track2/insession-search-r10.json ("5 FINAL candidates": F8).

step(feats, state, p_pkg, t3, gate_raw, xfeats=None) -> final posterior (no balancing afterwards)
  feats / state / p_pkg / t3 / gate_raw   exactly as insession_stream4.RobustHeadsAuto.step
  xfeats   {'osc': (S*1152,), 'sh': (S*2280,), 'slow': (S*640,)}  tri3 head inputs of this window (float32 is fine)
Extra state per stream: one Gram matrix per x view, three running sums per z-scored view.  No new fit-time statistic.

  python -m track2.insession_stream8        equality with insession_stream4.RobustHeadsAuto (no x heads) and with the round-10 engine (bed and
                                            full-deep harness streams, two orders); step time."""
import numpy as np
from track2.insession_stream4 import SPEC_V19, GAMMA, BETA_H, MIN_N, T_FULL, K_NB, K0, _targets, _lsm
XSPEC = {'osc': (0.3, 0.3, 'cz'), 'sh': (0.3, 0.15, ''), 'slow': (0.3, 0.15, 'cz')}        # view: (ridge, exponent, normalisation)
RECOMMENDED = dict(xspec=XSPEC, retro='gated')                                              # RobustHeadsX(bal_step=<package bal_step>, **RECOMMENDED), fed with state_vector_unscaled

def state_vector_unscaled(x, isq_hi, sd_hi, sfreq=120.0):
    """the state vector of insession_stream4.state_vector WITHOUT the per-coordinate division by sd_hi, times one scalar that keeps the detector's scale."""
    from track2.insession_stream4 import state_vector
    return state_vector(x, isq_hi, sd_hi, sfreq) * sd_hi / np.sqrt(np.mean(sd_hi ** 2))

def _nrm(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

class RobustHeadsX:
    def __init__(self, spec=SPEC_V19, xspec=XSPEC, K=K_NB, z0=2.0, z1=4.0, bal_step=0.05, xgamma=GAMMA, retro=False, cap=256):
        self.spec, self.xspec, self.K, self.z0, self.z1, self.bal_step, self.xgamma, self.retro = spec, xspec or {}, K, z0, z1, bal_step, xgamma, retro
        self.t = 0; self.gsum = 0.0; views = list(spec) + list(self.xspec)
        self.Z = {v: [] for v in views}; self.G = {v: np.zeros((cap, cap)) for v in views}; self.S = []; self.ss = []
        self.T = []; self.O1 = {v: [] for v in spec}; self.raw_t3 = []; self.raw_p = []; self.mixed = []; self.PB = []; self.Gt = []
        self.Sd = 0.0; self.m = 0; self.w = 0.0; self.qt = {}; self.Dfeat = []; self.dd = []
        self.s1 = {}; self.s2 = {}; self.sdsum = {}; self.GS = np.zeros((cap, cap))

    def _bal(self, P, hist, nb, key):
        qt = self.qt.get(key, np.full(3, 1 / 3)); qt = qt + max(1.0 / (3.0 + self.t + 1), self.bal_step) * (P - qt); self.qt[key] = qt
        qs = (K0 / 3.0 + P + (np.array(hist)[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb)); q = self.w * qt + (1 - self.w) * qs; r = P / np.maximum(q, 1e-6); return r / r.sum()

    def _xnorm(self, v, f, kind):
        if kind != 'cz': return f
        n = self.t + 1; self.s1[v] = self.s1.get(v, 0.0) + f; self.s2[v] = self.s2.get(v, 0.0) + f * f; m = self.s1[v] / n
        sd = np.sqrt(np.maximum(self.s2[v] / n - m * m, 0.0)) if n > 1 else np.ones_like(f)
        if n > 5: self.sdsum[v] = self.sdsum.get(v, 0.0) + sd
        return (f - m) / np.maximum(sd, 0.1 * np.maximum(self.sdsum[v] / (n - 5) if n > 5 else sd, 1e-6))

    def _retro_targets(self, t3):
        """teacher targets of the windows 0..t-1 as known at step t (retro=True)."""
        t = self.t; P = np.vstack([np.array(self.raw_t3).reshape(-1, 3), t3[None]]); ss = np.append(self.ss, self.GS[t, t]); D = ss[:, None] + ss[None] - 2.0 * self.GS[:t + 1, :t + 1]; np.fill_diagonal(D, np.inf); k = min(self.K, t)
        idx = np.argpartition(D, k - 1, axis=1)[:, :k] if t > k else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
        q = (K0 / 3 + P + P[idx].sum(1)) / (K0 + 1 + idx.shape[1])
        if self.w > 0 and self.retro != 'gated':
            a = np.full(3, 1 / 3); qa = np.empty_like(P)
            for i in range(t + 1): a = a + max(1.0 / (3.0 + i + 1), self.bal_step) * (P[i] - a); qa[i] = a
            q = self.w * qa + (1 - self.w) * q
        r = P / np.maximum(q, 1e-6); Tp = (r / r.sum(1, keepdims=True))[:t]; g = np.array(self.Gt)[:, None]; Tp = (1 - g) * Tp + g * np.array(self.PB)
        return self.w * np.array(self.T) + (1 - self.w) * Tp if self.retro == 'gated' else Tp

    def step(self, feats, state, p_pkg, t3, gate_raw, xfeats=None):
        t = self.t; s = np.asarray(state, np.float64); p_pkg = np.asarray(p_pkg, np.float64); t3 = np.asarray(t3, np.float64); d = np.asarray(feats['D'], np.float64)
        gs = np.array(self.S) @ s if t else np.zeros(0)
        if t >= 3:                                                   # order detector (RobustHeadsAuto)
            D = (np.array(self.ss) + s @ s - 2.0 * gs) / len(s) + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dfeat) @ d)) / len(d)
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.w = float(np.clip((self.Sd / np.sqrt(self.m / 12.0) - self.z0) / (self.z1 - self.z0), 0, 1))
        if t + 1 > len(self.GS):
            G2 = np.zeros((2 * len(self.GS),) * 2); G2[:t, :t] = self.GS[:t, :t]; self.GS = G2
        self.GS[t, :t] = gs; self.GS[:t, t] = gs; self.GS[t, t] = s @ s
        nb = np.arange(t) if t <= self.K else np.argpartition(np.array(self.ss) - 2.0 * gs, self.K - 1)[:self.K]
        t3b = self._bal(t3, self.raw_t3, nb, 't'); Pb = self._bal(p_pkg, self.raw_p, nb, 'p')
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - 0.3) / 0.4, 0, 1)); Tt = (1 - g) * t3b + g * Pb; r = min(1.0, t / T_FULL); act = t >= MIN_N
        Tp = (self._retro_targets(t3) if self.retro else np.array(self.T)) if t else np.zeros((0, 3))
        fits = {}; lp = np.log(p_pkg)
        for v in list(self.spec) + list(self.xspec):
            if v in self.spec: z = np.asarray(feats[v], np.float64); lam = self.spec[v][0]
            else: z = self._xnorm(v, np.asarray(xfeats[v], np.float64), self.xspec[v][2]); lam = self.xspec[v][0]
            Gv = self.G[v]; gk = np.array(self.Z[v]) @ z if t else np.zeros(0)
            if act:
                Gp = Gv[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t
                fits[v] = ((gk - m0 - gk.mean() + mm) / sc, np.linalg.inv(Kc / sc + lam * np.eye(t)))
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2); G2[:t, :t] = Gv[:t, :t]; self.G[v] = Gv = G2
            Gv[t, :t] = gk; Gv[:t, t] = gk; Gv[t, t] = z @ z; self.Z[v].append(z)
        if act:
            q1 = _targets(Tp); lT = np.log(Tp); H1 = {}; cons = 0.0
            for v, (lam, a, sh) in self.spec.items():
                kq, Mi = fits[v]; tw = 1.0 if sh < 1.0 else 1.0 - g; H1[v] = _lsm(kq @ (Mi @ q1))
                Q = _targets(_nrm(lT + np.array(self.O1[v]))); A = Mi @ Q                                   # second round: teacher x the OTHER heads' first-round outputs at arrival
                lp = lp + a * r * (1 - sh * g) * _lsm(kq @ A)
                if self.xspec:                                                                                # leave-one-out outputs of the earlier windows under this fit
                    zl = BETA_H * (Q - A / np.maximum(np.diag(Mi), 1e-9)[:, None]); zl = zl - zl.max(1, keepdims=True); cons = cons + a * r * tw * (zl - np.log(np.exp(zl).sum(1, keepdims=True)))
            if self.xspec:
                q = np.maximum(_nrm(lT + cons), 1e-6) ** self.xgamma; q /= q.sum(1, keepdims=True)
                for _ in range(8): q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
                Qx = q - q.mean(0)
                for u, (lam, a, kind) in self.xspec.items():
                    kq, Mi = fits[u]; lp = lp + a * r * (1 - g) * _lsm(kq @ (Mi @ Qx))
            L1 = {v: a * r * (1.0 if sh < 1.0 else (1.0 - g)) * H1[v] for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
            for v in self.spec: self.O1[v].append(tot - L1[v])
        else:
            for v in self.spec: self.O1[v].append(np.zeros(3))
        pm = _nrm(lp); out = self._bal(pm, self.mixed, nb, 'm')
        self.T.append(Tt); self.raw_t3.append(t3); self.raw_p.append(p_pkg); self.mixed.append(pm); self.S.append(s); self.ss.append(float(s @ s)); self.PB.append(Pb); self.Gt.append(g)
        self.Dfeat.append(d); self.dd.append(float(d @ d)); self.t += 1
        return out


if __name__ == '__main__':
    import sys, time
    from track2.insession_stream4 import RobustHeadsAuto
    from track2.insession_r10_engine import engine
    from track2 import insession_r10_run as rr, insession_r10_harness as hh
    from track2.insession_r10_lib import tri3_feats, BAL_STEP
    def surrogate(inp):
        F = {}
        for v in 'ODAES':
            ev, U = np.linalg.eigh(inp['G'][v]); F[v] = U * np.sqrt(np.maximum(ev, 0))                  # vectors with the same Gram matrix
        return F, np.sqrt(F['S'].shape[1] / inp['nS']), np.sqrt(F['D'].shape[1] / inp['nD'])           # the detector divides squared distances by the vector length
    def replay(h, inp, F, cs, cd, X=None):
        out = []; tt = []
        for i in range(len(inp['p'])):
            f = {v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}; t0 = time.perf_counter()
            out.append(h.step(f, F['S'][i] * cs, inp['p'][i], inp['t3'][i], inp['gate'][i] if inp.get('gate') is not None else 0.0, None if X is None else {v: X[v][i] for v in X})); tt.append(time.perf_counter() - t0)
        return np.array(out), tt
    eng_x = {v: (lam, a) for v, (lam, a, kind) in XSPEC.items()}; worst = dict(auto=0.0, x=0.0, xretro=0.0, recommended=0.0); times = []
    def rec(inp, F, cs, cd, X, bs):          # recommended configuration: x heads + un-scaled state vector + detector-gated retrospective re-balancing
        ev, U = np.linalg.eigh(inp['GN'] * inp['nscale'] ** 2); Fn = dict(F, S=U * np.sqrt(np.maximum(ev, 0)))
        o = replay(RobustHeadsX(bal_step=bs, retro='gated'), inp, Fn, np.sqrt(Fn['S'].shape[1] / inp['nS']), cd, X)[0]
        return np.abs(o - engine(inp, bal_step=bs, xspec=eng_x, xteach='swapT', xco='loo', nbset='allg', state='unscaled')[0]).max()
    for P, order in (('P09', 'random:1'), ('P05', 'chrono'), ('P03', 'runs:2')):                       # classical bed, gate 0, bal_step 0.02
        inp = rr.inputs(P, order)[0]; X = tri3_feats(P, order)[0]; F, cs, cd = surrogate(inp)
        for v in X: inp['G'][v] = (lambda Z: Z @ Z.T)(rr.causal_cz(X[v]) if XSPEC[v][2] == 'cz' else X[v].astype(np.float64))
        ref = np.array([h.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}, F['S'][i] * cs, inp['p'][i], inp['t3'][i], 0.0) for h in [RobustHeadsAuto(SPEC_V19, bal_step=BAL_STEP)] for i in range(len(inp['p']))])
        worst['auto'] = max(worst['auto'], np.abs(replay(RobustHeadsX(xspec=None, bal_step=BAL_STEP), inp, F, cs, cd)[0] - ref).max())
        o, tt = replay(RobustHeadsX(bal_step=BAL_STEP), inp, F, cs, cd, X); times += tt; worst['x'] = max(worst['x'], np.abs(o - engine(inp, xspec=eng_x, xteach='swapT', xco='loo')[0]).max())
        o, _ = replay(RobustHeadsX(bal_step=BAL_STEP, retro=True), inp, F, cs, cd, X); worst['xretro'] = max(worst['xretro'], np.abs(o - engine(inp, xspec=eng_x, xteach='swapT', xco='loo', nbset='all')[0]).max())
        worst['recommended'] = max(worst['recommended'], rec(inp, F, cs, cd, X, BAL_STEP))
        print(f'bed {P} {order}: max |RobustHeadsX - reference| so far', {k: '%.1e' % v for k, v in worst.items()}, flush=True)
    for k, seed in (('S3-P08', 1), ('S3-P03', 0)):                                                    # full-deep harness, recognition gate active, bal_step 0.05
        inp, o_, bs = hh.hinputs(k, seed, xfeat='causal'); F, cs, cd = surrogate(inp); X = {v: hh._H[k]['F'][v][o_] for v in ('osc', 'sh', 'slow')}
        ref = np.array([h.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}, F['S'][i] * cs, inp['p'][i], inp['t3'][i], inp['gate'][i]) for h in [RobustHeadsAuto(SPEC_V19, bal_step=bs)] for i in range(len(inp['p']))])
        worst['auto'] = max(worst['auto'], np.abs(replay(RobustHeadsX(xspec=None, bal_step=bs), inp, F, cs, cd)[0] - ref).max())
        o, tt = replay(RobustHeadsX(bal_step=bs), inp, F, cs, cd, X); worst['x'] = max(worst['x'], np.abs(o - engine(inp, bal_step=bs, xspec=eng_x, xteach='swapT', xco='loo')[0]).max())
        o, _ = replay(RobustHeadsX(bal_step=bs, retro=True), inp, F, cs, cd, X); worst['xretro'] = max(worst['xretro'], np.abs(o - engine(inp, bal_step=bs, xspec=eng_x, xteach='swapT', xco='loo', nbset='all')[0]).max())
        worst['recommended'] = max(worst['recommended'], rec(inp, F, cs, cd, X, bs))
        print(f'harness {k} order {seed} (gate max {inp["gate"].max():.2f}): max |RobustHeadsX - reference| so far', {k_: '%.1e' % v for k_, v in worst.items()}, flush=True)
    print('auto = xspec None vs insession_stream4.RobustHeadsAuto;  x / xretro / recommended (x heads + un-scaled state + gated retro) = vs the round-10 engine (insession_r10_engine, the code that produced the tables)')
    print('step time per window (4 covariance + 3 x heads, detector, balancing; surrogate student vectors of length n, real x vectors): mean %.2f ms, p95 %.2f ms, max %.2f ms' % (1e3 * np.mean(times), 1e3 * np.quantile(times, .95), 1e3 * np.max(times)))
