"""Streaming reference, round 11: RobustHeadsP = the v24 heads (insession_stream8.RobustHeadsX with retro 'gated'; identical with the new options
off) + STATE PARTIALLING of the x heads' views + BACK-TEACHING (co-training of the covariance heads and the x heads) [+ one optional piece, off].

Why.  tri3's posterior is a read-out of its stream features, so the teacher's run-specific class bias is a function of the run-specific offsets
of those features.  A kernel head on the same features, taught by teacher x consensus, can re-learn "offset -> bias" exactly; it then repeats
the teacher's run bias instead of averaging it out.  Removing from the x views what is predictable from the recording STATE (the 38-58 Hz
vector that already defines the balancing neighbourhoods; it identifies the run and carries almost no class information) blocks that path.

xpart = r  (recommended 4).  At every step, for every x view, on the earlier windows 0..t-1:
    Sc = double-centred state kernel of the earlier windows = U L U';   U_r, L_r = its top r eigenvectors / eigenvalues
    H  = U_r U_r'                       projection onto the top r state components (across windows)
    h  = U_r L_r^-1 U_r' ks             the current window's coordinates,  ks = its centred state-kernel row
    Kc' = (I - H) Kc (I - H),   kq' = (I - H) (kq - Kc h)        Kc, kq = the view's double-centred kernel / kernel row (before scaling)
  then the fit proceeds as in v24 with Kc', kq' (scale = trace(Kc') / t).  In feature terms: every x-view vector minus its least-squares
  regression on the top r principal components of the state vectors of the earlier windows; the current window's regressors are its own
  state's coordinates on those components.  The covariance heads' views are NOT partialled (it costs them 1.2 points label-free).
RECOMMENDED configuration of round 11:  RobustHeadsP(bal_step=<package bal_step>, **RECOMMENDED)  = v24 + xpart 4 + back-teaching (weight 0.5,
  6 passes) + recognition-gate threshold 0.6 / width 0.3 for the heads.  Evidence: reports/track2/insession-search-r11.json.
ocw = c  (round 11b, default 0 = unchanged).  Balance of the FINAL OUTPUT only: its state-local mean (K nearest earlier outputs) becomes
  (1 - c) x that mean + c x (K0 uniform + this output + ALL earlier outputs) / (K0 + 1 + t); the detector blend with the time-local mean is kept, so
  time-coherent delivery is unchanged.  RECOMMENDED_11B = RECOMMENDED + ocw 0.25 (reports/track2/insession-search-r11b.json: the only change of
  the follow-up that clears the noise, and only for recognised one-released-session streams under a random permutation).
tpart = r  (optional, off).  Teacher targets of the earlier windows: after v24's re-balancing, the regression of their log posterior on the top r
  components of the state kernel of ALL delivered windows (current included) is removed; `tgated` blends with the arrival targets by the
  order detector's weight.  It gains about as much as xpart but the two do not add.
back = b, back_iters = k.  BACK-TEACHING (co-training between the two families of views, possible once the x views are partialled; without xpart
  it gains nothing).  After the x heads are fitted, k times:
      every covariance head v is fitted again on   teacher x LOO outputs of the OTHER covariance heads x (LOO outputs of the x heads) ** b
      [if not the last pass: the covariance heads' LOO outputs under these fits replace the old ones, and the x heads are fitted again on
       teacher x that consensus; their new LOO outputs feed the next pass]
  The last fits of both families enter the product; for a recognised stream (g > 0) the covariance heads' log outputs are
  g x (their v24 second-round fit) + (1 - g) x (the back-taught fit), so a fully recognised stream is answered exactly as by v24.  LOO = leave-one-out outputs of the earlier windows under the current fit (closed form from the
  already inverted kernel matrix), so each pass costs matrix-vector products only.  gate_lo / gate_width: the heads' recognition gate
  g = clip((running mean of the raw gate - gate_lo) / gate_width, 0, 1); v24 uses 0.3 / 0.4.

step(feats, state, p_pkg, t3, gate_raw, xfeats) as insession_stream8.RobustHeadsX.step; state = insession_stream8.state_vector_unscaled.
Extra work per window: one eigen-decomposition of the (t x t) state kernel and two (t x t) products per x view.
  python -m track2.insession_stream9     equality with insession_stream8.RobustHeadsX (options off), with the round-11 engine on recorded
                                         streams of the real fold packages (strangers and recognised people), step time."""
import numpy as np
from track2.insession_stream4 import SPEC_V19, GAMMA, BETA_H, MIN_N, T_FULL, K_NB, K0, _targets, _lsm
from track2.insession_stream8 import XSPEC, _nrm
RECOMMENDED = dict(xspec=XSPEC, xpart=4, back=0.5, back_iters=6, gate_lo=0.6, gate_width=0.3)      # RobustHeadsP(bal_step=<package bal_step>, **RECOMMENDED)
RECOMMENDED_11B = dict(RECOMMENDED, ocw=0.25)                                                       # round 11b: + cumulative mean in the output balance

def _loo(Q, A, Mi):
    zl = BETA_H * (Q - A / np.maximum(np.diag(Mi), 1e-9)[:, None]); zl = zl - zl.max(1, keepdims=True); return zl - np.log(np.exp(zl).sum(1, keepdims=True))

class RobustHeadsP:
    def __init__(self, spec=SPEC_V19, xspec=XSPEC, xpart=0, tpart=0, tgated=True, back=0.0, back_iters=1, gate_lo=0.3, gate_width=0.4, K=K_NB, z0=2.0, z1=4.0, bal_step=0.05, xgamma=GAMMA, cap=256, ocw=0.0):
        self.spec, self.xspec, self.xpart, self.tpart, self.tgated, self.back = spec, xspec or {}, int(xpart), int(tpart), tgated, float(back)
        self.back_iters, self.gate_lo, self.gate_width = int(back_iters), float(gate_lo), float(gate_width); self.ocw = float(ocw)
        self.K, self.z0, self.z1, self.bal_step, self.xgamma = K, z0, z1, bal_step, xgamma
        self.t = 0; self.gsum = 0.0; views = list(spec) + list(self.xspec)
        self.Z = {v: [] for v in views}; self.G = {v: np.zeros((cap, cap)) for v in views}; self.S = []; self.ss = []
        self.T = []; self.O1 = {v: [] for v in spec}; self.raw_t3 = []; self.raw_p = []; self.mixed = []; self.PB = []; self.Gt = []
        self.Sd = 0.0; self.m = 0; self.w = 0.0; self.qt = {}; self.Dfeat = []; self.dd = []
        self.s1 = {}; self.s2 = {}; self.sdsum = {}; self.GS = np.zeros((cap, cap))

    def _bal(self, P, hist, nb, key):
        qt = self.qt.get(key, np.full(3, 1 / 3)); qt = qt + max(1.0 / (3.0 + self.t + 1), self.bal_step) * (P - qt); self.qt[key] = qt
        qs = (K0 / 3.0 + P + (np.array(hist)[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb))
        if key == 'm' and self.ocw > 0:      # round 11b: the FINAL OUTPUT's state-local mean is mixed with the cumulative mean over all earlier outputs
            qs = (1 - self.ocw) * qs + self.ocw * (K0 / 3.0 + P + (np.array(hist).sum(0) if len(hist) else 0.0)) / (K0 + 1 + len(hist))
        q = self.w * qt + (1 - self.w) * qs; r = P / np.maximum(q, 1e-6); return r / r.sum()

    def _xnorm(self, v, f, kind):
        if kind != 'cz': return f
        n = self.t + 1; self.s1[v] = self.s1.get(v, 0.0) + f; self.s2[v] = self.s2.get(v, 0.0) + f * f; m = self.s1[v] / n
        sd = np.sqrt(np.maximum(self.s2[v] / n - m * m, 0.0)) if n > 1 else np.ones_like(f)
        if n > 5: self.sdsum[v] = self.sdsum.get(v, 0.0) + sd
        return (f - m) / np.maximum(sd, 0.1 * np.maximum(self.sdsum[v] / (n - 5) if n > 5 else sd, 1e-6))

    def _targets_now(self, t3, act):
        """teacher targets of the windows 0..t-1 as known at step t: v24's detector-gated re-balancing [+ state regression]."""
        t = self.t; Ta = np.array(self.T); Tp = Ta
        if self.w < 1.0:
            P = np.vstack([np.array(self.raw_t3).reshape(-1, 3), t3[None]]); ss = np.append(self.ss, self.GS[t, t]); D = ss[:, None] + ss[None] - 2.0 * self.GS[:t + 1, :t + 1]; np.fill_diagonal(D, np.inf); k = min(self.K, t)
            idx = np.argpartition(D, k - 1, axis=1)[:, :k] if t > k else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
            q = (K0 / 3 + P + P[idx].sum(1)) / (K0 + 1 + idx.shape[1]); r = P / np.maximum(q, 1e-6); Tr = (r / r.sum(1, keepdims=True))[:t]; g = np.array(self.Gt)[:, None]
            Tp = self.w * Ta + (1 - self.w) * ((1 - g) * Tr + g * np.array(self.PB))
        if self.tpart and act:
            Sf = self.GS[:t + 1, :t + 1]; f0 = Sf.mean(0); U = np.linalg.eigh(Sf - f0 - f0[:, None] + Sf.mean())[1][:, -self.tpart:]
            Y1 = np.vstack([np.log(np.maximum(Tp, 1e-9)), np.log(np.maximum(t3 / t3.sum(), 1e-9))[None]]); Tr = _nrm(Y1 - U @ (U.T @ (Y1 - Y1.mean(0))))[:t]
            Tp = self.w * Ta + (1 - self.w) * Tr if self.tgated else Tr
        return Tp

    def step(self, feats, state, p_pkg, t3, gate_raw, xfeats=None):
        t = self.t; s = np.asarray(state, np.float64); p_pkg = np.asarray(p_pkg, np.float64); t3 = np.asarray(t3, np.float64); d = np.asarray(feats['D'], np.float64)
        gs = np.array(self.S) @ s if t else np.zeros(0)
        if t >= 3:                                                   # order detector
            D = (np.array(self.ss) + s @ s - 2.0 * gs) / len(s) + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dfeat) @ d)) / len(d)
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.w = float(np.clip((self.Sd / np.sqrt(self.m / 12.0) - self.z0) / (self.z1 - self.z0), 0, 1))
        if t + 1 > len(self.GS):
            G2 = np.zeros((2 * len(self.GS),) * 2); G2[:t, :t] = self.GS[:t, :t]; self.GS = G2
        self.GS[t, :t] = gs; self.GS[:t, t] = gs; self.GS[t, t] = s @ s
        nb = np.arange(t) if t <= self.K else np.argpartition(np.array(self.ss) - 2.0 * gs, self.K - 1)[:self.K]
        t3b = self._bal(t3, self.raw_t3, nb, 't'); Pb = self._bal(p_pkg, self.raw_p, nb, 'p')
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - self.gate_lo) / self.gate_width, 0, 1)); Tt = (1 - g) * t3b + g * Pb; r = min(1.0, t / T_FULL); act = t >= MIN_N
        Tp = self._targets_now(t3, act) if t else np.zeros((0, 3))
        fits = {}; lp = np.log(p_pkg); R = hs = None
        if act and self.xpart and self.xspec and xfeats is not None:        # state partialling: projection onto the top state components of the earlier windows
            Sp = self.GS[:t, :t]; s0 = Sp.mean(0); sm = Sp.mean(); ev, U = np.linalg.eigh(Sp - s0 - s0[:, None] + sm); rr = min(self.xpart, t - 1); Ur = U[:, -rr:]
            ks = gs - s0 - gs.mean() + sm; R = np.eye(t) - Ur @ Ur.T; hs = Ur @ ((Ur.T @ ks) / np.maximum(ev[-rr:], 1e-12))
        for v in list(self.spec) + (list(self.xspec) if xfeats is not None else []):
            if v in self.spec: z = np.asarray(feats[v], np.float64); lam = self.spec[v][0]
            else: z = self._xnorm(v, np.asarray(xfeats[v], np.float64), self.xspec[v][2]); lam = self.xspec[v][0]
            Gv = self.G[v]; gk = np.array(self.Z[v]) @ z if t else np.zeros(0)
            if act:
                Gp = Gv[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; kq = gk - m0 - gk.mean() + mm
                if R is not None and v in self.xspec: kq = R @ (kq - Kc @ hs); Kc = R @ Kc @ R.T
                sc = np.trace(Kc) / t; fits[v] = (kq / sc, np.linalg.inv(Kc / sc + lam * np.eye(t))) if sc > 1e-12 else None
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2); G2[:t, :t] = Gv[:t, :t]; self.G[v] = Gv = G2
            Gv[t, :t] = gk; Gv[:t, t] = gk; Gv[t, t] = z @ z; self.Z[v].append(z)
        if act:
            q1 = _targets(Tp); lT = np.log(Tp); H1 = {}; H2 = {}; LO = {}; cons = 0.0; uni = np.full(3, np.log(1 / 3)); xs = self.xspec if xfeats is not None else {}
            for v, (lam, a, sh) in self.spec.items():
                tw = 1.0 if sh < 1.0 else 1.0 - g
                if fits[v] is None: H1[v] = H2[v] = uni; LO[v] = np.tile(uni, (t, 1)); continue
                kq, Mi = fits[v]; H1[v] = _lsm(kq @ (Mi @ q1))
                Q = _targets(_nrm(lT + np.array(self.O1[v]))); A = Mi @ Q; H2[v] = _lsm(kq @ A)          # second round: teacher x the OTHER heads' first-round outputs at arrival
                if xs: LO[v] = _loo(Q, A, Mi); cons = cons + a * r * tw * LO[v]                          # leave-one-out outputs of the earlier windows under this fit
            XH = {}; xloo = 0.0; tws = {v: (1.0 if sh < 1.0 else 1.0 - g) for v, (lam, a, sh) in self.spec.items()}
            def xfit(cons_, want_loo):
                q = np.maximum(_nrm(lT + cons_), 1e-6) ** self.xgamma; q /= q.sum(1, keepdims=True)
                for _ in range(8): q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
                Qx = q - q.mean(0); xl = 0.0
                for u, (lam, a, kind) in xs.items():
                    if fits[u] is None: XH[u] = uni; xl = xl + a * r * (1 - g) * np.tile(uni, (t, 1)) if want_loo else xl; continue
                    kq, Mi = fits[u]; A = Mi @ Qx; XH[u] = _lsm(kq @ A)
                    if want_loo: xl = xl + a * r * (1 - g) * _loo(Qx, A, Mi)
                return xl
            if xs:
                xloo = xfit(cons, self.back > 0); H2a = dict(H2)
                for it in range(self.back_iters if self.back > 0 else 0):         # back-teaching: the x heads teach the covariance heads [and are re-taught by them]
                    last = it == self.back_iters - 1; N2 = {}
                    for v, (lam, a, sh) in self.spec.items():
                        if fits[v] is None: N2[v] = LO[v]; continue
                        kq, Mi = fits[v]; Q = _targets(_nrm(lT + cons - a * r * tws[v] * LO[v] + self.back * xloo)); A = Mi @ Q; H2[v] = _lsm(kq @ A)
                        if not last: N2[v] = _loo(Q, A, Mi)
                    if not last: LO = N2; cons = sum(a * r * tws[v] * LO[v] for v, (lam, a, sh) in self.spec.items()); xloo = xfit(cons, True)
                if self.back > 0 and g > 0: H2 = {v: g * H2a[v] + (1 - g) * H2[v] for v in self.spec}          # recognised stream: the covariance heads keep their v24 fits
            lp = lp + sum(a * r * (1 - sh * g) * H2[v] for v, (lam, a, sh) in self.spec.items()) + sum(a * r * (1 - g) * XH[u] for u, (lam, a, kind) in xs.items())
            L1 = {v: a * r * (1.0 if sh < 1.0 else (1.0 - g)) * H1[v] for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
            for v in self.spec: self.O1[v].append(tot - L1[v])
        else:
            for v in self.spec: self.O1[v].append(np.zeros(3))
        pm = _nrm(lp); out = self._bal(pm, self.mixed, nb, 'm')
        self.T.append(Tt); self.raw_t3.append(t3); self.raw_p.append(p_pkg); self.mixed.append(pm); self.S.append(s); self.ss.append(float(s @ s)); self.PB.append(Pb); self.Gt.append(g)
        self.Dfeat.append(d); self.dd.append(float(d @ d)); self.t += 1
        return out


if __name__ == '__main__':
    import time
    from track2.insession_stream8 import RobustHeadsX
    from track2.insession_r11_engine import engine, X24
    from track2.insession_r11_lib import sessions
    XS0 = {k: (l, a, '') for k, (l, a, n) in XSPEC.items()}          # the recorded x views are already normalised by the package
    def surrogate(G):
        ev, U = np.linalg.eigh(G); return U * np.sqrt(np.maximum(ev, 0))                                  # vectors with the same Gram matrix
    def replay(h, s, F, cs, cd):
        out = []; tt = []
        for i in range(len(s['p'])):
            t0 = time.perf_counter(); out.append(h.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}, F['S'][i] * cs, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in ('osc', 'sh', 'slow')})); tt.append(time.perf_counter() - t0)
        return np.array(out), tt
    worst = dict(v24=0.0, pkg=0.0, xpart=0.0, tpart=0.0, back=0.0, all=0.0, recommended=0.0); times = {'v24': [], 'xpart': [], 'rec': []}; XV = ('osc', 'sh', 'slow')
    for fold, mode, seed in (('LOSO-P09', 'shuffle', 1), ('LOSO-P02', 'chrono', 0), ('LOSO-P10', 'runshuffle', 2), ('S1k2', 'shuffle', 0), ('LOSO-P05', 'task', 0)):
        for s in sessions(fold, mode, seed, light=True)[:2]:
            F = {v: surrogate(s['G'][v]) for v in ('O', 'D', 'A', 'E', 'S', 'osc', 'sh', 'slow')}; n = len(s['p']); cs, cd = np.sqrt(n / s['nS']), np.sqrt(n / s['nD'])   # the detector divides squared distances by the vector length
            ref = np.array([h.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}, F['S'][i] * cs, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in ('osc', 'sh', 'slow')}) for h in [RobustHeadsX(xspec=XS0, retro='gated')] for i in range(n)])
            o, tt = replay(RobustHeadsP(xspec=XS0), s, F, cs, cd); times['v24'] += tt; worst['v24'] = max(worst['v24'], np.abs(o - ref).max()); worst['pkg'] = max(worst['pkg'], np.abs(o - s['P']).max())
            o, tt = replay(RobustHeadsP(xspec=XS0, xpart=3), s, F, cs, cd); times['xpart'] += tt; worst['xpart'] = max(worst['xpart'], np.abs(o - engine(s, partial=('pc', 3), pviews=('osc', 'sh', 'slow'))[0]).max())
            o, _ = replay(RobustHeadsP(xspec=XS0, tpart=3), s, F, cs, cd); worst['tpart'] = max(worst['tpart'], np.abs(o - engine(s, tpart=3, tkeep=True)[0]).max())
            o, _ = replay(RobustHeadsP(xspec=XS0, back=1.0), s, F, cs, cd); worst['back'] = max(worst['back'], np.abs(o - engine(s, back=1.0, back_g=True)[0]).max())
            o, _ = replay(RobustHeadsP(xspec=XS0, xpart=3, tpart=3, tgated=False, back=0.5), s, F, cs, cd); worst['all'] = max(worst['all'], np.abs(o - engine(s, partial=('pc', 3), pviews=('osc', 'sh', 'slow'), tpart=3, tkeep=True, tgated=False, back=0.5, back_g=True)[0]).max())
            o, tt = replay(RobustHeadsP(**dict(RECOMMENDED, xspec=XS0)), s, F, cs, cd); times['rec'] += tt
            worst['recommended'] = max(worst['recommended'], np.abs(o - engine(s, partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3)[0]).max())
            from track2 import insession_r11b_engine as eb
            o, _ = replay(RobustHeadsP(**dict(RECOMMENDED_11B, xspec=XS0)), s, F, cs, cd); worst['r11b'] = max(worst.get('r11b', 0.0), np.abs(o - eb.engine(s, partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3, ocw=0.25)[0]).max())
        print(fold, mode, seed, 'max |RobustHeadsP - reference| so far', {k: '%.1e' % v for k, v in worst.items()}, flush=True)
    print('v24 = options off vs insession_stream8.RobustHeadsX(retro gated);  pkg = options off vs the REAL fold package output of the same pass;  xpart / tpart / back / all = vs the round-11 engine')
    print('step time per window, one CPU thread (surrogate vectors of length n): v24 heads %.2f ms (p95 %.2f), with xpart 3: %.2f ms (p95 %.2f), RECOMMENDED %.2f ms (p95 %.2f, max %.2f)' % (
        1e3 * np.mean(times['v24']), 1e3 * np.quantile(times['v24'], .95), 1e3 * np.mean(times['xpart']), 1e3 * np.quantile(times['xpart'], .95), 1e3 * np.mean(times['rec']), 1e3 * np.quantile(times['rec'], .95), 1e3 * np.max(times['rec'])))
