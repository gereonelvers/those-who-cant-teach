"""Streaming reference, round 18: RobustHeadsTC = insession_stream12.RobustHeadsV27 + a TIME-COHERENT MODE behind a hard order gate.
With tc_z=None (default) every call goes to the parent class: identical to RobustHeadsV27.  With the mode configured, a stream whose detector
statistic never reaches tc_z is answered EXACTLY as by the parent (in the recordings and in 6,000 simulated permutations of the released
sessions the statistic stays below 4.7 under a random permutation; tc_z = 5).

The gate.  z_t = Sd / sqrt(m / 12) is the order detector's statistic the parent already keeps (its soft weight is w = clip((z - 2) / 2, 0, 1)).
    on_t = [z_t >= tc_z]        tcm_t = on_t x (1 - g_t)      (g = the heads' recognition gate: the mode is for unrecognised streams)
Piece 1, shorter ramp (tc_T, 45):  r_t = min(1, t / (90 - tcm_t x (90 - tc_T)))  in the teaching path and in the product.
Piece 2, cue-cycle filter (cycle=dict(h, pG, gamma, rho, eps, b1, b0) or None): an output filter, applied while on_t and g_t < 0.5.
    Assumption, stated: in SOME runs of a stream (the Graz interface in the release) the cue at position p of the run is CYC[p % 3] with
    probability h (0.56; W, S, M cycle with too few shuffling swaps); in the other runs cues are unstructured.  Nothing is assumed about the
    number of runs, their length or their class counts.  Hidden state per window: B (no structure) or G with one of three cycle offsets.
      run boundary: jump_t = log( median squared state distance of window t to the 5 windows before it / median squared distance between
                    consecutive windows over the last 30 ), pb_t = clip(sigmoid(b1 jump_t + b0), 0.002, 0.98)  (1 / 33 before window 6, 0.98 at t = 0)
      transition:   belief <- pb_t x init_t + (1 - pb_t) x slip(belief);  init_t = [1 - pG, G whose cycle starts at t with rho, others (1 - rho) / 2];
                    slip: with probability eps the cycle advances by one position (a missing trial)
      prior of the window:  pi_t(k) = sum_state belief(state) P(k | state),  P(k | G, o) = h if k = CYC[(t + o) % 3] else (1 - h) / 2,  P(k | B) = 1 / 3
      output:       normalise(out_t ** gamma x pi_t) while the filter is applied, else out_t;   belief <- belief x (E @ out_t ** gamma), normalised
                    (the belief is tracked from the first window whether or not the filter is applied; it never feeds back into the heads)
    The class-count prior of a run ("every cue equally often") is NOT part of the mode: with true run boundaries and lengths it is worth
    -0.05 / -0.03 (the output balance already covers it).
Recommended: TC_18 below (tc_z 5, tc_T 45, cycle with the release's constants).  Evidence, limits and what was dropped:
reports/track2/insession-search-r18.json.  Per-window cost of the mode: two medians and a 4-state update (see the self-test).

step(feats, state, p_pkg, t3, gate_raw, xfeats) as the parent.
  python -m track2.insession_stream18    mode off == RobustHeadsV27; mode on == track2/insession_r18_engine + insession_r18_lib.cycle_filter on recorded
                                         streams (time-coherent, permutation, recognised); permutation streams == mode off exactly; step time."""
import numpy as np
from track2.insession_stream4 import GAMMA, MIN_N, T_FULL, K0, _targets, _lsm
from track2.insession_stream8 import _nrm
from track2.insession_stream9 import _loo
from track2.insession_stream12 import RobustHeadsV27
CYC = np.array([2, 1, 0])                                       # class at cycle positions 0, 1, 2 in the release's label coding
CYCLE_18 = dict(h=0.5618, pG=0.5, gamma=2.0, rho=0.9, eps=0.01, b1=1.6169, b0=-4.6972)      # h: Graz runs of all ten released people; b1, b0: boundary model fitted on their time-coherent passes
TC_18 = dict(tc_z=5.0, tc_T=45.0, cycle=CYCLE_18)                # RobustHeadsTC(<the v27m arguments>, **TC_18)


class RobustHeadsTC(RobustHeadsV27):
    def __init__(self, *a, tc_z=None, tc_T=45.0, cycle=None, **kw):
        super().__init__(*a, **kw); self.tc_z, self.tc_T, self.cycle = tc_z, float(tc_T), (dict(cycle) if cycle else None)
        self.cons = []; self.cb = None if cycle is None else np.array([1 - cycle['pG']] + [cycle['pG'] / 3] * 3)

    def _cycle(self, out, t, gs, sst, apply):
        """cue-cycle filter of window t: gs = state Gram row of the earlier windows, sst = squared norm of the current state vector."""
        ss = np.asarray(self.ss[:t]); self.cons.append(float(sst + ss[t - 1] - 2.0 * gs[t - 1]) if t else 0.0)
        if self.cycle is None: return out
        c = self.cycle; pb = 0.98 if t == 0 else 1.0 / 33.0
        if t >= 6:
            jump = np.log(max(np.median(sst + ss[t - 5:t] - 2.0 * gs[t - 5:t]), 1e-12) / max(np.median(self.cons[max(1, t - 30):t]), 1e-12)); pb = float(np.clip(1.0 / (1.0 + np.exp(-(c['b1'] * jump + c['b0']))), 0.002, 0.98))
        h, pG, rho, eps = c['h'], c['pG'], c['rho'], c['eps']; b = self.cb; o0 = (-t) % 3; init = np.array([1 - pG] + [pG * (rho if o == o0 else (1 - rho) / 2) for o in range(3)])
        slip = np.array([b[0], (1 - eps) * b[1] + eps * b[3], (1 - eps) * b[2] + eps * b[1], (1 - eps) * b[3] + eps * b[2]]); b = pb * init + (1 - pb) * slip
        E = np.full((4, 3), 1 / 3)
        for o in range(3): E[1 + o] = (1 - h) / 2; E[1 + o, CYC[(t + o) % 3]] = h
        lo = c['gamma'] * np.log(np.maximum(out, 1e-12)); ev = np.exp(lo - lo.max()); res = out
        if apply: q = ev * (b @ E); res = q / q.sum()
        b = b * (E @ ev); self.cb = b / b.sum(); return res

    def step(self, feats, state, p_pkg, t3, gate_raw, xfeats=None):
        if self.tc_z is None: return super().step(feats, state, p_pkg, t3, gate_raw, xfeats)        # mode off: the parent class, untouched
        t = self.t; s = np.asarray(state, np.float64); p_pkg = np.asarray(p_pkg, np.float64); t3 = np.asarray(t3, np.float64); d = np.asarray(feats['D'], np.float64)      # d: UN-MAPPED D vector (order detector)
        gs = np.array(self.S) @ s if t else np.zeros(0)
        if t >= 3:                                                   # order detector
            D = (np.array(self.ss) + s @ s - 2.0 * gs) / len(s) + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dfeat) @ d)) / len(d)
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.w = float(np.clip((self.Sd / np.sqrt(self.m / 12.0) - self.z0) / (self.z1 - self.z0), 0, 1))
        if t + 1 > len(self.GS):
            G2 = np.zeros((2 * len(self.GS),) * 2); G2[:t, :t] = self.GS[:t, :t]; self.GS = G2
        self.GS[t, :t] = gs; self.GS[:t, t] = gs; self.GS[t, t] = s @ s
        nb = np.arange(t) if t <= self.K else np.argpartition(np.array(self.ss) - 2.0 * gs, self.K - 1)[:self.K]
        t3b = self._bal(t3, self.raw_t3, nb, 't'); Pb = self._bal(p_pkg, self.raw_p, nb, 'p')
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - self.gate_lo) / self.gate_width, 0, 1)); act = t >= MIN_N
        z = self.Sd / np.sqrt(self.m / 12.0) if self.m else 0.0; on = z >= self.tc_z; tcm = (1.0 - g) * float(on)              # NEW: the hard order gate; the mode is for unrecognised streams
        r = min(1.0, t / (T_FULL - tcm * (T_FULL - self.tc_T)))                                            # NEW: shorter ramp while the mode is on (teaching path and product)
        Tt = self._teacher(t3b, Pb, g)                                                                    # NEW: known_teacher
        Tp = self._targets_now(t3, act) if t else np.zeros((0, 3))
        fits = {}; lp = np.log(p_pkg); R = hs = None
        if act and self.xpart and self.xspec and xfeats is not None:        # state partialling: projection onto the top state components of the earlier windows
            Sp = self.GS[:t, :t]; s0 = Sp.mean(0); sm = Sp.mean(); ev, U = np.linalg.eigh(Sp - s0 - s0[:, None] + sm); rr = min(self.xpart, t - 1); Ur = U[:, -rr:]
            ks = gs - s0 - gs.mean() + sm; R = np.eye(t) - Ur @ Ur.T; hs = Ur @ ((Ur.T @ ks) / np.maximum(ev[-rr:], 1e-12))
        for v in list(self.spec) + (list(self.xspec) if xfeats is not None else []):
            if v in self.spec:
                z = np.asarray(feats[v], np.float64); lam = self.spec[v][0]
                if v in self.wmap: Vm, am = self.wmap[v]; z = z - Vm @ (am * (Vm.T @ z))                 # NEW: population metric (head kernels only)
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
            lp = lp + sum(a * r * (1 - sh * g) * H2[v] for v, (lam, a, sh) in self.spec.items()) + sum(a * r * (1 - self.xknown * g) * XH[u] for u, (lam, a, kind) in xs.items())      # NEW: xknown (sh holds known_shrink for O / D)
            L1 = {v: a * r * (1.0 if sh < 1.0 else (1.0 - g)) * H1[v] for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
            for v in self.spec: self.O1[v].append(tot - L1[v])
        else:
            for v in self.spec: self.O1[v].append(np.zeros(3))
        pm = _nrm(lp); out = self._bal(pm, self.mixed, nb, 'm')
        self.T.append(Tt); self.raw_t3.append(t3); self.raw_p.append(p_pkg); self.mixed.append(pm); self.S.append(s); self.ss.append(float(s @ s)); self.PB.append(Pb); self.Gt.append(g)
        self.Dfeat.append(d); self.dd.append(float(d @ d)); self.t += 1
        return self._cycle(out, t, gs, float(s @ s), on and g < 0.5)                                       # NEW: cue-cycle filter on the final posterior


if __name__ == '__main__':
    import time
    from track2.insession_r18_engine import engine
    from track2.insession_r18_lib import cycle_filter, aux, sessions, ZG
    from track2.insession_r14_lib import rsessions
    from track2.insession_stream8 import XSPEC
    from track2.insession_stream9 import RECOMMENDED_11B
    XS0 = {k: (l, a, '') for k, (l, a, n) in XSPEC.items()}; ARGS = dict(RECOMMENDED_11B, xspec=XS0)          # the recorded x views are already normalised; plain v27 heads (no metric: the mode does not touch it)
    XV = ('osc', 'sh', 'slow'); E27 = dict(partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3, ocw=0.25)
    def surrogate(G):
        ev, U = np.linalg.eigh(G); return U * np.sqrt(np.maximum(ev, 0))
    def replay(h, s, F, cs, cd):
        out = []; tt = []
        for i in range(len(s['p'])):
            t0 = time.perf_counter(); out.append(h.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}, F['S'][i] * cs, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in XV})); tt.append(time.perf_counter() - t0)
        return np.array(out), tt
    worst = dict(off=0.0, ramp=0.0, mode=0.0, perm=0.0); T0, T1 = [], []; c = CYCLE_18
    for fold, mode, seed in (('LOSO-P09', 'chrono', 0), ('LOSO-P05', 'runshuffle', 2), ('LOSO-P03', 'task', 0), ('LOSO-P09', 'shuffle', 1), ('LOSO-P02', 'shuffle', 4), ('S1k2', 'chrono', 0), ('S1k3', 'runshuffle', 1)):
        ss = rsessions(fold, mode, seed) if fold.startswith('S1k') else sessions(fold, mode, seed, light=True); A = aux(fold, mode, seed); ch = 0.0
        for s, a in zip(ss, A):
            F = {v: surrogate(s['G'][v]) for v in ('O', 'D', 'A', 'E', 'S', 'osc', 'sh', 'slow')}; n = len(s['p']); cs, cd = np.sqrt(n / s['nS']), np.sqrt(n / s['nD'])
            o_par, t_par = replay(RobustHeadsV27(**ARGS), s, F, cs, cd); o_off, _ = replay(RobustHeadsTC(**ARGS), s, F, cs, cd); T0 += t_par; worst['off'] = max(worst['off'], np.abs(o_off - o_par).max())
            o_r, _ = replay(RobustHeadsTC(**ARGS, tc_z=5.0, tc_T=45.0), s, F, cs, cd); e_r, cp = engine(s, comp=True, **E27, tc_z=5.0, tc_T=45.0); worst['ramp'] = max(worst['ramp'], np.abs(o_r - e_r).max())
            o_m, t_m = replay(RobustHeadsTC(**ARGS, **TC_18), s, F, cs, cd); T1 += t_m
            pb = 1 / (1 + np.exp(-(c['b1'] * a['jump'] + c['b0']))); pb[:6] = 1 / 33.0; pb[0] = 1.0; pb = np.clip(pb, 0.002, 0.98)
            e_m = cycle_filter(e_r, pb, (cp['z'] >= 5.0) & (cp['g'] < 0.5), h=c['h'], gamma=c['gamma'], pG=c['pG'], rho=c['rho'], eps=c['eps']); worst['mode'] = max(worst['mode'], np.abs(o_m - e_m).max()); ch = max(ch, np.abs(o_m - o_par).max())
            if mode == 'shuffle': worst['perm'] = max(worst['perm'], np.abs(o_m - o_par).max())
        print(fold, mode, seed, 'max |difference| so far', {k: '%.1e' % v for k, v in worst.items()}, '| largest change of an output by the mode in this pass %.3f' % ch, flush=True)
    print('off = mode off vs RobustHeadsV27;  ramp = gate + ramp vs insession_r18_engine;  mode = TC_18 vs engine + cycle_filter;  perm = TC_18 vs RobustHeadsV27 on the permutation passes')
    print('step time per window, one CPU thread: parent %.2f ms, with the mode %.2f ms' % (1e3 * np.mean(T0), 1e3 * np.mean(T1)))
