"""Streaming reference for gated-v27 (13 Nov): RobustHeadsV27 = insession_stream9.RobustHeadsP (the gated-v26 heads with the round-11b output
balance; IDENTICAL to RobustHeadsP(**RECOMMENDED_11B) with the new options off) + the heads-side options of the v27 stack study
(reports/track2/stack-v27.md, track2/stack_v27_*.py).  One class, one step(); everything is causal and reset with the stream.

New options (g = the heads' recognition gate of the current window, g = clip((running mean of the raw gate - gate_lo) / gate_width, 0, 1);
every option below is inactive while g = 0, i.e. for an unrecognised stream, except wmap):

known_teacher  'mix' (v17 ... v26):  T = (1 - g) * tri3 + g * package            (both balanced state-locally, as before)
               'prod':               T = normalise(max(tri3, 1e-6) * max(package, 1e-6) ** g)
               The teacher target the heads store for the window.  The same rule is used where v24's retrospective re-balancing rebuilds the
               targets of the earlier windows (with each earlier window's own g and its stored balanced package posterior).
known_shrink   s (None = keep the spec's value, 0.75 in v26): the O / D covariance heads enter the product with exponent a * r * (1 - s * g).
               Nothing else changes: O / D keep teaching the other heads at full weight, A / E stay off for a recognised stream (1 - g).
xknown         x (1.0 = v26): the teacher-feature heads (osc, sh, slow) enter the PRODUCT with a * r * (1 - x * g) instead of a * r * (1 - g).
               Their leave-one-out outputs keep the weight a * r * (1 - g) in what they hand to the back-teaching, and for g > 0 the covariance
               heads keep their second-round fit in proportion g, exactly as in v26.
wmap           {view: (V (d, r), a (r,))} for head views among O, D, E (track2/insession_r13_metric): the head input is mapped
               z' = z - V (a * (V'z)) before it enters the head's kernel; the order detector keeps the un-mapped D vector.  Same as
               insession_stream11.RobustHeadsT(wmap=...).  Not gated.

Recommended values: RECOMMENDED_V27 and METRIC_V27 below (known_teacher 'prod', known_shrink 0.6, xknown 0.5, wmap rank 32 / c 10).  The package-side piece of v27 (sf_recognise, thr 0.97, nmin 20, route + known) is
not in this class: it changes p_pkg and gate_raw, which are inputs here.

step(feats, state, p_pkg, t3, gate_raw, xfeats) as insession_stream9.RobustHeadsP.step.
  python -m track2.insession_stream12    equality with RobustHeadsP(**RECOMMENDED_11B) (options off) and with the study's engine
                                         (track2/stack_v27_lib.engine) for every option alone and all together, on recorded streams of the real
                                         fold packages: strangers, recognised streams, and the half-recognised stream that sf_recognise produces;
                                         step time."""
import numpy as np
from track2.insession_stream4 import GAMMA, MIN_N, T_FULL, K0, _targets, _lsm
from track2.insession_stream8 import _nrm
from track2.insession_stream9 import RobustHeadsP, RECOMMENDED_11B, _loo
# Recommended heads configuration of gated-v27 (reports/track2/stack-v27.md):  RobustHeadsV27(bal_step=<package bal_step>, **RECOMMENDED_V27, wmap=<metric of the fit>)
#   = xspec XSPEC, xpart 4, back 0.5, back_iters 6, gate_lo 0.6, gate_width 0.3, ocw 0.25   (v26 + round 11b)
#   + known_teacher 'prod', known_shrink 0.6, xknown 0.5                                    (recognised-stream stack)
#   + wmap = insession_r13_metric.fit_metric(head inputs of the training rows, groups person | session | class, rank 32, c 10) for O, D, E
RECOMMENDED_V27 = dict(RECOMMENDED_11B, known_teacher='prod', known_shrink=0.6, xknown=0.5)
METRIC_V27 = dict(rank=32, c=10.0)               # arguments of track2.insession_r13_metric.fit_metric for wmap


class RobustHeadsV27(RobustHeadsP):
    def __init__(self, *a, known_teacher='mix', known_shrink=None, xknown=1.0, wmap=None, **kw):
        super().__init__(*a, **kw)
        assert known_teacher in ('mix', 'prod'); self.known_teacher, self.xknown = known_teacher, float(xknown)
        if known_shrink is not None: self.spec = {v: (lam, a_, float(known_shrink) if sh < 1.0 else sh) for v, (lam, a_, sh) in self.spec.items()}
        self.wmap = {v: (np.asarray(V, np.float64), np.asarray(a_, np.float64)) for v, (V, a_) in (wmap or {}).items()}

    def _teacher(self, T, P, g):
        """teacher target from the balanced tri3 posterior T and the balanced package posterior P; g scalar or (n, 1)."""
        if self.known_teacher == 'mix': return (1 - g) * T + g * P
        l = np.log(np.maximum(T, 1e-6)) + g * np.log(np.maximum(P, 1e-6)); e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

    def _targets_now(self, t3, act):
        """teacher targets of the windows 0..t-1 as known at step t (v24's detector-gated re-balancing), with the teacher rule of this class."""
        t = self.t; Ta = np.array(self.T); Tp = Ta
        if self.w < 1.0:
            P = np.vstack([np.array(self.raw_t3).reshape(-1, 3), t3[None]]); ss = np.append(self.ss, self.GS[t, t]); D = ss[:, None] + ss[None] - 2.0 * self.GS[:t + 1, :t + 1]; np.fill_diagonal(D, np.inf); k = min(self.K, t)
            idx = np.argpartition(D, k - 1, axis=1)[:, :k] if t > k else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
            q = (K0 / 3 + P + P[idx].sum(1)) / (K0 + 1 + idx.shape[1]); r = P / np.maximum(q, 1e-6); Tr = (r / r.sum(1, keepdims=True))[:t]; g = np.array(self.Gt)[:, None]
            Tp = self.w * Ta + (1 - self.w) * self._teacher(Tr, np.array(self.PB), g)
        if self.tpart and act:
            Sf = self.GS[:t + 1, :t + 1]; f0 = Sf.mean(0); U = np.linalg.eigh(Sf - f0 - f0[:, None] + Sf.mean())[1][:, -self.tpart:]
            Y1 = np.vstack([np.log(np.maximum(Tp, 1e-9)), np.log(np.maximum(t3 / t3.sum(), 1e-9))[None]]); Tr = _nrm(Y1 - U @ (U.T @ (Y1 - Y1.mean(0))))[:t]
            Tp = self.w * Ta + (1 - self.w) * Tr if self.tgated else Tr
        return Tp

    def step(self, feats, state, p_pkg, t3, gate_raw, xfeats=None):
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
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - self.gate_lo) / self.gate_width, 0, 1)); r = min(1.0, t / T_FULL); act = t >= MIN_N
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
        return out


if __name__ == '__main__':
    import time
    from track2.insession_stream8 import XSPEC
    from track2.stack_v27_lib import engine, prep, REC, P1, P3
    XS0 = {k: (l, a, '') for k, (l, a, n) in XSPEC.items()}          # the recorded x views are already normalised by the package
    def surrogate(G):
        ev, U = np.linalg.eigh(G); return U * np.sqrt(np.maximum(ev, 0))                                  # vectors with the same Gram matrix
    def replay(h, s, F, cs, cd):
        out = []; tt = []
        for i in range(len(s['p'])):
            t0 = time.perf_counter(); out.append(h.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}, F['S'][i] * cs, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in ('osc', 'sh', 'slow')})); tt.append(time.perf_counter() - t0)
        return np.array(out), tt
    B = dict(RECOMMENDED_11B, xspec=XS0); E0 = dict(REC, **P1); rng = np.random.default_rng(0); assert {k: v for k, v in RECOMMENDED_V27.items() if k not in RECOMMENDED_11B} == dict(known_teacher='prod', known_shrink=0.6, xknown=0.5)
    CASES = {'off': ({}, {}), 'known_teacher prod': (dict(known_teacher='prod'), dict(kteach='prod')), 'known_shrink 0.5': (dict(known_shrink=0.5), dict(shrink_od=0.5)), 'xknown 0.5': (dict(xknown=0.5), dict(xsh=0.5)),
             'stack (prod, 0.5, 0.5)': (dict(known_teacher='prod', known_shrink=0.5, xknown=0.5), dict(P3)), 'RECOMMENDED_V27 (prod, 0.6, 0.5)': ({k: v for k, v in RECOMMENDED_V27.items() if k not in RECOMMENDED_11B}, dict(kteach='prod', shrink_od=0.6, xsh=0.5))}
    worst = {k: 0.0 for k in list(CASES) + ['off vs RobustHeadsP', 'wmap', 'wmap + stack']}; gmean = []; times = {'v26 + ocw': [], 'stack': [], 'stack + wmap': []}
    for fold, mode, seed, sf in (('S1k2', 'shuffle', 0, True), ('S1k2', 'chrono', 0, True), ('S1k3', 'runshuffle', 1, True), ('S1k2', 'task', 0, False), ('LOSO-P08', 'chrono', 0, False), ('LOSO-P09', 'shuffle', 1, False)):
        for s in prep(fold, mode, seed, sf=sf)[:2]:
            F = {v: surrogate(s['G'][v]) for v in ('O', 'D', 'A', 'E', 'S', 'osc', 'sh', 'slow')}; n = len(s['p']); cs, cd = np.sqrt(n / s['nS']), np.sqrt(n / s['nD'])   # the detector divides squared distances by the vector length
            gate = np.asarray(s['gate'], float); gmean.append(round(float(np.clip((np.cumsum(gate) / np.arange(1, n + 1) - 0.6) / 0.3, 0, 1).mean()), 2))
            ref, tt = replay(RobustHeadsP(**B), s, F, cs, cd); times['v26 + ocw'] += tt
            for name, (kw, ek) in CASES.items():
                o, tt = replay(RobustHeadsV27(**B, **kw), s, F, cs, cd); worst[name] = max(worst[name], float(np.abs(o - engine(s, **E0, **ek)[0]).max()))
                if name == 'off': worst['off vs RobustHeadsP'] = max(worst['off vs RobustHeadsP'], float(np.abs(o - ref).max()))
                if name.startswith('stack (prod, 0.5'): times['stack'] += tt
            # the metric: a random rank-8 map on the surrogate vectors of O / D / E (tests the mapping, the un-mapped detector vector and its combination with the other options)
            wm = {}; Ga = {}
            for v in 'ODE':
                Vm = np.linalg.qr(rng.normal(size=(n, 8)))[0]; am = rng.uniform(0.3, 0.9, 8); wm[v] = (Vm, am); Zm = F[v] - (F[v] @ Vm) * am @ Vm.T; Ga[v] = Zm @ Zm.T
            s2 = dict(s, Galt=Ga)
            o, _ = replay(RobustHeadsV27(**B, wmap=wm), s, F, cs, cd); worst['wmap'] = max(worst['wmap'], float(np.abs(o - engine(s2, **E0)[0]).max()))
            o, tt = replay(RobustHeadsV27(**dict(RECOMMENDED_V27, xspec=XS0), wmap=wm), s, F, cs, cd); worst['wmap + stack'] = max(worst['wmap + stack'], float(np.abs(o - engine(s2, **E0, kteach='prod', shrink_od=0.6, xsh=0.5)[0]).max())); times['stack + wmap'] += tt
        print(fold, mode, seed, 'sf_recognise inputs' if sf else 'recorded inputs', '| mean heads gate g of the sessions so far', gmean, '| max |RobustHeadsV27 - reference| so far', {k: '%.1e' % x for k, x in worst.items()}, flush=True)
    # the population metric with REAL head inputs (bed features of the fold; metric fitted on the other nine people), as in insession_stream11
    from track2.insession_r12_pop import own
    from track2.insession_r13_metric import metric
    from track2.insession_r13_lib import _loc
    from track2.insession_r11_lib import sessions
    wr = 0.0; tw = []
    for P, mode, seed in (('P03', 'shuffle', 2), ('P10', 'chrono', 0)):
        Zo = own(P); M = metric(P, 32, 10.0)
        for s in sessions('LOSO-' + P, mode, seed, light=True)[:1]:
            loc = _loc(P, s['rows']); n = len(loc); Fb = {v: Zo[v][loc] for v in 'ODE'}; F = {v: surrogate(s['G'][v]) for v in ('A', 'S', 'osc', 'sh', 'slow')}; cs = np.sqrt(n / s['nS'])
            Gw = {v: (lambda Zm: Zm @ Zm.T)(Fb[v] - (Fb[v] @ M[v][0].astype(np.float64)) * M[v][1] @ M[v][0].T.astype(np.float64)) for v in 'ODE'}; s2 = dict(s, G=dict(s['G'], D=Fb['D'] @ Fb['D'].T), Galt=Gw)
            h = RobustHeadsV27(**dict(RECOMMENDED_V27, xspec=XS0), wmap=M); o = []
            for i in range(n):
                t0 = time.perf_counter(); o.append(h.step({'O': Fb['O'][i], 'D': Fb['D'][i], 'A': F['A'][i], 'E': Fb['E'][i]}, F['S'][i] * cs, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in ('osc', 'sh', 'slow')})); tw.append(time.perf_counter() - t0)
            wr = max(wr, float(np.abs(np.array(o) - engine(s2, **E0, kteach='prod', shrink_od=0.6, xsh=0.5)[0]).max()))
        print('LOSO-' + P, mode, seed, 'rank-32 population metric on real head inputs: max |RobustHeadsV27(wmap) - engine with the mapped kernels| so far %.1e' % wr, flush=True)
    print("'off vs RobustHeadsP' = new options off vs insession_stream9.RobustHeadsP(**RECOMMENDED_11B); 'wmap + stack' = RECOMMENDED_V27 with a metric; every other entry = vs track2/stack_v27_lib.engine with the same options")
    print('step time per window, one CPU thread (surrogate vectors of length n): v26 + ocw %.2f ms, with the recognised-stream stack %.2f ms, stack + metric (rank 8 on surrogates) %.2f ms; metric rank 32 on real 5740 / 287 / 3280-dimensional head inputs %.2f ms' % (
        1e3 * np.mean(times['v26 + ocw']), 1e3 * np.mean(times['stack']), 1e3 * np.mean(times['stack + wmap']), 1e3 * np.mean(tw)))
