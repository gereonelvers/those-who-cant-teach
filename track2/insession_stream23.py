"""Streaming reference for the v29 micro-stack (14 Nov): RobustHeadsV29 = the gated-v28 heads (insession_stream12.RobustHeadsV27 with
insession_stream15.SPEC_2V, RECOMMENDED_V27 and the population metric) + the small options of the v29 study (reports/track2/stack-v29.md,
track2/stack_v29_*.py).  With every new option off, step() calls the parent class: IDENTICAL to the v28 heads.  One class, one step(); causal,
label-free, reset with the stream.

Common quantities of a window t:  g = the heads' recognition gate;  z = the order detector's statistic (the parent keeps it; its soft weight is
w = clip((z - 2) / 2, 0, 1));  on = [z >= zg]  with the HARD GATE zg (5.0: z stays below 4.7 under a random permutation, so a gated piece is
exactly inert there).  zg=None: on is always False.

tc_T      (None = off) TIME-COHERENT RAMP (round 18): while on, r = min(1, t / (90 - (1 - g) (90 - tc_T))) in the teaching path and in the product.
cycle     (None = off) CUE-CYCLE FILTER (round 18; insession_stream18.RobustHeadsTC._cycle, inherited): output filter while on and g < 0.5.
tmix      (None = off) dict(w, t_hold, t_end, floor=1e-3, det): EARLY TEACHER TERM (round 13): log product += u log(max(T, floor)),
          u = w clip((t_end - t) / (t_end - t_hold), 0, 1) (1 - g) x f,  T = the window's teacher target,
          det None: f = 1 | 'soft': f = 1 - w | 'gate': f = [not on]  (the term is for exchangeable delivery; it costs in recording order).
sched     (None = off) dict(head, pkg, teach, det=False): PRODUCT SCHEDULE (round 16, form b), values at the knots 0, 12, 30, 60, 90, 130, 200,
          linear in between.  In the product only: every head's weight uses head(t) in place of the ramp r, the package enters with exponent
          pkg(t), the teacher target with exponent teach(t); the result is mixed with the unchanged product as (1 - g) : g.  det True: only while on.
rid       (False = off) SECOND STATE VECTOR: step() receives state2 (the state vector / sqrt(500) and the run-identity vector of the window side by
          side: insession_stream14.sr_vector).  It replaces the state vector in the balancing neighbourhoods (teacher at arrival and in the
          retrospective re-balancing, package, final output) and, with rid_part, in the state partialling of the teacher-feature views.  The order
          detector and the cue-cycle boundary statistic keep the plain state vector.   rid_nb / rid_part False: only the other of the two uses.
          rid_gate True: while on, the plain state vector is used (tested: this LOSES the gain in time-coherent orders; default False).
          rid_known_off True: the second vector only while the stream is unrecognised (g = 0);  rid_part_known_off True: only its use in the
          partialling is restricted to g = 0.
guard     (None = off) dict(td, u0, u1, t_min, min_n): TEACHER-COHERENCE GUARD (round 19, as insession_stream19): step() receives tstreams (3, 3),
          the teacher's three stream posteriors; the heads' part of the product is scaled by c in [0, 1].
Order inside a window: heads' product -> sched -> tmix -> guard -> output balance -> cycle filter.

Recommended values: RECOMMENDED_V29 below (rid on, ungated, both uses; sched SCHED_B); OPTIONAL_V29 = the cue-cycle filter and the guard.
Evidence and what was not selected: reports/track2/stack-v29.md.
step(feats, state, p_pkg, t3, gate_raw, xfeats=None, state2=None, tstreams=None)
  python -m track2.insession_stream23    options off == the v28 heads; every option alone and the recommended set == track2/stack_v29_lib.engine on
                                         recorded streams (strangers in time-coherent and shuffled orders, recognised, half-recognised); step time."""
import numpy as np
from track2.insession_stream4 import GAMMA, MIN_N, T_FULL, K0, _targets, _lsm
from track2.insession_stream8 import _nrm
from track2.insession_stream9 import _loo
from track2.insession_stream12 import RobustHeadsV27, RECOMMENDED_V27
from track2.insession_stream15 import SPEC_2V
from track2.insession_stream18 import RobustHeadsTC, CYCLE_18
KNOTS = np.array([0.0, 12.0, 30.0, 60.0, 90.0, 130.0, 200.0])
V28 = dict(RECOMMENDED_V27, spec=SPEC_2V)                       # + bal_step of the package + wmap of the fit (two_view_wmap): the gated-v28 heads
SCHED_B = dict(head=[-0.027, 0.192, 0.437, 0.698, 0.906, 1.010, 1.059], pkg=[1.126, 1.104, 1.055, 1.012, 1.000, 0.994, 0.986], teach=[0.050, 0.137, 0.174, 0.156, 0.128, 0.082, 0.022])
TMIX_13 = dict(w=0.5, t_hold=12.0, t_end=30.0)
GUARD_19 = dict(td=0.18, u0=0.10, u1=0.30, t_min=30, min_n=12)
# Recommended micro-stack (reports/track2/stack-v29.md):  RobustHeadsV29(bal_step=<package bal_step>, wmap=<two_view_wmap of the fit>, **RECOMMENDED_V29)
#   = the v28 heads + rid (state2 = insession_stream14.sr_vector(state, runid_plain.rvec(window, W)); both uses, NOT gated) + sched SCHED_B.
# Separate decisions, off here:  cycle=CYCLE_18 with zg=5.0 (uses a property of the stimulation script);  guard=GUARD_19 (insurance, inert on PROTEUS).
# Tested and NOT recommended on v28:  tc_T (nil), tmix (0.1 under a permutation, negative where the teacher is poor), rid_gate (loses the gain).
RECOMMENDED_V29 = dict(V28, rid=True, sched=SCHED_B)
OPTIONAL_V29 = dict(zg=5.0, cycle=CYCLE_18, guard=GUARD_19)


class _Kappa:
    def __init__(self): self.n, self.agree, self.a, self.b = 0, 0, np.zeros(3), np.zeros(3)
    def add(self, i, j):
        self.n += 1; self.agree += int(i == j); self.a[i] += 1; self.b[j] += 1; pe = float((self.a / self.n) @ (self.b / self.n)); return (self.agree / self.n - pe) / max(1.0 - pe, 1e-9)


class RobustHeadsV29(RobustHeadsTC):
    def __init__(self, *a, zg=None, tc_T=None, cycle=None, tmix=None, sched=None, rid=False, rid_gate=False, rid_part=True, rid_nb=True, rid_known_off=False, rid_part_known_off=False, guard=None, **kw):
        super().__init__(*a, tc_z=None, tc_T=tc_T or T_FULL, cycle=cycle, **kw)
        self.zg, self.tmix, self.sched, self.rid, self.rid_gate, self.rid_part, self.rid_nb, self.guard = zg, (dict(tmix) if tmix else None), (dict(sched) if sched else None), bool(rid), bool(rid_gate), bool(rid_part), bool(rid_nb), (dict(guard) if guard else None)
        self.rid_known_off, self.rid_part_known_off = bool(rid_known_off), bool(rid_part_known_off)
        self.tcr = tc_T is not None; self.S2 = []; self.ss2 = []; self.GS2 = np.zeros((256, 256)); self._gsum = np.zeros((5, 3)); self._gk = [_Kappa() for _ in range(5)]; self.c = 1.0; self.d = self.u = 0.0
        self._off = zg is None and not self.tcr and cycle is None and tmix is None and sched is None and not rid and guard is None

    def _targets_at(self, t3, act, GS, ssl):
        """the parent's _targets_now with the state kernel given (plain or second state vector)."""
        t = self.t; Ta = np.array(self.T); Tp = Ta
        if self.w < 1.0:
            P = np.vstack([np.array(self.raw_t3).reshape(-1, 3), t3[None]]); ss = np.append(ssl, GS[t, t]); D = ss[:, None] + ss[None] - 2.0 * GS[:t + 1, :t + 1]; np.fill_diagonal(D, np.inf); k = min(self.K, t)
            idx = np.argpartition(D, k - 1, axis=1)[:, :k] if t > k else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
            q = (K0 / 3 + P + P[idx].sum(1)) / (K0 + 1 + idx.shape[1]); r = P / np.maximum(q, 1e-6); Tr = (r / r.sum(1, keepdims=True))[:t]; g = np.array(self.Gt)[:, None]
            Tp = self.w * Ta + (1 - self.w) * self._teacher(Tr, np.array(self.PB), g)
        return Tp

    def _rb(self, i, P):
        P = np.maximum(np.asarray(P, np.float64), 1e-9); P = P / P.sum(); self._gsum[i] += P; return int(np.argmax(P / self._gsum[i]))

    def _guard(self, lp, lpk, t3, ts, t):
        """insession_stream19: the heads' part of the log product scaled by c (teacher coherence d, heads' agreement u)."""
        g = self.guard; P = _nrm(lp); H = np.log(np.maximum(P, 1e-300)) - lpk; H = H - H.mean()
        ta, ba = self._rb(0, t3), self._rb(1, np.exp(lpk)); oa, sa, la = (self._rb(2 + i, ts[i]) for i in range(3))
        self.d = (self._gk[0].add(oa, sa) + self._gk[1].add(oa, la) + self._gk[2].add(sa, la)) / 3.0
        if t >= g['min_n']: ha = int(np.argmax(H)) if np.ptp(H) > 1e-9 else 0; self.u = 0.5 * (self._gk[3].add(ha, ba) + self._gk[4].add(ha, ta))
        self.c = 1.0 if (t < g['t_min'] or self.d >= g['td']) else float(np.clip((self.u - g['u0']) / max(g['u1'] - g['u0'], 1e-9), 0.0, 1.0))
        return lpk + self.c * H if self.c < 1.0 else lp

    def step(self, feats, state, p_pkg, t3, gate_raw, xfeats=None, state2=None, tstreams=None):
        if self._off: return RobustHeadsV27.step(self, feats, state, p_pkg, t3, gate_raw, xfeats)        # every option off: the v28 heads, untouched
        t = self.t; s = np.asarray(state, np.float64); p_pkg = np.asarray(p_pkg, np.float64); t3 = np.asarray(t3, np.float64); d = np.asarray(feats['D'], np.float64)      # d: UN-MAPPED D vector (order detector)
        gs = np.array(self.S) @ s if t else np.zeros(0)
        if t >= 3:                                                   # order detector (plain state vector and D)
            D = (np.array(self.ss) + s @ s - 2.0 * gs) / len(s) + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dfeat) @ d)) / len(d)
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.w = float(np.clip((self.Sd / np.sqrt(self.m / 12.0) - self.z0) / (self.z1 - self.z0), 0, 1))
        z = self.Sd / np.sqrt(self.m / 12.0) if self.m else 0.0; on = self.zg is not None and z >= self.zg                 # NEW: the hard order gate
        if t + 1 > len(self.GS):
            G2 = np.zeros((2 * len(self.GS),) * 2); G2[:t, :t] = self.GS[:t, :t]; self.GS = G2
        self.GS[t, :t] = gs; self.GS[:t, t] = gs; self.GS[t, t] = s @ s
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - self.gate_lo) / self.gate_width, 0, 1)); act = t >= MIN_N      # the recognition gate of this window (as the parent; computed before the kernels are chosen)
        GSx, ssx, gsx = self.GS, self.ss, gs; GSq, gsq = self.GS, gs   # the state kernel of this window's neighbourhoods (x) and of the partialling (q)
        use2 = self.rid and state2 is not None
        if use2:                                                      # NEW: second state vector (state + run identity)
            s2 = np.asarray(state2, np.float64); gs2 = np.array(self.S2) @ s2 if t else np.zeros(0)
            if t + 1 > len(self.GS2):
                G2 = np.zeros((2 * len(self.GS2),) * 2); G2[:t, :t] = self.GS2[:t, :t]; self.GS2 = G2
            self.GS2[t, :t] = gs2; self.GS2[:t, t] = gs2; self.GS2[t, t] = s2 @ s2
            if not (self.rid_gate and on) and not (self.rid_known_off and g > 0):
                if self.rid_nb: GSx, ssx, gsx = self.GS2, self.ss2, gs2
                if self.rid_part and not (self.rid_part_known_off and g > 0): GSq, gsq = self.GS2, gs2
        nb = np.arange(t) if t <= self.K else np.argpartition(np.array(ssx) - 2.0 * gsx, self.K - 1)[:self.K]
        t3b = self._bal(t3, self.raw_t3, nb, 't'); Pb = self._bal(p_pkg, self.raw_p, nb, 'p')
        tcm = (1.0 - g) * float(on and self.tcr); r = min(1.0, t / (T_FULL - tcm * (T_FULL - self.tc_T)))                    # NEW: shorter ramp while the gate is on
        Tt = self._teacher(t3b, Pb, g)
        Tp = self._targets_at(t3, act, GSx, ssx) if t else np.zeros((0, 3))
        fits = {}; lpk = np.log(p_pkg); H = HA = HX = 0.0; R = hs = None
        if act and self.xpart and self.xspec and xfeats is not None:        # state partialling: projection onto the top state components of the earlier windows
            Gq, gq = GSq, gsq
            Sp = Gq[:t, :t]; s0 = Sp.mean(0); sm = Sp.mean(); ev, U = np.linalg.eigh(Sp - s0 - s0[:, None] + sm); rr = min(self.xpart, t - 1); Ur = U[:, -rr:]
            ks = gq - s0 - gq.mean() + sm; R = np.eye(t) - Ur @ Ur.T; hs = Ur @ ((Ur.T @ ks) / np.maximum(ev[-rr:], 1e-12))
        for v in list(self.spec) + (list(self.xspec) if xfeats is not None else []):
            if v in self.spec:
                zf = np.asarray(feats[v], np.float64); lam = self.spec[v][0]
                if v in self.wmap: Vm, am = self.wmap[v]; zf = zf - Vm @ (am * (Vm.T @ zf))
            else: zf = self._xnorm(v, np.asarray(xfeats[v], np.float64), self.xspec[v][2]); lam = self.xspec[v][0]
            Gv = self.G[v]; gk = np.array(self.Z[v]) @ zf if t else np.zeros(0)
            if act:
                Gp = Gv[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; kq = gk - m0 - gk.mean() + mm
                if R is not None and v in self.xspec: kq = R @ (kq - Kc @ hs); Kc = R @ Kc @ R.T
                sc = np.trace(Kc) / t; fits[v] = (kq / sc, np.linalg.inv(Kc / sc + lam * np.eye(t))) if sc > 1e-12 else None
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2); G2[:t, :t] = Gv[:t, :t]; self.G[v] = Gv = G2
            Gv[t, :t] = gk; Gv[:t, t] = gk; Gv[t, t] = zf @ zf; self.Z[v].append(zf)
        if act:
            q1 = _targets(Tp); lT = np.log(Tp); H1 = {}; H2 = {}; LO = {}; cons = 0.0; uni = np.full(3, np.log(1 / 3)); xs = self.xspec if xfeats is not None else {}
            for v, (lam, a, sh) in self.spec.items():
                tw = 1.0 if sh < 1.0 else 1.0 - g
                if fits[v] is None: H1[v] = H2[v] = uni; LO[v] = np.tile(uni, (t, 1)); continue
                kq, Mi = fits[v]; H1[v] = _lsm(kq @ (Mi @ q1))
                Q = _targets(_nrm(lT + np.array(self.O1[v]))); A = Mi @ Q; H2[v] = _lsm(kq @ A)
                if xs: LO[v] = _loo(Q, A, Mi); cons = cons + a * r * tw * LO[v]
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
                for it in range(self.back_iters if self.back > 0 else 0):
                    last = it == self.back_iters - 1; N2 = {}
                    for v, (lam, a, sh) in self.spec.items():
                        if fits[v] is None: N2[v] = LO[v]; continue
                        kq, Mi = fits[v]; Q = _targets(_nrm(lT + cons - a * r * tws[v] * LO[v] + self.back * xloo)); A = Mi @ Q; H2[v] = _lsm(kq @ A)
                        if not last: N2[v] = _loo(Q, A, Mi)
                    if not last: LO = N2; cons = sum(a * r * tws[v] * LO[v] for v, (lam, a, sh) in self.spec.items()); xloo = xfit(cons, True)
                if self.back > 0 and g > 0: H2 = {v: g * H2a[v] + (1 - g) * H2[v] for v in self.spec}
            HA = sum(a * r * (1 - sh * g) * H2[v] for v, (lam, a, sh) in self.spec.items()); HX = sum(a * r * (1 - self.xknown * g) * XH[u] for u, (lam, a, kind) in xs.items()); H = HA + HX      # the heads' part of the log product
            L1 = {v: a * r * (1.0 if sh < 1.0 else (1.0 - g)) * H1[v] for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
            for v in self.spec: self.O1[v].append(tot - L1[v])
        else:
            for v in self.spec: self.O1[v].append(np.zeros(3))
        lp = lpk + HA + HX                                         # summed in the parent's order: with no modifier below, the product is the parent's bit for bit
        sc_ = self.sched
        if sc_ is not None and (on or not sc_.get('det')):                                                # NEW: product schedule
            fh, fp, fT = (float(np.interp(t, KNOTS, sc_[k])) for k in ('head', 'pkg', 'teach'))
            lps = fp * lpk + ((max(fh, 0.0) / r) if r > 0 else 0.0) * H + fT * np.log(np.maximum(Tt, 1e-12)); lp = (1.0 - g) * lps + g * lp
        tm = self.tmix
        if tm is not None:                                                                                # NEW: early teacher term
            dt = tm.get('det'); f = 1.0 if dt is None else (1.0 - self.w) if dt == 'soft' else float(not on)
            u = tm['w'] * float(np.clip((tm['t_end'] - t) / max(tm['t_end'] - tm['t_hold'], 1e-9), 0, 1)) * (1.0 - g) * f
            if u > 0: lp = lp + u * np.log(np.maximum(Tt, tm.get('floor', 1e-3)))
        if self.guard is not None and tstreams is not None: lp = self._guard(lp, lpk, t3, np.asarray(tstreams, np.float64), t)      # NEW: teacher-coherence guard
        pm = _nrm(lp); out = self._bal(pm, self.mixed, nb, 'm')
        self.T.append(Tt); self.raw_t3.append(t3); self.raw_p.append(p_pkg); self.mixed.append(pm); self.S.append(s); self.ss.append(float(s @ s)); self.PB.append(Pb); self.Gt.append(g)
        self.Dfeat.append(d); self.dd.append(float(d @ d)); self.t += 1
        if use2: self.S2.append(s2); self.ss2.append(float(s2 @ s2))
        return self._cycle(out, t, gs, float(s @ s), on and g < 0.5)                                       # cue-cycle filter (no-op without `cycle`; keeps the boundary statistic)


if __name__ == '__main__':
    import time
    from track2.insession_stream8 import XSPEC
    from track2.stack_v29_lib import engine, prep, cycle as cycle_filter, TC, ZG, TMIX, GUARD, CYCLE
    from track2 import stack_v29_lib as L29
    assert SCHED_B == L29.SCHED_B and TMIX_13 == TMIX and GUARD_19 == GUARD and CYCLE_18 == CYCLE
    XS0 = {k: (l, a, '') for k, (l, a, n) in XSPEC.items()}          # the recorded x views are already normalised by the package
    HV = ('O', 'D', 'A', 'E', 'Ok', 'Dk'); XV = ('osc', 'sh', 'slow'); E1 = 'q-spd1-t05'
    def surrogate(G):
        ev, U = np.linalg.eigh(G); return U * np.sqrt(np.maximum(ev, 0))                                  # vectors with the same Gram matrix
    def replay(h, s, F, cs, cd, wm):
        out = []; tt = []; T = s['teachers']
        for i in range(len(s['p'])):
            t0 = time.perf_counter(); out.append(h.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in HV}, F['S'][i] * cs, s['p'][i], T['t3'][i], s['gate'][i], {v: F[v][i] for v in XV}, state2=F['SR'][i], tstreams=np.array([T[k][i] for k in XV]))); tt.append(time.perf_counter() - t0)
        return np.array(out), tt
    B = dict(V28, xspec=XS0); rng = np.random.default_rng(0)
    # class options -> engine options
    CASES = {'off': ({}, {}, False), 'tc ramp 45': (dict(zg=ZG, tc_T=45.0), dict(TC), False), 'cycle filter': (dict(zg=ZG, cycle=CYCLE_18), {}, True), 'tc ramp + cycle': (dict(zg=ZG, tc_T=45.0, cycle=CYCLE_18), dict(TC), True),
             'tmix': (dict(tmix=TMIX_13), dict(tmix=TMIX), False), 'tmix soft': (dict(tmix=dict(TMIX_13, det='soft')), dict(tmix=dict(TMIX, det='soft')), False), 'tmix gated': (dict(zg=ZG, tmix=dict(TMIX_13, det='gate')), dict(tmix=dict(TMIX, det=ZG)), False),
             'sched b': (dict(sched=SCHED_B), dict(sched=SCHED_B), False), 'sched b gated': (dict(zg=ZG, sched=dict(SCHED_B, det=True)), dict(sched=dict(SCHED_B, det=ZG)), False),
             'rid': (dict(rid=True), dict(rid='SR'), False), 'rid gated': (dict(zg=ZG, rid=True, rid_gate=True), dict(rid='SR', rid_z=ZG), False), 'rid gated, balancing only': (dict(zg=ZG, rid=True, rid_gate=True, rid_part=False), dict(rid='SR', rid_z=ZG, rid_part=False), False),
             'rid, partialling only': (dict(rid=True, rid_nb=False), dict(rid='SR', rid_nb=False), False), 'rid, unrecognised only': (dict(rid=True, rid_known_off=True), dict(rid='SR', rid_known_off=True), False),
             'rid, partialling for unrecognised only': (dict(rid=True, rid_part_known_off=True), dict(rid='SR', rid_part_known_off=True), False),
             'guard': (dict(guard=GUARD_19), dict(guard=GUARD), False),
             'RECOMMENDED_V29': ({k: v for k, v in RECOMMENDED_V29.items() if k not in V28}, dict(rid='SR', sched=SCHED_B), False),
             'RECOMMENDED + OPTIONAL': ({**{k: v for k, v in RECOMMENDED_V29.items() if k not in V28}, **OPTIONAL_V29}, dict(rid='SR', sched=SCHED_B, guard=GUARD), True),
             'ALL': (dict(zg=ZG, tc_T=45.0, cycle=CYCLE_18, tmix=dict(TMIX_13, det='gate'), sched=SCHED_B, rid=True, guard=GUARD_19), dict(TC, tmix=dict(TMIX, det=ZG), sched=SCHED_B, rid='SR', guard=GUARD), True)}
    worst = {k: 0.0 for k in list(CASES) + ['off vs RobustHeadsV27']}; inert = 0.0; times = {'v28': [], 'ALL': []}; zmax = []
    for fold, mode, seed in (('LOSO-P09', 'chrono', 0), ('LOSO-P03', 'shuffle', 1), ('S1k2', 'shuffle', 0), ('LOSO-P10', 'runshuffle', 2), ('S1k2', 'chrono', 0), ('LOSO-P05', 'task', 0)):
        ss, kw = prep(fold, mode, seed, emb=E1)
        for j, s in list(enumerate(ss))[:2]:
            n = len(s['p']); cs, cd = np.sqrt(n / s['nS']), np.sqrt(n / s['nD']); F = {v: surrogate(s['G'][v]) for v in HV + XV + ('S', 'SR')}
            wm = {}; Ga = {}                                          # a random rank-8 metric on the surrogate vectors of O / D / E (the real kernels of the recordings are already mapped)
            for v in 'ODE':
                Vm = np.linalg.qr(rng.normal(size=(n, 8)))[0]; am = rng.uniform(0.3, 0.9, 8); wm[v] = (Vm, am); Zm = F[v] - (F[v] @ Vm) * am @ Vm.T; Ga[v] = Zm @ Zm.T
            s2 = dict(s, Galt=Ga)
            h0 = RobustHeadsV27(**B, wmap=wm); ref = []; T = s['teachers']
            for i in range(n):
                t0 = time.perf_counter(); ref.append(h0.step({v: F[v][i] * (cd if v == 'D' else 1.0) for v in HV}, F['S'][i] * cs, s['p'][i], T['t3'][i], s['gate'][i], {v: F[v][i] for v in XV})); times['v28'].append(time.perf_counter() - t0)
            ref = np.array(ref)
            for name, (ck, ek, cyc) in CASES.items():
                o, tt = replay(RobustHeadsV29(**B, wmap=wm, **ck), s, F, cs, cd, wm); e, dg = engine(s2, **dict(kw, **ek))
                if cyc: e = cycle_filter(e, fold, mode, seed, j, dg['z'], dg['g'])
                worst[name] = max(worst[name], float(np.abs(o - e).max()))
                if name == 'off': worst['off vs RobustHeadsV27'] = max(worst['off vs RobustHeadsV27'], float(np.abs(o - ref).max())); zmax.append(round(float(dg['z'].max()), 1))
                if name == 'ALL': times['ALL'] += tt
                if name == 'RECOMMENDED_V29': times.setdefault('REC', []).extend(tt)
                if mode == 'shuffle' and name in ('tc ramp 45', 'cycle filter', 'tc ramp + cycle', 'tmix gated', 'sched b gated'): inert = max(inert, float(np.abs(o - ref).max()) if name != 'tmix gated' else 0.0)
        print(fold, mode, seed, '| largest z of the sessions so far', zmax, '| max |RobustHeadsV29 - engine| so far', {k: '%.1e' % x for k, x in worst.items()}, '| gated pieces on permutation passes vs v28: %.1e' % inert, flush=True)
    print("'off vs RobustHeadsV27' = every option off vs the v28 heads; every other entry = vs track2/stack_v29_lib.engine (+ insession_r18_lib.cycle_filter) with the same options")
    print('step time per window, one CPU thread (surrogate vectors of length n): v28 heads %.2f ms, RECOMMENDED_V29 %.2f ms, every option on %.2f ms' % (1e3 * np.mean(times['v28']), 1e3 * np.mean(times['REC']), 1e3 * np.mean(times['ALL'])))
