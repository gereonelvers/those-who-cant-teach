"""Streaming reference for the v30 stack (15 Nov): RobustHeadsV30 = insession_stream23.RobustHeadsV29 (the gated-v29k heads with RECOMMENDED_V29)
+ the pieces of the v30 stack test (reports/track2/stack-v30.md, track2/stack_v30_*.py).  With the new options off, step() calls the parent class:
IDENTICAL to the v29 heads.  One class, one step(); causal, label-free, reset with the stream.

wm        (None = off) weight of the WINDOW-MEAN BASE MULTIPLIER.  step() receives q_wm (3,), the posterior of the window-mean model for this window
          (track2/v30_slow_stream.WindowMean.posterior on the raw window; all-people fit artifacts/track2/v30-wm-all.npz).  It is balanced like the
          teacher at arrival (same state neighbours, same detector weight; its own history) and multiplied into the package posterior before
          anything else uses it:   p' = p_pkg x q_bal ** (wm (1 - g)),   g = this window's recognition gate.  p' is NOT re-normalised (as in the
          study; only a half-recognised stream can tell the difference).  A window without a posterior (q_wm=None): no multiplier, and a uniform
          entry in the history so that it stays aligned with the windows the heads have seen.
xnopart   teacher-feature views that are NOT state-partialled, and
xknown_v  {view: s}: that view enters the product with 1 - s g instead of 1 - xknown g.  Together they define the REVE-FEATURE HEAD: one more entry
          'fR': (0.3, 0.15, '') in xspec (features = what the person-conditioned REVE-LoRA network hands to its read-out heads, crop mean, seeds
          concatenated, as they are), xnopart=('fR',), xknown_v={'fR': 1.0} (unrecognised streams only).
No code is needed for the schedule variants: sched=SCHED_T is the schedule reduced to its teacher term (head ramp min(1, t / 90), package exponent
1), sched_scaled(k) multiplies the teacher exponents by k.  The free options for a time-coherent delivery are the parent's: zg=5.0 with
cycle=CYCLE_18 (cue-cycle filter) and tc_T=45.0 (ramp).
Order inside a window: detector and gate -> neighbours -> [wm: p'] -> balanced teacher and package -> heads -> product -> sched -> output balance
-> cue-cycle filter.

step(feats, state, p_pkg, t3, gate_raw, xfeats=None, state2=None, tstreams=None, q_wm=None)
  python -m track2.insession_stream30    options off == RobustHeadsV29; every option alone and the recommended sets == track2/stack_v30_lib.engine on
                                         recorded streams (strangers in the four orders, recognised, half-recognised); step time."""
import numpy as np
from track2.insession_stream4 import MIN_N, T_FULL, K0, _targets, _lsm
from track2.insession_stream8 import _nrm
from track2.insession_stream9 import _loo
from track2.insession_stream12 import RobustHeadsV27
from track2.insession_stream18 import CYCLE_18
from track2.insession_stream23 import RobustHeadsV29, RECOMMENDED_V29, OPTIONAL_V29, SCHED_B, KNOTS, V28
SCHED_T = dict(head=[0.0, 12 / 90.0, 30 / 90.0, 60 / 90.0, 1.0, 1.0, 1.0], pkg=[1.0] * 7, teach=list(SCHED_B['teach']))
REVE_X = dict(xnopart=('fR',), xknown_v={'fR': 1.0}); REVE_SPEC = {'fR': (0.3, 0.15, '')}       # add REVE_SPEC to xspec


def sched_scaled(k, base=SCHED_B): return dict(base, teach=[k * x for x in base['teach']])


# The v30 stack (reports/track2/stack-v30.md):  RobustHeadsV30(bal_step=<package bal_step>, wmap=<two_view_wmap of the fit>, **RECOMMENDED_V30)
RECOMMENDED_V30 = dict(RECOMMENDED_V29, wm=0.15)
FREE_OPTIONS_V30 = dict(zg=5.0, tc_T=45.0, cycle=CYCLE_18)  # ramp + cue-cycle filter behind the order gate: exactly inert under a random permutation; the filter is a rules question (see the report)
OPTIONAL_REVE_V30 = dict(REVE_X)                            # with REVE_SPEC added to xspec: the REVE-feature head (did not pass the bar on its own; see the report)


class RobustHeadsV30(RobustHeadsV29):
    def __init__(self, *a, wm=None, xnopart=(), xknown_v=None, **kw):
        super().__init__(*a, **kw); self.wm = float(wm) if wm else None; self.xnopart = tuple(xnopart); self.xknown_v = dict(xknown_v or {}); self.wm_hist = []
        self._off30 = self.wm is None and not self.xnopart and not self.xknown_v

    def step(self, feats, state, p_pkg, t3, gate_raw, xfeats=None, state2=None, tstreams=None, q_wm=None):
        if self._off30: return super().step(feats, state, p_pkg, t3, gate_raw, xfeats, state2=state2, tstreams=tstreams)       # new options off: the v29 heads, untouched
        # --- from here on: RobustHeadsV29.step with three additions, marked V30
        t = self.t; s = np.asarray(state, np.float64); p_pkg = np.asarray(p_pkg, np.float64); t3 = np.asarray(t3, np.float64); d = np.asarray(feats['D'], np.float64)
        gs = np.array(self.S) @ s if t else np.zeros(0)
        if t >= 3:
            D = (np.array(self.ss) + s @ s - 2.0 * gs) / len(s) + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dfeat) @ d)) / len(d)
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.w = float(np.clip((self.Sd / np.sqrt(self.m / 12.0) - self.z0) / (self.z1 - self.z0), 0, 1))
        z = self.Sd / np.sqrt(self.m / 12.0) if self.m else 0.0; on = self.zg is not None and z >= self.zg
        if t + 1 > len(self.GS):
            G2 = np.zeros((2 * len(self.GS),) * 2); G2[:t, :t] = self.GS[:t, :t]; self.GS = G2
        self.GS[t, :t] = gs; self.GS[:t, t] = gs; self.GS[t, t] = s @ s
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - self.gate_lo) / self.gate_width, 0, 1)); act = t >= MIN_N
        GSx, ssx, gsx = self.GS, self.ss, gs; GSq, gsq = self.GS, gs
        use2 = self.rid and state2 is not None
        if use2:
            s2 = np.asarray(state2, np.float64); gs2 = np.array(self.S2) @ s2 if t else np.zeros(0)
            if t + 1 > len(self.GS2):
                G2 = np.zeros((2 * len(self.GS2),) * 2); G2[:t, :t] = self.GS2[:t, :t]; self.GS2 = G2
            self.GS2[t, :t] = gs2; self.GS2[:t, t] = gs2; self.GS2[t, t] = s2 @ s2
            if not (self.rid_gate and on) and not (self.rid_known_off and g > 0):
                if self.rid_nb: GSx, ssx, gsx = self.GS2, self.ss2, gs2
                if self.rid_part and not (self.rid_part_known_off and g > 0): GSq, gsq = self.GS2, gs2
        nb = np.arange(t) if t <= self.K else np.argpartition(np.array(ssx) - 2.0 * gsx, self.K - 1)[:self.K]
        if self.wm is not None:                                       # V30: window-mean base multiplier
            if q_wm is None: self.wm_hist.append(np.full(3, 1.0 / 3.0))                                   # a window without a posterior: no multiplier; a uniform entry keeps the history aligned with the windows
            else:
                q = np.maximum(np.asarray(q_wm, np.float64), 1e-9); q = q / q.sum(); qb = self._bal(q, self.wm_hist, nb, 'wm'); self.wm_hist.append(q)
                p_pkg = p_pkg * np.maximum(qb, 1e-6) ** (self.wm * (1.0 - g))
        t3b = self._bal(t3, self.raw_t3, nb, 't'); Pb = self._bal(p_pkg, self.raw_p, nb, 'p')
        tcm = (1.0 - g) * float(on and self.tcr); r = min(1.0, t / (T_FULL - tcm * (T_FULL - self.tc_T)))
        Tt = self._teacher(t3b, Pb, g)
        Tp = self._targets_at(t3, act, GSx, ssx) if t else np.zeros((0, 3))
        fits = {}; lpk = np.log(p_pkg); H = HA = HX = 0.0; R = hs = None
        if act and self.xpart and self.xspec and xfeats is not None:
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
                if R is not None and v in self.xspec and v not in self.xnopart: kq = R @ (kq - Kc @ hs); Kc = R @ Kc @ R.T       # V30: xnopart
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
            HA = sum(a * r * (1 - sh * g) * H2[v] for v, (lam, a, sh) in self.spec.items())
            HX = sum(a * r * (1 - self.xknown_v.get(u, self.xknown) * g) * XH[u] for u, (lam, a, kind) in xs.items()); H = HA + HX          # V30: xknown_v
            L1 = {v: a * r * (1.0 if sh < 1.0 else (1.0 - g)) * H1[v] for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
            for v in self.spec: self.O1[v].append(tot - L1[v])
        else:
            for v in self.spec: self.O1[v].append(np.zeros(3))
        lp = lpk + HA + HX
        sc_ = self.sched
        if sc_ is not None and (on or not sc_.get('det')):
            fh, fp, fT = (float(np.interp(t, KNOTS, sc_[k])) for k in ('head', 'pkg', 'teach'))
            lps = fp * lpk + ((max(fh, 0.0) / r) if r > 0 else 0.0) * H + fT * np.log(np.maximum(Tt, 1e-12)); lp = (1.0 - g) * lps + g * lp
        tm = self.tmix
        if tm is not None:
            dt = tm.get('det'); f = 1.0 if dt is None else (1.0 - self.w) if dt == 'soft' else float(not on)
            u = tm['w'] * float(np.clip((tm['t_end'] - t) / max(tm['t_end'] - tm['t_hold'], 1e-9), 0, 1)) * (1.0 - g) * f
            if u > 0: lp = lp + u * np.log(np.maximum(Tt, tm.get('floor', 1e-3)))
        if self.guard is not None and tstreams is not None: lp = self._guard(lp, lpk, t3, np.asarray(tstreams, np.float64), t)
        pm = _nrm(lp); out = self._bal(pm, self.mixed, nb, 'm')
        self.T.append(Tt); self.raw_t3.append(t3); self.raw_p.append(p_pkg); self.mixed.append(pm); self.S.append(s); self.ss.append(float(s @ s)); self.PB.append(Pb); self.Gt.append(g)
        self.Dfeat.append(d); self.dd.append(float(d @ d)); self.t += 1
        if use2: self.S2.append(s2); self.ss2.append(float(s2 @ s2))
        return self._cycle(out, t, gs, float(s @ s), on and g < 0.5)


if __name__ == '__main__':
    import time
    from track2.insession_stream8 import XSPEC
    from track2 import stack_v30_lib as V
    from track2.stack_v29_lib import cycle as cycle_filter, TC, ZG
    assert SCHED_T == V.SCHED_T and RECOMMENDED_V30['wm'] == V.WM
    XS0 = {k: (l, a, '') for k, (l, a, n) in XSPEC.items()}; XSR = dict(XS0, **REVE_SPEC)
    HV = ('O', 'D', 'A', 'E', 'Ok', 'Dk'); XV = ('osc', 'sh', 'slow', 'fR')
    def surrogate(G):
        ev, U = np.linalg.eigh(G); return U * np.sqrt(np.maximum(ev, 0))
    def replay(h, s, F, cs, cd, Q, v29=False):
        out = []; tt = []; T = s['teachers']
        for i in range(len(s['p'])):
            a = ({v: F[v][i] * (cd if v == 'D' else 1.0) for v in HV}, F['S'][i] * cs, s['p'][i], T['t3'][i], s['gate'][i], {v: F[v][i] for v in XV}); t0 = time.perf_counter()
            out.append(h.step(*a, state2=F['SR'][i]) if v29 else h.step(*a, state2=F['SR'][i], q_wm=Q[i])); tt.append(time.perf_counter() - t0)
        return np.array(out), tt
    rng = np.random.default_rng(0); R29 = {k: v for k, v in RECOMMENDED_V29.items() if k not in V28}; B = dict(V28, **R29)
    # name -> (class options, engine arm, window-mean weight, schedule form, teacher factor, cue-cycle filter)
    CASES = {'off': (dict(xspec=XS0), 'E0', 0.0, 'B', 1.0, False), 'window mean 0.15': (dict(xspec=XS0, wm=0.15), 'E0', 0.15, 'B', 1.0, False),
             'REVE head': (dict(xspec=XSR, **REVE_X), 'R', 0.0, 'B', 1.0, False), 'schedule reduced': (dict(xspec=XS0, wm=0.15, sched=SCHED_T), 'E0', 0.15, 't', 1.0, False),
             'teacher term x 2': (dict(xspec=XS0, wm=0.15, sched=sched_scaled(2.0)), 'E0', 0.15, 'B', 2.0, False),
             'RECOMMENDED_V30': (dict(xspec=XS0, **{k: v for k, v in RECOMMENDED_V30.items() if k not in B}), 'E0', 0.15, 'B', 1.0, False),
             'RECOMMENDED + FREE': (dict(xspec=XS0, **{k: v for k, v in RECOMMENDED_V30.items() if k not in B}, **FREE_OPTIONS_V30), 'T', 0.15, 'B', 1.0, True),
             'ALL (window mean, REVE head, ramp, cue cycle, reduced schedule)': (dict(xspec=XSR, **REVE_X, wm=0.15, zg=ZG, tc_T=45.0, cycle=CYCLE_18, sched=SCHED_T), 'RT', 0.15, 't', 1.0, True)}
    worst = {k: 0.0 for k in list(CASES) + ['off vs RobustHeadsV29']}; inert = 0.0; times = {}; zmax = []; gmax = []
    for fold, mode, seed in (('LOSO-P09', 'chrono', 0), ('LOSO-P03', 'shuffle', 1), ('S1k2', 'shuffle', 0), ('LOSO-P10', 'runshuffle', 2), ('S1k2', 'chrono', 0), ('LOSO-P05', 'task', 0), ('S1k3', 'shuffle', 3)):
        ss, kw = V.prep30(fold, mode, seed); comps = {a: V.load_comp(a, fold, mode, seed) for a in ('E0', 'R', 'T', 'RT')}; QS = V.wm_q(fold, comps['E0'])
        for j, s in list(enumerate(ss))[:2]:
            n = len(s['p']); cs, cd = np.sqrt(n / s['nS']), np.sqrt(n / s['nD']); F = {v: surrogate(s['G'][v]) for v in HV + XV + ('S', 'SR')}; wm = {}; Ga = {}
            for v in 'ODE':
                Vm = np.linalg.qr(rng.normal(size=(n, 8)))[0]; am = rng.uniform(0.3, 0.9, 8); wm[v] = (Vm, am); Zm = F[v] - (F[v] @ Vm) * am @ Vm.T; Ga[v] = Zm @ Zm.T
            s2 = dict(s, Galt=Ga); ref, tt = replay(RobustHeadsV29(**dict(B, xspec=XS0), wmap=wm), s, F, cs, cd, QS[j], v29=True); times.setdefault('v29', []).extend(tt); gmax.append(round(float(comps['E0'][j]['g'].max()), 2))
            for name, (ck, arm, w_, form, k_, cyc) in CASES.items():
                o, tt = replay(RobustHeadsV30(**dict(B, **ck), wmap=wm), s, F, cs, cd, QS[j]); c = comps[arm][j]
                e, dg = V.engine(dict(s2, p=V.wm_base(c, QS[j], w_)), **dict(V.arm_kw(arm, kw), sched=dict(SCHED_B if form == 'B' else SCHED_T, tmul=np.full(n, k_))))
                if cyc: e = cycle_filter(e, fold, mode, seed, j, dg['z'], dg['g'])
                worst[name] = max(worst[name], float(np.abs(o - e).max())); times.setdefault(name, []).extend(tt)
                if name == 'off': worst['off vs RobustHeadsV29'] = max(worst['off vs RobustHeadsV29'], float(np.abs(o - ref).max())); zmax.append(round(float(dg['z'].max()), 1))
                if name == 'RECOMMENDED + FREE' and mode == 'shuffle': inert = max(inert, float(np.abs(o - replay(RobustHeadsV30(**dict(B, xspec=XS0, wm=0.15), wmap=wm), s, F, cs, cd, QS[j])[0]).max()))
        print(fold, mode, seed, '| largest z', zmax, '| largest g', gmax, '| max |RobustHeadsV30 - engine| so far', {k: '%.1e' % x for k, x in worst.items()}, '| free options on permutation passes vs without: %.1e' % inert, flush=True)
    print("'off vs RobustHeadsV29' = new options off vs the v29 heads; every other entry = vs track2/stack_v30_lib.engine (+ the cue-cycle filter of insession_r18_lib) with the same options")
    print('step time per window, one CPU thread (surrogate vectors of length n): ' + ', '.join('%s %.2f ms' % (k, 1e3 * np.mean(v)) for k, v in times.items()))
