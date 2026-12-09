"""Streaming reference, run-identity study: RobustHeadsR = insession_stream9.RobustHeadsP (v26 with RECOMMENDED; identical with the new options
off) + a second recording-state vector, the learned RUN-IDENTITY vector r of the window (track2/runid_net.py: covariance of the window after one
learned temporal filter, whitened with a fixed reference, matrix logarithm, upper triangle; scaled so that two windows of one session are at
mean squared distance 1), which can take the place of the package's 38-58 Hz state vector in each of its three uses:

  r_part = True    the state partialling of the x views (item 16 of METHOD.md) regresses on the top `xpart` principal components of the
                   run-identity vectors of the earlier windows instead of those of the state vectors
  r_nb = 'tpm'     the class balancing takes its 10 nearest earlier windows in the run-identity space: 't' teacher (at arrival and in the
                   retrospective re-balancing), 'p' package, 'm' final output; any subset
  r_det = True     the order detector uses the run-identity distances (times r_det_scale / len(state), the scale of the state term) next to D

step(feats, state, p_pkg, t3, gate_raw, xfeats, rvec): as RobustHeadsP.step plus rvec (the run-identity vector; None = options off for good).
"State + run identity" (view SR of the study: both vectors side by side, each at mean squared distance 1 within a session): pass
rvec = sr_vector(state, r) and r_det_scale = CS / 2; RobustHeadsR(**RECOMMENDED, **SR_EVERYWHERE) is the variant "SR in place of the state
vector everywhere" (DSR in reports/track2/runid.json).
Everything is causal (window t uses windows 0..t) and label-free.  Evidence: reports/track2/runid.json.
  python -m track2.insession_stream14     options off == RobustHeadsP; each option == the engine of the study (track2/runid_engine.py) on
                                          recorded streams of the real fold packages; step time"""
import numpy as np
from track2.insession_stream4 import MIN_N, T_FULL, K0, _targets, _lsm
from track2.insession_stream8 import _nrm
from track2.insession_stream9 import RobustHeadsP, RECOMMENDED, _loo
CS = 500.0                                                          # the state vector's mean squared distance between two windows of a session (released data)
SR_EVERYWHERE = dict(r_part=True, r_nb='tpm', r_det=True, r_det_scale=CS / 2)

def sr_vector(state, rvec):
    """the package's state vector (insession_stream8.state_vector_unscaled) and the run-identity vector side by side, on one scale."""
    return np.concatenate([np.asarray(state, np.float64) / np.sqrt(CS), np.asarray(rvec, np.float64)])


class RobustHeadsR(RobustHeadsP):
    def __init__(self, *a, r_part=False, r_nb='', r_det=False, r_det_scale=CS, **kw):
        super().__init__(*a, **kw); self.r_part, self.r_nb, self.r_det, self.r_det_scale = bool(r_part), str(r_nb), bool(r_det), float(r_det_scale)
        self.Rv = []; self.rr = []; self.GR = np.zeros_like(self.GS)

    def _targets_now(self, t3, act):
        if 't' not in self.r_nb: return super()._targets_now(t3, act)
        GS, ss = self.GS, self.ss; self.GS, self.ss = self.GR, self.rr       # the retrospective re-balancing looks for its neighbours in the run-identity space
        try: return super()._targets_now(t3, act)
        finally: self.GS, self.ss = GS, ss

    def step(self, feats, state, p_pkg, t3, gate_raw, xfeats=None, rvec=None):
        if rvec is None or not (self.r_part or self.r_nb or self.r_det): return super().step(feats, state, p_pkg, t3, gate_raw, xfeats)
        t = self.t; s = np.asarray(state, np.float64); rv = np.asarray(rvec, np.float64); p_pkg = np.asarray(p_pkg, np.float64); t3 = np.asarray(t3, np.float64); d = np.asarray(feats['D'], np.float64)
        gs = np.array(self.S) @ s if t else np.zeros(0); gr = np.array(self.Rv) @ rv if t else np.zeros(0)
        if t >= 3:                                                   # order detector
            Ds = (np.array(self.rr) + rv @ rv - 2.0 * gr) * self.r_det_scale / len(s) if self.r_det else (np.array(self.ss) + s @ s - 2.0 * gs) / len(s)
            D = Ds + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dfeat) @ d)) / len(d)
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.w = float(np.clip((self.Sd / np.sqrt(self.m / 12.0) - self.z0) / (self.z1 - self.z0), 0, 1))
        if t + 1 > len(self.GS):
            G2 = np.zeros((2 * len(self.GS),) * 2); G2[:t, :t] = self.GS[:t, :t]; self.GS = G2
        if t + 1 > len(self.GR):
            G2 = np.zeros((2 * len(self.GR),) * 2); G2[:t, :t] = self.GR[:t, :t]; self.GR = G2
        self.GS[t, :t] = gs; self.GS[:t, t] = gs; self.GS[t, t] = s @ s; self.GR[t, :t] = gr; self.GR[:t, t] = gr; self.GR[t, t] = rv @ rv
        nbS = np.arange(t) if t <= self.K else np.argpartition(np.array(self.ss) - 2.0 * gs, self.K - 1)[:self.K]
        nbR = np.arange(t) if t <= self.K else np.argpartition(np.array(self.rr) - 2.0 * gr, self.K - 1)[:self.K]
        nb = {k: (nbR if k in self.r_nb else nbS) for k in 'tpm'}
        t3b = self._bal(t3, self.raw_t3, nb['t'], 't'); Pb = self._bal(p_pkg, self.raw_p, nb['p'], 'p')
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - self.gate_lo) / self.gate_width, 0, 1)); Tt = (1 - g) * t3b + g * Pb; r = min(1.0, t / T_FULL); act = t >= MIN_N
        Tp = self._targets_now(t3, act) if t else np.zeros((0, 3))
        fits = {}; lp = np.log(p_pkg); R = hs = None
        if act and self.xpart and self.xspec and xfeats is not None:        # partialling: projection onto the top components of the earlier windows' state / run-identity vectors
            GP, gp = (self.GR, gr) if self.r_part else (self.GS, gs)
            Sp = GP[:t, :t]; s0 = Sp.mean(0); sm = Sp.mean(); ev, U = np.linalg.eigh(Sp - s0 - s0[:, None] + sm); rr_ = min(self.xpart, t - 1); Ur = U[:, -rr_:]
            ks = gp - s0 - gp.mean() + sm; R = np.eye(t) - Ur @ Ur.T; hs = Ur @ ((Ur.T @ ks) / np.maximum(ev[-rr_:], 1e-12))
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
            lp = lp + sum(a * r * (1 - sh * g) * H2[v] for v, (lam, a, sh) in self.spec.items()) + sum(a * r * (1 - g) * XH[u] for u, (lam, a, kind) in xs.items())
            L1 = {v: a * r * (1.0 if sh < 1.0 else (1.0 - g)) * H1[v] for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
            for v in self.spec: self.O1[v].append(tot - L1[v])
        else:
            for v in self.spec: self.O1[v].append(np.zeros(3))
        pm = _nrm(lp); out = self._bal(pm, self.mixed, nb['m'], 'm')
        self.T.append(Tt); self.raw_t3.append(t3); self.raw_p.append(p_pkg); self.mixed.append(pm); self.S.append(s); self.ss.append(float(s @ s)); self.PB.append(Pb); self.Gt.append(g)
        self.Rv.append(rv); self.rr.append(float(rv @ rv)); self.Dfeat.append(d); self.dd.append(float(d @ d)); self.t += 1
        return out


if __name__ == '__main__':
    import os, sys, time
    emb = sys.argv[1] if len(sys.argv) > 1 else 'p-spd1-t05'
    from track2.insession_stream8 import XSPEC
    from track2 import runid_run as rr
    from track2.runid_engine import engine
    XS0 = {k: (l, a, '') for k, (l, a, n) in XSPEC.items()}; REC = dict(RECOMMENDED, xspec=XS0)          # the recorded x views are already normalised by the package
    def surrogate(G):
        ev, U = np.linalg.eigh(G); return U * np.sqrt(np.maximum(ev, 0))                                  # vectors with the same Gram matrix
    def replay(h, s, F, cs, cd, with_r=True):
        out = []; tt = []
        for i in range(len(s['p'])):
            t0 = time.perf_counter(); a = ({v: F[v][i] * (cd if v == 'D' else 1.0) for v in 'ODAE'}, F['S'][i] * cs, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in ('osc', 'sh', 'slow')})
            out.append(h.step(*a, rvec=F['R'][i]) if with_r else h.step(*a)); tt.append(time.perf_counter() - t0)
        return np.array(out), tt
    OPT = {'r_part': (dict(r_part=True), dict(pcv='R')), 'r_nb m': (dict(r_nb='m'), dict(nb={'m': ('knn', 'R', 10)})), 'r_nb tpm': (dict(r_nb='tpm'), dict(nb={k: ('knn', 'R', 10) for k in 'tpm'})), 'r_det': (dict(r_det=True), dict(det='R')),
           'all': (dict(r_part=True, r_nb='tpm', r_det=True), dict(pcv='R', nb={k: ('knn', 'R', 10) for k in 'tpm'}, det='R'))}
    worst = {'off': 0.0, 'off (rvec given)': 0.0, **{k: 0.0 for k in OPT}, 'SR everywhere': 0.0}; times = {'v26': [], 'all': []}
    for fold, mode, seed in (('LOSO-P09', 'shuffle', 1), ('LOSO-P02', 'chrono', 0), ('LOSO-P10', 'runshuffle', 2), ('S1k2', 'shuffle', 0), ('LOSO-P05', 'task', 0)):
        for s0 in rr.L.sessions(fold, mode, seed, light=True)[:2]:
            s = rr.with_emb(s0, emb); F = {v: surrogate(s['G'][v]) for v in ('O', 'D', 'A', 'E', 'S', 'osc', 'sh', 'slow', 'R')}; n = len(s['p']); cs, cd = np.sqrt(n / s['nS']), np.sqrt(n / s['nD'])   # the detector divides squared distances by the vector length
            ref, tt = replay(RobustHeadsP(**REC), s, F, cs, cd, with_r=False); times['v26'] += tt
            worst['off'] = max(worst['off'], np.abs(replay(RobustHeadsR(**REC), s, F, cs, cd, with_r=False)[0] - ref).max()); worst['off (rvec given)'] = max(worst['off (rvec given)'], np.abs(replay(RobustHeadsR(**REC), s, F, cs, cd)[0] - ref).max())
            for k, (o_, e_) in OPT.items():
                o, tt = replay(RobustHeadsR(**REC, **o_, r_det_scale=CS * n / s['nS']), s, F, cs, cd); worst[k] = max(worst[k], np.abs(o - engine(s, **dict(rr.V26, **e_))[0]).max())      # surrogate state vectors have length n, not nS
                if k == 'all': times['all'] += tt
            F2 = dict(F, R=surrogate(s['G']['SR']))           # SR = state / sqrt(CS) and r side by side: its Gram matrix is Sn + R
            o, _ = replay(RobustHeadsR(**REC, **dict(SR_EVERYWHERE, r_det_scale=CS / 2 * n / s['nS'])), s, F2, cs, cd); worst['SR everywhere'] = max(worst['SR everywhere'], np.abs(o - engine(s, **dict(rr.V26, pcv='SR', nb={k: ('knn', 'SR', 10) for k in 'tpm'}, det='SR'))[0]).max())
        print(fold, mode, seed, 'max |RobustHeadsR - reference| so far', {k: '%.1e' % v for k, v in worst.items()}, flush=True)
    print('off = options off vs insession_stream9.RobustHeadsP(RECOMMENDED);  the options = vs track2/runid_engine.py with the same use of the embedding view R')
    print('step time per window, one CPU thread: v26 heads %.2f ms (p95 %.2f), all options %.2f ms (p95 %.2f)' % (1e3 * np.mean(times['v26']), 1e3 * np.quantile(times['v26'], .95), 1e3 * np.mean(times['all']), 1e3 * np.quantile(times['all'], .95)))
