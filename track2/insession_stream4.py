"""Streaming reference implementation, ORDER-ROBUST variant ("state-local v19").  Nothing uses the delivery index as time;
the count of delivered windows is used only for the head ramp and for the minimum number of windows before the heads act.

WHAT CHANGES AGAINST insession_stream5_var.Heads (v19):
  1. student views are NOT causally re-centred: feed  x_v / sd_v  (x_v = the view vector BEFORE the package's running-mean re-centring,
     sd_v = the package's existing scale vector of that view).  Any constant offset is irrelevant (the kernel is double-centred on the
     delivered windows), so (x_v - mu_v) / sd_v or (x_v - training mean) / sd_v give the same result; do not subtract the running mean.
  2. a STATE vector per window (38-58 Hz tangent space, see state_vector below) defines neighbourhoods instead of delivery time;
  3. every balancing step (tri3 teacher, package posterior used inside the gated teacher, final output) is
         q_t = (K0 * uniform + P_t + sum of P over the K nearest PREVIOUSLY DELIVERED windows in state space) / (K0 + 1 + #neighbours)
         balanced_t = normalise(P_t / max(q_t, 1e-6))                 (all previous windows while fewer than K+1 were delivered)
     The class returns the FINAL posterior; the package must not apply its own running balance afterwards.
Heads, co-teaching, gate, exponents and ramp are exactly v19:  spec = {view: (ridge, exponent, shrink)}.

INPUTS PER DELIVERED WINDOW  (step):
  feats    {view: vector}   'O' / 'D' = off-diagonal / diagonal entries of the un-centred tsg vector / sd (7 x 820, 7 x 41),
                            'A' = off-diagonal entries of the un-centred delay-embedded tangent vector / sd (3 x 3321), 'E' = un-centred erp vector / sd (3280)
  state    (861,)           state_vector(raw window)
  p_pkg    (3,)             the package's blended output BEFORE balancing
  t3       (3,)             tri3 posterior BEFORE balancing (rows normalised)
  gate_raw float            the shipped per-window recognition gate  max(router, deep person gate) * agreement
FIT-TIME STATISTICS (per package fit; training rows = all rows the package is fitted on):
  per student view: sd_v  (already in the package; unchanged).  No new statistic.
  state: R_hi  = Riemannian mean (pyriemann mean_riemann, maxiter 50) of the training windows' 38-58 Hz OAS covariances (41 x 41), stored as R_hi^(-1/2);
         sd_hi = standard deviation over the training rows of the tangent vectors (861,)   [plain std around the training mean; the mean itself is not needed]
State kept per stream: the Gram matrix of every student view, the state vectors, and four (t, 3) arrays (teacher, refined teachers, raw tri3, raw package, mixed outputs).

  python -m track2.insession_stream4 auto equality of RobustHeadsAuto (order detector + soft switch) with track2.insession_r5_lib, four orders
  python -m track2.insession_stream4      equality with the batch code (track2.insession_r4_robust) on all folds, chronological and shuffled; timing;
                                          state vector from the raw window against the cached one."""
import numpy as np, time, sys
SPEC_V19 = {'O': (0.1, 0.75, .75), 'D': (0.3, 0.3, .75), 'A': (0.3, 0.3, 1.), 'E': (1.0, 0.15, 1.)}
SPEC_V18 = {'O': (0.1, 1.0, .75), 'D': (0.3, 0.3, .75)}
GAMMA, BETA_H, MIN_N, T_FULL, K_NB, K0 = 4.0, 3.0, 12, 90.0, 10, 3.0

def state_vector(x, isq_hi, sd_hi, sfreq=120.0):
    """x: raw window (41, 480).  38-58 Hz Butterworth-4 band-pass (zero-phase inside the window), OAS-shrunk covariance exactly as
    final_submission.band_covs, whitening by R_hi^(-1/2), matrix log, upper triangle with sqrt(2) on the off-diagonals, divided by sd_hi."""
    from scipy.signal import butter, sosfiltfilt
    f = sosfiltfilt(butter(4, (38.0, 58.0), fs=sfreq, btype='bandpass', output='sos'), np.asarray(x, np.float64), axis=-1); f = f - f.mean(-1, keepdims=True)
    c, t = f.shape; S = f @ f.T / t; mu = np.trace(S) / c; al = np.mean(S ** 2); den = (t + 1.0) * (al - mu ** 2 / c); sh = min((al + mu ** 2) / den, 1.0) if den > 0 else 1.0
    Cm = (1 - sh) * S + sh * mu * np.eye(c) + 1e-8 * max(mu, 1e-30) * np.eye(c); W = isq_hi @ Cm @ isq_hi; w, v = np.linalg.eigh(W); L = (v * np.log(np.maximum(w, 1e-12))) @ v.T
    iu = np.triu_indices(c); return L[iu] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)) / sd_hi

def _targets(P):
    q = np.maximum(P, 1e-6) ** GAMMA; q /= q.sum(1, keepdims=True); t = len(q)
    for _ in range(8): q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
    return q - q.mean(0)

def _lsm(s):
    z = BETA_H * s; z = z - z.max(); return z - np.log(np.exp(z).sum())

class RobustHeads:
    def __init__(self, spec=SPEC_V19, K=K_NB, cap=256):
        self.spec = spec; self.K = K; self.t = 0; self.gsum = 0.0; self.cap = cap
        self.Z = {v: [] for v in spec}; self.G = {v: np.zeros((cap, cap)) for v in spec}
        self.S = []; self.ss = []                                   # state vectors and their squared norms
        self.T = []; self.T2 = {v: [] for v in spec}; self.raw_t3 = []; self.raw_p = []; self.mixed = []

    def _nb(self, s):
        t = self.t
        if t <= self.K: return np.arange(t)
        D = np.array(self.ss) - 2.0 * (np.array(self.S) @ s); return np.argpartition(D, self.K - 1)[:self.K]

    @staticmethod
    def _bal(P, hist, nb):
        q = (K0 / 3.0 + P + (np.array(hist)[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb)); r = P / np.maximum(q, 1e-6); return r / r.sum()

    def step(self, feats, state, p_pkg, t3, gate_raw):
        t = self.t; s = np.asarray(state, np.float64); p_pkg = np.asarray(p_pkg, np.float64); t3 = np.asarray(t3, np.float64); nb = self._nb(s)
        t3b = self._bal(t3, self.raw_t3, nb); Pb = self._bal(p_pkg, self.raw_p, nb)
        self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - 0.3) / 0.4, 0, 1)); Tt = (1 - g) * t3b + g * Pb; r = min(1.0, t / T_FULL)
        fits = {}; H1 = {v: np.full(3, np.log(1 / 3)) for v in self.spec}; H2 = dict(H1)
        if t >= MIN_N: q1 = _targets(np.array(self.T))
        for v, (lam, a, sh) in self.spec.items():
            z = np.asarray(feats[v], np.float64); Gv = self.G[v]; gk = np.array(self.Z[v]) @ z if t else np.zeros(0)
            if t >= MIN_N:
                Gp = Gv[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t
                kq = (gk - m0 - gk.mean() + mm) / sc; Mi = np.linalg.inv(Kc / sc + lam * np.eye(t)); fits[v] = (kq, Mi); H1[v] = _lsm(kq @ (Mi @ q1))
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2); G2[:t, :t] = Gv[:t, :t]; self.G[v] = Gv = G2
            Gv[t, :t] = gk; Gv[:t, t] = gk; Gv[t, t] = z @ z; self.Z[v].append(z)
        lp = np.log(p_pkg)
        if t >= MIN_N:
            for v, (lam, a, sh) in self.spec.items():                 # round 2: head v re-taught by teacher x the OTHER heads (windows < t)
                kq, Mi = fits[v]; H2[v] = _lsm(kq @ (Mi @ _targets(np.array(self.T2[v]))))
            lp = lp + sum(a * r * (1 - sh * g) * H2[v] for v, (lam, a, sh) in self.spec.items())
            L1 = {v: a * r * (1.0 if sh < 1.0 else (1.0 - g)) * H1[v] for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
            for v in self.spec:
                l2 = np.log(Tt) + tot - L1[v]; e = np.exp(l2 - l2.max()); self.T2[v].append(e / e.sum())
        else:
            for v in self.spec: self.T2[v].append(Tt)
        e = np.exp(lp - lp.max()); pm = e / e.sum(); out = self._bal(pm, self.mixed, nb)
        self.T.append(Tt); self.raw_t3.append(t3); self.raw_p.append(p_pkg); self.mixed.append(pm); self.S.append(s); self.ss.append(float(s @ s)); self.t += 1
        return out

class RobustHeadsAuto(RobustHeads):
    """RobustHeads + ORDER DETECTOR and soft switch (same step interface; RobustHeads itself is unchanged).
    Detector (label-free, causal): for each delivered window i >= 3, r_i = fraction of the earlier windows that are closer to window i than the
    window delivered just before it, in the detector distance  ||d state||^2 / 861 + ||d feats['D']||^2 / 287  (state vector and un-centred tsg diagonal).
    Under an exchangeable (random) delivery order r_i is uniform, so  z_i = sum_j (0.5 - r_j) / sqrt(n / 12)  ~ N(0, 1); temporal coherence makes z grow.
    w_i = clip((z_i - z0) / (z1 - z0), 0, 1) is the weight of the TIME-local prior in every balancing step:
        q = w_i * q_time + (1 - w_i) * q_state,   q_time = the package's running balance (q <- q + max(1 / (3 + n), bal_step) (P - q), from uniform),
        q_state as in RobustHeads.  One extra setting: bal_step (the package's own balancing step, 0.05).  No new input, no new fit-time statistic."""
    def __init__(self, spec=SPEC_V19, K=K_NB, cap=256, z0=2.0, z1=4.0, bal_step=0.05, ramp=T_FULL):
        super().__init__(spec, K, cap); self.z0, self.z1, self.bal_step = z0, z1, bal_step; self.Sd = 0.0; self.m = 0; self.w = 0.0; self.z = 0.0; self.qt = {}; self.Dfeat = []; self.dd = []
    def _bal(self, P, hist, nb):
        key = id(hist); qt = self.qt.get(key, np.full(3, 1 / 3)); qt = qt + max(1.0 / (3.0 + self.t + 1), self.bal_step) * (P - qt); self.qt[key] = qt
        qs = (K0 / 3.0 + P + (np.array(hist)[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb)); q = self.w * qt + (1 - self.w) * qs; r = P / np.maximum(q, 1e-6); return r / r.sum()
    def step(self, feats, state, p_pkg, t3, gate_raw):
        t = self.t; s = np.asarray(state, np.float64); d = np.asarray(feats['D'], np.float64)
        if t >= 3:
            D = (np.array(self.ss) + s @ s - 2.0 * (np.array(self.S) @ s)) / len(s) + (np.array(self.dd) + d @ d - 2.0 * (np.array(self.Dfeat) @ d)) / len(d)
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self.m += 1; self.z = self.Sd / np.sqrt(self.m / 12.0); self.w = float(np.clip((self.z - self.z0) / (self.z1 - self.z0), 0, 1))
        out = super().step(feats, state, p_pkg, t3, gate_raw); self.Dfeat.append(d); self.dd.append(float(d @ d)); return out


if __name__ == '__main__':
    from track2.insession_r4_robust import *
    from track2.insession_r4_robust import _DG2
    NAMES = {'O': 'tsgO', 'D': 'tsgD', 'A': 'x:aug-g|O', 'E': 'erp'}; ref = ref_per(); worst = 0.0; times = []; res = {}
    def feats_for(k, o):
        F = {}
        for key, nm in NAMES.items():
            exact = (k != 'SCH') and not (key == 'A' and not os.path.exists(f'{C}/xraw-aug-g-{k}.npz')); F[key] = variant(k, nm, o, 'raw' if exact else 'rows')
        return F
    def batch(k, o, F):
        d = base(k); seg = d['seg'][o]; p = d['p_AB'][o]; z = np.load(C + '/gate-deep2.npz'); graw = (np.maximum(z['g_' + k], z['s_' + k]) * z['a_' + k])[o]
        t3raw = nrm(TT(k, 'power' if k == 'SCH' else 'fused')[d['ite']][o]); Xs = state_view(k, 'hi')[o]; out = np.empty_like(p)
        for idx in [np.flatnonzero(seg == s) for s in dict.fromkeys(seg.tolist())]:
            Gs = Xs[idx] @ Xs[idx].T; B = lambda P: bal_state(P, Gs, K_NB); t3 = nrm(B(t3raw[idx])); Pb = nrm(B(p[idx]))
            g = np.clip((np.cumsum(graw[idx]) / np.arange(1, len(idx) + 1) - 0.3) / 0.4, 0, 1); Tt = (1 - g[:, None]) * t3 + g[:, None] * Pb
            l = em_stream([F[key][idx] @ F[key][idx].T for key in NAMES], np.log(p[idx]), Tt, g, V19, retro=False); pm = np.exp(l - l.max(1, keepdims=True)); out[idx] = B(pm / pm.sum(1, keepdims=True))
        return out, graw, t3raw, Xs
    if len(sys.argv) > 1 and sys.argv[1] == 'auto':     # equality of RobustHeadsAuto with the batch code (track2.insession_r5_lib.run5, bal='blend')
        from track2.insession_r5_lib import run5, order5
        for seed in (0, 1, 101, 200):
            per = {}
            for k in FOLDS:
                d = base(k); ob, Wb, Zb, o = run5(k, seed, ret='all', bal='blend', det=('hi', 'tsgD')); F = feats_for(k, o); seg = d['seg'][o]; p = d['p_AB'][o]; out = np.empty_like(p)
                z = np.load(C + '/gate-deep2.npz'); graw = (np.maximum(z['g_' + k], z['s_' + k]) * z['a_' + k])[o]; t3raw = nrm(TT(k, 'power' if k == 'SCH' else 'fused')[d['ite']][o]); Xs = state_view(k, 'hi')[o]
                for idx in [np.flatnonzero(seg == s) for s in dict.fromkeys(seg.tolist())]:
                    h = RobustHeadsAuto(SPEC_V19, bal_step=float(d['bal_step']))
                    for i in idx:
                        t0 = time.perf_counter(); out[i] = h.step({key: F[key][i] for key in NAMES}, Xs[i], p[i], t3raw[i], graw[i]); times.append(time.perf_counter() - t0)
                worst = max(worst, float(np.abs(out - ob).max())); per[k] = float(np.mean(list(cells(out, dict(y=d['y'][o], cell=d['cell'][o])).values())))
            pr = proxies_from_per(per) - proxies_from_per(ref)
            print('RobustHeadsAuto, order seed %-4d easy %+5.2f allLOSO %+5.2f SCH %+5.2f PK %+5.2f' % (seed, *pr), flush=True)
        print('max |streaming - batch| output difference over all folds and orders: %.2e' % worst)
        print('step time per window (4 views, detector and balancing included): mean %.2f ms, p95 %.2f ms, max %.2f ms' % (1e3 * np.mean(times), 1e3 * np.quantile(times, .95), 1e3 * np.max(times)))
        sys.exit()
    for seed in (0, 1):
        per = {}
        for k in FOLDS:
            d = base(k); o = order_any(k, seed); F = feats_for(k, o); ob, graw, t3raw, Xs = batch(k, o, F); seg = d['seg'][o]; p = d['p_AB'][o]; out = np.empty_like(p)
            for idx in [np.flatnonzero(seg == s) for s in dict.fromkeys(seg.tolist())]:
                h = RobustHeads(SPEC_V19)
                for i in idx:
                    t0 = time.perf_counter(); out[i] = h.step({key: F[key][i] for key in NAMES}, Xs[i], p[i], t3raw[i], graw[i]); times.append(time.perf_counter() - t0)
            worst = max(worst, float(np.abs(out - ob).max())); per[k] = float(np.mean(list(cells(out, dict(y=d['y'][o], cell=d['cell'][o])).values())))
        pr = proxies_from_per(per) - proxies_from_per(ref); res[seed] = pr
        print('%-28s easy %+5.2f allLOSO %+5.2f SCH %+5.2f PK %+5.2f | S3 %s' % ('chronological' if seed == 0 else 'random permutation (seed 1)', *pr, ' '.join('%+.0f' % (per[k] - ref[k]) for k in S3)), flush=True)
    print('max |streaming - batch| output difference over all folds, both orders: %.2e' % worst)
    print('step time per window (4 views, state-local balancing included): mean %.2f ms, p95 %.2f ms, max %.2f ms' % (1e3 * np.mean(times), 1e3 * np.quantile(times, .95), 1e3 * np.max(times)))
    # state vector from the RAW window against the cached state view (fold S3-P03): needs the training reference
    from track2.insession_fam import covs, train_rows, riemann_mean, spd_fn
    k = 'S3-P03'; tr = np.sort(train_rows(k)); isq = spd_fn(riemann_mean(np.asarray(covs('hi')[tr], np.float64)), lambda w: 1. / np.sqrt(w))[0]; zz = np.load(f'{C}/xraw-hi-g-{k}.npz')
    X = np.load(R + '/data/track2/seen/proteus_scherer_uv.npz')['X']; ite = base(k)['ite'][:40]; tt = []; err = 0.0
    for j, row in enumerate(ite):
        t0 = time.perf_counter(); sv = state_vector(X[row], isq, zz['sd']); tt.append(time.perf_counter() - t0)
        err = max(err, float(np.abs(sv - zz['T'][j].astype(np.float64) / zz['sd']).max()))     # cached state view = (T - prior) / sd; the offset prior / sd is constant and irrelevant
    print('state vector from the raw window vs cached tangent vector / sd: max difference %.1e (float32 cache); time %.2f ms per window' % (err, 1e3 * np.mean(tt)))
