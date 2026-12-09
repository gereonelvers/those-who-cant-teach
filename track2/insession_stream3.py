"""Streaming reference implementation, round 3: co-taught product of in-session heads with an external TEACHER.

Inputs per window t (0-based position in the stream):
  feats    : {view: vector}  -- 'O' / 'D' = off-diagonal / diagonal entries of the package's tsg view (7 x 820, 7 x 41);
             'A' = off-diagonal entries (3 x 3321) of the delay-embedded tangent-space view (see FEATURE A below); 'E' = the package's erp view (3280)
  p_pkg    : package posterior before its balancing            (the base that is corrected)
  P_pkg    : package posterior after its causal balancing      (used only inside the gated teacher)
  t3       : teacher (tri3) posterior after the same causal balancing
  gate_raw : the shipped per-window recognition gate max(router, deep person gate) * agreement
Per window:
  g      = clip((running mean of gate_raw over the stream so far - 0.3) / 0.4, 0, 1)
  T_t    = (1 - g) * t3 + g * P_pkg                                                   (gated teacher)
  for every view j (kernel K_j = Gram of the past, double-centred on the past, / mean diagonal; ONE factorisation, two targets):
      H1_j(t) = softmax(3 * k_j(t) (K_j + lam_j I)^-1 (q1 - mean))        q1   = Sinkhorn_8(T_past ** 4)
      H2_j(t) = softmax(3 * k_j(t) (K_j + lam_j I)^-1 (q2_j - mean))      q2_j = Sinkhorn_8(T2_j,past ** 4)
  T2_j(t) = normalise(T_t * prod_{i != j} H1_i(t) ** (a_i * r_t))         (teacher refined by the OTHER views; stored for later windows)
  out_t   = deployed_balance( p_pkg * prod_j H2_j(t) ** (a_j * r_t * (1 - 0.5 g)) ),   r_t = min(1, t / 90)
Heads are uniform before window 12.  No labels, no run boundaries.
FEATURE A (new; needs 3 reference matrices 82x82, a prior mean and a scale vector of length 3 x 3403 from training):
  band-pass 4-8 / 8-13 / 13-30 Hz (Butterworth 4, zero-phase), stack [x(t); x(t + lag)] with lag 15 / 8 / 3 samples (120 Hz),
  OAS-shrunk 82x82 covariance, whitening by the training Riemannian mean, matrix log, upper triangle (sqrt2 off-diagonals),
  causal re-centring (prior = training mean, k0 5, min_step .03), division by the training std; keep the off-diagonal entries.
  python -m track2.insession_stream3 [OD|ODAE]   checks equality with the batch harness on all folds and times it."""
import numpy as np, time, sys
SPECS = {'OD': {'O': (0.1, 1.0), 'D': (0.3, 0.3)}, 'ODAE': {'O': (0.1, 0.75), 'D': (0.3, 0.3), 'A': (0.3, 0.3), 'E': (1.0, 0.15)}}   # view: (ridge, exponent)
GAMMA, BETA_H, MIN_N, T_FULL, SHRINK = 4.0, 3.0, 12, 90.0, 0.5

def _sink(P):
    q = np.maximum(P, 1e-6) ** GAMMA; q /= q.sum(1, keepdims=True); t = len(q)
    for _ in range(8): q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
    return q - q.mean(0)

class CoTaughtHeads:
    def __init__(self, spec, cap=256):
        self.spec = spec; self.Z = {v: [] for v in spec}; self.G = {v: np.zeros((cap, cap)) for v in spec}
        self.T = []; self.T2 = {v: [] for v in spec}; self.t = 0; self.gsum = 0.0

    def step(self, feats, p_pkg, P_pkg, t3, gate_raw):
        t = self.t; self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - 0.3) / 0.4, 0, 1))
        Tt = (1 - g) * t3 + g * P_pkg; r = min(1.0, t / T_FULL); H1, H2 = {}, {}
        if t >= MIN_N: q1 = _sink(np.array(self.T))
        for v, (lam, a) in self.spec.items():
            z = np.asarray(feats[v], np.float64); Gv = self.G[v]
            gk = np.array([zz @ z for zz in self.Z[v]]) if t else np.zeros(0); H1[v] = H2[v] = np.full(3, 1 / 3)
            if t >= MIN_N:
                Gp = Gv[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t; Kc = Kc / sc
                A = np.linalg.solve(Kc + lam * np.eye(t), np.hstack([q1, _sink(np.array(self.T2[v]))]))
                s = ((gk - m0 - gk.mean() + mm) / sc) @ A
                for H, ss in ((H1, s[:3]), (H2, s[3:])):
                    e = np.exp(BETA_H * (ss - ss.max())); H[v] = e / e.sum()
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2); G2[:t, :t] = Gv[:t, :t]; self.G[v] = Gv = G2
            Gv[t, :t] = gk; Gv[:t, t] = gk; Gv[t, t] = z @ z; self.Z[v].append(z)
        L1 = {v: self.spec[v][1] * r * np.log(np.maximum(H1[v], 1e-9)) for v in self.spec}; tot = sum(L1.values())
        for v in self.spec:
            lp = np.log(Tt) + tot - L1[v]; e = np.exp(lp - lp.max()); self.T2[v].append(e / e.sum())
        self.T.append(Tt); self.t += 1
        lp = np.log(np.maximum(p_pkg, 1e-300)) + sum(self.spec[v][1] * r * (1 - SHRINK * g) * np.log(np.maximum(H2[v], 1e-9)) for v in self.spec)
        e = np.exp(lp - lp.max()); return e / e.sum()

if __name__ == '__main__':
    from track2.insession_r3_lib import *
    from track2 import insession_r3_co as co
    from track2.insession_teacher_full import T as TT
    from track2.insession_fam import xview
    name = sys.argv[1] if len(sys.argv) > 1 else 'ODAE'; spec = SPECS[name]; ref = ref_per(); z = np.load(C + '/gate-deep2.npz')
    iu = np.triu_indices(41); dg = np.tile(iu[0] == iu[1], 7); iu2 = np.triu_indices(82); dg2 = np.tile(iu2[0] == iu2[1], 3)
    cs = co.build({v: a for v, (_, a) in spec.items()}, 2, base=dict(gamma=GAMMA, beta_h=BETA_H, min_n=MIN_N, step=1, bl=0), tname='gated:cum')
    gr = gated_ramp(mode='cum'); outs, times, worst = {}, [], 0.0
    for k in FOLDS:
        d = base(k); seg, stp, ite = d['seg'], float(d['bal_step']), d['ite']; V = views(k)
        F = {'O': V['tsg'][:, ~dg], 'D': V['tsg'][:, dg]}
        if 'A' in spec: F['A'] = xview('aug', 'g', k, build=False).astype(np.float64)[:, ~dg2]; F['E'] = V['erp']
        t3 = nrm(balance(TT(k, 'power' if k == 'SCH' else 'fused')[ite], seg, stp)); Pb = nrm(balance(d['p_AB'], seg, stp))
        graw = np.maximum(z['g_' + k], z['s_' + k]) * z['a_' + k]; pm = np.empty((len(ite), 3))
        for idx in streams(k):
            h = CoTaughtHeads(spec)
            for i in idx:
                t0 = time.perf_counter(); pm[i] = h.step({v: F[v][i] for v in spec}, d['p_AB'][i], Pb[i], t3[i], graw[i]); times.append(time.perf_counter() - t0)
        outs[k] = balance(pm, seg, stp)
        worst = max(worst, float(np.abs(outs[k] - mix(k, [head(c) for c in cs], [a for _, a in spec.values()], [gr] * len(cs))).max()))
    per = {k: fold_score(k, outs[k]) for k in FOLDS}
    print('max |streaming - batch| output difference: %.2e' % worst); line(f'streaming {name}, co-taught, gated teacher (running-mean gate)', per)
    print('head time per window (%d views): mean %.2f ms, p95 %.2f ms, max %.2f ms' % (len(spec), 1e3 * np.mean(times), 1e3 * np.quantile(times, .95), 1e3 * np.max(times)))
    if 'A' in spec:   # cost of feature A from the raw window
        from scipy.signal import butter, sosfiltfilt
        from track2.insession_fam import spd_fn, upper
        X = np.load(R + '/data/track2/seen/proteus_scherer_uv.npz')['X'][:40].astype(np.float64); tt = []; eye = np.eye(82); isq = np.stack([eye] * 3)
        sos = [butter(4, b, fs=120., btype='bandpass', output='sos') for b in ((4., 8.), (8., 13.), (13., 30.))]
        for x in X:
            t0 = time.perf_counter(); Cs = []
            for s, lag in zip(sos, (15, 8, 3)):
                f = sosfiltfilt(s, x, axis=-1); f = np.concatenate([f[:, :-lag], f[:, lag:]], 0); f -= f.mean(-1, keepdims=True); S = f @ f.T / f.shape[-1]
                mu = np.trace(S) / 82; al = np.mean(S ** 2); den = (f.shape[-1] + 1.) * (al - mu ** 2 / 82); sh = min((al + mu ** 2) / den, 1.) if den > 0 else 1.; Cs.append((1 - sh) * S + sh * mu * eye)
            zz = upper(spd_fn(isq @ np.stack(Cs) @ isq, np.log)).reshape(-1); tt.append(time.perf_counter() - t0)
        print('feature A from raw (3 band-pass, 82x82 OAS covariance, whitening, log map): mean %.2f ms per window' % (1e3 * np.mean(tt)))
