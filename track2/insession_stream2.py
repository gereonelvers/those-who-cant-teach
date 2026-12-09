"""Streaming reference implementation, round 2: product of two soft-label kernel-ridge heads on the cached tsg view,
one on its OFF-DIAGONAL tangent entries (cross-channel covariance terms, 7 x 820), one on its DIAGONAL entries (7 x 41).

Feature computation per window (identical to the package's existing tsg view; nothing new to ship except the split):
  1. 7 band-pass filters (TS_BANDS 4-8 ... 30-38 Hz, Butterworth 4, zero-phase within the 4-s window), OAS-shrunk 41x41 covariance per band
  2. whitening by the TRAINING Riemannian-mean reference of each band, matrix log, upper triangle (sqrt2 off-diagonals)  -> 6027-d
  3. causal re-centring (running mean, prior = training mean, k0 5, min_step .03), z-scoring with the training std
  4. split into O (off-diagonal, 5740-d) and D (diagonal, 287-d) index sets
Head (per block b in {O, D}; LAM_O .1, LAM_D .3, GAMMA 4, BETA_H 3, active from window 12):
     K = Gram of the past windows of block b, double-centred on the past, / mean diagonal
     q = Sinkhorn_8(P_past ** 4)   (class-balanced soft targets from the package's balanced posteriors)
     H_b = softmax(3 * k_b(z_t, past) (K + LAM_b I)^-1 (q - mean q))
out_t = deployed_balance( p_pkg_t * H_O^(.75 r_t) * H_D^(.15 r_t) ),  r_t = min(1, t/90)
  python -m track2.insession_stream2     checks equality with the batch harness, times head and feature computation."""
import numpy as np, time
LAM = {'O': 0.1, 'D': 0.3}; ALPHA = {'O': 0.75, 'D': 0.15}; GAMMA, BETA_H, MIN_N, T_FULL = 4.0, 3.0, 12, 90.0
_IU = np.triu_indices(41); _DG = np.tile(_IU[0] == _IU[1], 7)

class BlockHead:
    def __init__(self, lam, cap=256):
        self.lam = lam; self.Z = []; self.G = np.zeros((cap, cap)); self.t = 0
    def step(self, z, P_past):
        t = self.t; g = np.array([zz @ z for zz in self.Z]) if t else np.zeros(0); H = np.full(3, 1 / 3)
        if t >= MIN_N:
            Gp = self.G[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t; Kc = Kc / sc
            q = np.maximum(P_past, 1e-6) ** GAMMA; q /= q.sum(1, keepdims=True)
            for _ in range(8): q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
            s = ((g - m0 - g.mean() + mm) / sc) @ np.linalg.solve(Kc + self.lam * np.eye(t), q - q.mean(0))
            e = np.exp(BETA_H * (s - s.max())); H = e / e.sum()
        if t + 1 > len(self.G):
            G2 = np.zeros((2 * len(self.G),) * 2); G2[:t, :t] = self.G[:t, :t]; self.G = G2
        self.G[t, :t] = g; self.G[:t, t] = g; self.G[t, t] = z @ z; self.Z.append(z); self.t += 1
        return H

class InSessionHead2:
    def __init__(self):
        self.h = {'O': BlockHead(LAM['O']), 'D': BlockHead(LAM['D'])}; self.P = []; self.t = 0
    def step(self, z_tsg, p_pkg, P_pkg_balanced):
        """returns the un-balanced mixed posterior for this window; the caller applies the deployed balancing."""
        z = np.asarray(z_tsg, np.float64); Pp = np.array(self.P) if self.P else np.zeros((0, 3)); r = min(1.0, self.t / T_FULL)
        lp = np.log(np.maximum(p_pkg, 1e-12))
        for b, zz in (('O', z[~_DG]), ('D', z[_DG])):
            lp = lp + ALPHA[b] * r * np.log(np.maximum(self.h[b].step(zz, Pp), 1e-9))
        self.P.append(np.asarray(P_pkg_balanced, np.float64)); self.t += 1
        p = np.exp(lp - lp.max()); return p / p.sum()

if __name__ == '__main__':
    from track2.insession_lib import *
    from track2 import insession_heads as ih
    ref = ref_per(); outs = {}; times = []; B = dict(gamma=GAMMA, beta_h=BETA_H, min_n=MIN_N, step=1, bl=0)
    HO = ih.get('krr', dict(B, vw={'tsgO': 1}, lam=LAM['O'])); HD = ih.get('krr', dict(B, vw={'tsgD': 1}, lam=LAM['D'])); r = ih.ramp()
    worst = 0.0
    for k in FOLDS:
        d = base(k); Z = views(k)['tsg']; pm = np.empty((len(Z), 3))
        for idx in streams(k):
            head = InSessionHead2()
            for i in idx:
                t0 = time.perf_counter(); pm[i] = head.step(Z[i], d['p_AB'][i], d['P_AB'][i]); times.append(time.perf_counter() - t0)
        outs[k] = balance(pm, d['seg'], float(d['bal_step']))
        worst = max(worst, float(np.abs(outs[k] - ih.mixn(k, [HO, HD], [ALPHA['O'], ALPHA['D']], [r, r])).max()))
    per = per_fold(outs)
    print('max |streaming - batch| output difference: %.2e' % worst)
    print('streaming: easy %+.2f allLOSO %+.2f SCH %+.2f PK %+.2f' % tuple(proxies_from_per(per) - proxies_from_per(ref)), '|', ' '.join('%+.1f' % (per[k] - ref[k]) for k in S3))
    print('head time per window: mean %.2f ms, p95 %.2f ms, max %.2f ms' % (1e3 * np.mean(times), 1e3 * np.quantile(times, .95), 1e3 * np.max(times)))
    # feature cost from the raw window (steps 1-3), single thread
    from track2.insession_fam import covs, spd_fn, upper, TS_BANDS
    from scipy.signal import butter, sosfiltfilt
    X = np.load(R + '/data/track2/seen/proteus_scherer_uv.npz')['X'][:50].astype(np.float64); sos = [butter(4, b, fs=120., btype='bandpass', output='sos') for b in TS_BANDS]
    isq = np.stack([np.eye(41)] * 7); eye = np.eye(41); tt = []
    for x in X:
        t0 = time.perf_counter(); Cs = []
        for s in sos:
            f = sosfiltfilt(s, x, axis=-1); f -= f.mean(-1, keepdims=True); S = f @ f.T / f.shape[-1]; mu = np.trace(S) / 41; al = np.mean(S ** 2)
            den = (f.shape[-1] + 1.) * (al - mu ** 2 / 41); sh = min((al + mu ** 2) / den, 1.) if den > 0 else 1.; Cs.append((1 - sh) * S + sh * mu * eye)
        Cs = np.stack(Cs); z = upper(spd_fn(isq @ Cs @ isq, np.log)).reshape(-1); tt.append(time.perf_counter() - t0)
    print('tsg feature time per window from raw (7 band-pass + OAS covariance + whitening + log map): mean %.2f ms' % (1e3 * np.mean(tt)))
