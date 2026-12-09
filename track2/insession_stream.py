"""Streaming reference implementation of the label-free in-session head (what `predict` has to do per window).

State per stream: the tsg feature vectors of the earlier windows (or just their Gram matrix) and the package's balanced
posteriors for them.  Per window t (0-based), given z_t = tsg view of the window (tangent space at the training reference,
causally re-centred, z-scored with training statistics -- exactly the `tsg` array of views3-<fold>.npz) and the package output:
    if t >= MIN_N:
        K   = Gram of the past windows, double-centred on the past, divided by its mean diagonal
        q   = Sinkhorn_8( P_past ** GAMMA )            rows sum to 1, columns sum to t/3   (class-balanced soft targets)
        A   = (K + LAM I)^-1 (q - mean(q))
        s   = k(z_t, past) (centred / scaled the same way) @ A
        H   = softmax(BETA_H * s)
    else H = uniform
    out_t = deployed_balance( p_pkg_t * H ** (ALPHA * min(1, t / T_FULL)) )
    then append z_t and the package's own balanced posterior P_t (NOT out_t) to the state.
No labels, no metadata, no run boundaries.  `python -m track2.insession_stream` checks equality with the batch harness and times it."""
import numpy as np
LAM, GAMMA, BETA_H, MIN_N, ALPHA, T_FULL = 0.1, 4.0, 3.0, 12, 0.75, 90.0

class InSessionHead:
    def __init__(self, cap=256):
        self.Z = []; self.P = []; self.G = np.zeros((cap, cap)); self.t = 0

    def step(self, z, P_pkg_balanced):
        """z: (d,) tsg feature of the current window; P_pkg_balanced: (3,) package posterior after its causal balancing.
        Returns (H (3,), exponent) -- the caller multiplies p_pkg by H**exponent and applies the deployed balancing."""
        t = self.t; z = np.asarray(z, np.float64)
        g = np.array([zz @ z for zz in self.Z]) if t else np.zeros(0)          # k(z_t, past), uncentred
        H = np.full(3, 1 / 3)
        if t >= MIN_N:
            Gp = self.G[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean()
            Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t; Kc = Kc / sc
            q = np.maximum(np.array(self.P), 1e-6) ** GAMMA; q /= q.sum(1, keepdims=True)
            for _ in range(8):
                q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
            A = np.linalg.solve(Kc + LAM * np.eye(t), q - q.mean(0))
            kq = (g - m0 - g.mean() + mm) / sc
            s = kq @ A; e = np.exp(BETA_H * (s - s.max())); H = e / e.sum()
        if t + 1 > len(self.G):
            G2 = np.zeros((2 * len(self.G),) * 2); G2[:t, :t] = self.G[:t, :t]; self.G = G2
        self.G[t, :t] = g; self.G[:t, t] = g; self.G[t, t] = z @ z
        self.Z.append(z); self.P.append(np.asarray(P_pkg_balanced, np.float64)); self.t += 1
        return H, ALPHA * min(1.0, t / T_FULL)

if __name__ == '__main__':
    import time
    from track2.insession_lib import *
    from track2 import insession_heads as ih
    ref = ref_per(); outs = {}; worst = 0.0; times = []
    Hb = ih.get('krr', dict(vw={'tsg': 1}, lam=LAM, gamma=GAMMA, beta_h=BETA_H, min_n=MIN_N, step=1, bl=0))
    for k in FOLDS:
        d = base(k); Z = views(k)['tsg']; H = np.full((len(Z), 3), 1 / 3); ex = np.zeros(len(Z))
        for idx in streams(k):
            head = InSessionHead()
            for i in idx:
                t0 = time.perf_counter(); H[i], ex[i] = head.step(Z[i], d['P_AB'][i]); times.append(time.perf_counter() - t0)
        worst = max(worst, float(np.abs(H - Hb[k][:, :3]).max()))
        outs[k] = mix(k, H, ex)
    print('max |streaming - batch| head difference: %.2e' % worst)
    per = per_fold(outs); print('streaming: easy %+.2f allLOSO %+.2f SCH %+.2f PK %+.2f' % tuple(proxies_from_per(per) - proxies_from_per(ref)))
    print('per-window head time: mean %.2f ms, p95 %.2f ms, max %.2f ms (single stream position up to %d)' % (1e3 * np.mean(times), 1e3 * np.quantile(times, .95), 1e3 * np.max(times), 199))
