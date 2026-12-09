"""Run-identity study, library (no torch): engineered window features, delivery orders, intrinsic measures.

One stream = one person x session (about 189 windows, six runs).  Question: which EARLIER windows of the stream come from the same run as the
current one?  `intrinsic` measures, for a distance between windows and a delivered order, the share of same-run / same-interface / same-run-type
windows among the K nearest EARLIER windows, by position in the stream (the causal quantity the in-session learner can use).
  feats(X)                engineered per-window features from the raw microvolt window (41, 480): no re-referencing, no alignment
  orders(rows_by_session) the delivered orders of the round-11 recordings (.cache/track2/r11/dump), so every measure uses the very same passes
  intrinsic(D, lab, K)    share of same-label windows among the K nearest earlier windows, per position"""
import numpy as np
SF = 120.0
EDGES = np.array([0.25, 1, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 35, 40, 45, 48, 52, 56, 60.001])      # 18 bands; the 50 Hz notch sits in 48-52
PBINS = [(0, 12), (12, 30), (30, 60), (60, 90), (90, 130), (130, 400)]

def feats(X, chunk=512):
    """X (n, 41, 480) uV -> dict of per-window feature blocks (float32):
       lp  (n, 41, 18) log band power per channel (Hann periodogram)      dc  (n, 41, 2) mean and linear slope per channel (uV, uV over the window)
       td  (n, 41, 4)  log sd, log line length / sd (frequency proxy), log kurtosis proxy, log sd of the second difference
       hc  (n, 41, 41) correlation matrix of the 35-58 Hz signal (FFT mask), z-transformed off-diagonals; diagonal = log power"""
    n = len(X); out = dict(lp=[], dc=[], td=[], hc=[]); f = np.fft.rfftfreq(480, 1 / SF); win = np.hanning(480); tt = np.linspace(-0.5, 0.5, 480)
    bi = [np.where((f >= a) & (f < b))[0] for a, b in zip(EDGES[:-1], EDGES[1:])]; hm = (f >= 35) & (f <= 58)
    for i in range(0, n, chunk):
        x = np.asarray(X[i:i + chunk], np.float64); m = x.mean(-1, keepdims=True); sl = (x * tt).sum(-1, keepdims=True) / (tt ** 2).sum(); xc = x - m
        F = np.fft.rfft(xc * win, axis=-1); P = np.abs(F) ** 2
        out['lp'].append(np.stack([np.log(P[..., b].mean(-1) + 1e-6) for b in bi], -1)); out['dc'].append(np.concatenate([m, sl], -1))
        sd = xc.std(-1) + 1e-6; d1 = np.diff(xc, axis=-1); d2 = np.diff(d1, axis=-1)
        out['td'].append(np.stack([np.log(sd), np.log(np.abs(d1).mean(-1) / sd + 1e-9), np.log((xc ** 4).mean(-1) / sd ** 4), np.log(d2.std(-1) + 1e-6)], -1))
        Fh = np.fft.rfft(xc, axis=-1) * hm; C = np.einsum('ncf,ndf->ncd', Fh, Fh.conj()).real; dg = np.sqrt(np.einsum('ncc->nc', C)) + 1e-9; R = C / dg[:, :, None] / dg[:, None, :]
        Z = np.arctanh(np.clip(R, -0.999, 0.999)); ii = np.arange(41); Z[:, ii, ii] = np.log(dg); out['hc'].append(Z)
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}

def flat(F, keys=('lp', 'dc', 'td', 'hc')):
    """feature dict -> (n, d) matrix (hc: upper triangle incl. diagonal)."""
    iu = np.triu_indices(41); parts = []
    for k in keys: parts.append(F[k][:, iu[0], iu[1]] if k == 'hc' else F[k].reshape(len(F[k]), -1))
    return np.concatenate(parts, 1)

def sqdist(E):
    g = E @ E.T; d = np.diag(g); return np.maximum(d[:, None] + d[None] - 2 * g, 0.0)

def intrinsic(D, labs, K=10):
    """D (n, n) distances in DELIVERED order; labs {name: (n,) labels in delivered order}.  For every position t >= 1: among the min(K, t) nearest
    earlier windows, the share with the same label.  Returns {name: (n,) share (nan at t = 0)} plus 'ideal_<name>': the share an oracle that
    ranks the same-label earlier windows first would reach (few earlier windows of the run exist early in the stream)."""
    n = len(D); out = {k: np.full(n, np.nan) for k in labs}; out.update({'ideal_' + k: np.full(n, np.nan) for k in labs})
    for t in range(1, n):
        k = min(K, t); nb = np.argpartition(D[t, :t], k - 1)[:k] if t > k else np.arange(t)
        for nm, l in labs.items(): out[nm][t] = (l[nb] == l[t]).mean(); out['ideal_' + nm][t] = min((l[:t] == l[t]).sum(), k) / k
    return out

def by_pos(v, bins=PBINS):
    return [float(np.nanmean(v[a:b])) if np.isfinite(v[a:b]).any() else float('nan') for a, b in bins]

def run_labels(M, rows):
    """labels of the rows of one stream: run, interface (Graz / BH), run type (acquisition / online), task (the four combinations)."""
    task = np.asarray(M['task'][rows]).astype(str)
    return dict(run=np.asarray(M['run'][rows]).astype(int), iface=np.array([t.endswith('BH') for t in task]).astype(int), rtype=np.array([t.startswith('Acq') for t in task]).astype(int),
                task=np.unique(task, return_inverse=True)[1])
