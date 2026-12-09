"""Window-mean model of the package (configuration key "wm"; reports/track2/v30-slow.md): the fit, free of the study's libraries.

The model: the mean of every channel over the 4-second window (the frontal channels left out), whitened with the teacher's causal whitening
of the stream (PopBranch.step_raw: inverse square root of the running mean covariance, prior = mean covariance of the training windows,
k0 pseudo-windows), standardised, a 3 x C linear read-out (shrinkage LDA, Ledoit-Wolf), softmax.

    fit(X, subject, session, run, start, y, rows, prior=None, k0=2.0, drop=None) -> dict(prior, k0, drop, mu, sd, A, b)
    frontal(ch_names) -> indices of the channels left out (10-10 names starting Fp, AF or F followed by a digit or z)

The lines are those of track2/v30_slow_lib.py (wm_fit, wm_features, whiteners, train_prior, groups), the code that made
artifacts/track2/v30-wm-all.npz; tests/test_track2_v30.py checks the two against each other.  Deterministic on CPU."""
import numpy as np


def inv_sqrt(R, eps=1e-3):
    R = R + eps * np.trace(R) / len(R) * np.eye(len(R)); w, V = np.linalg.eigh(R); return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


def frontal(ch):
    pre = lambda c: ''.join(x for x in c if not x.isdigit() and x != 'z').upper()
    return [i for i, c in enumerate(ch) if pre(str(c)) in ('FP', 'AF', 'F')]


def train_prior(X, rows):
    """mean covariance of the windows `rows` (each window's channel means removed): the teacher's alignment prior for those training rows"""
    Xd = X[rows].astype(np.float64); Xd = Xd - Xd.mean(-1, keepdims=True); return np.einsum('nit,njt->ij', Xd, Xd) / (len(rows) * Xd.shape[-1])


def whiteners(Xr, prior, k0):
    S = k0 * prior; n = k0; W = np.empty((len(Xr), Xr.shape[1], Xr.shape[1]))
    for i, x in enumerate(np.asarray(Xr, np.float64)):
        xd = x - x.mean(-1, keepdims=True); S = S + xd @ xd.T / xd.shape[-1]; n += 1; W[i] = inv_sqrt(S / n)
    return W


def features(Xr, prior, k0=2.0, drop=None):
    """raw windows (n, C, T) of one stream in the delivered order -> whitened window means (n, C)"""
    Xr = np.asarray(Xr, np.float64); W = whiteners(Xr, prior, k0); m = Xr.mean(-1)
    if drop is not None: m = m.copy(); m[:, drop] = 0.0
    return np.einsum('nij,nj->ni', W, m)


def fit(X, subject, session, run, start, y, rows, prior=None, k0=2.0, drop=None):
    """fitted on the windows `rows` (ascending indices), every session in recording order (run, then start)"""
    from sklearn.covariance import ledoit_wolf
    rows = np.asarray(rows); run = np.asarray(run).astype(int); prior = train_prior(X, rows) if prior is None else np.asarray(prior, np.float64)
    key = np.array([f"{s}|{e}" for s, e in zip(np.asarray(subject)[rows], np.asarray(session)[rows])]); F = []; yy = []
    for k in np.unique(key):
        r = rows[key == k]; r = r[np.lexsort((np.asarray(start)[r], run[r]))]; F.append(features(X[r], prior, k0, drop)); yy.append(np.asarray(y)[r])
    F = np.concatenate(F); yy = np.concatenate(yy); K = int(yy.max()) + 1; mu, sd = F.mean(0), F.std(0) + 1e-9; Z = (F - mu) / sd; cm = np.stack([Z[yy == c].mean(0) for c in range(K)])
    S = ledoit_wolf(Z - cm[yy], assume_centered=True)[0]; A = cm @ np.linalg.inv(S)
    return dict(prior=prior, k0=float(k0), drop=np.asarray([] if drop is None else drop, np.int64), mu=mu, sd=sd, A=A, b=-0.5 * np.einsum('cd,cd->c', A, cm), n_windows=int(len(rows)))
