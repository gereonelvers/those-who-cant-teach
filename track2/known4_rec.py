"""Recognition at its root: a session-shift-aware Gaussian recogniser on running stream means (reference
implementation; numpy).

Model, in a low-dimensional projection of a feature family:  window = person mean + session offset + block (run)
offset + noise.  What a single released session cannot tell apart - the person and the state of that session - is
separated by a model of how much a later session moves: the session offset is taken to live in the directions in which
the RUNS of one session differ (estimable from every training session) and to be `kappa` times larger.  A stream is
summarised by the mean of its delivered windows; after n windows its distance to person p is

    d2_p(n) = (mean_n - mu_p)' C_n^-1 (mean_n - mu_p),   C_n = (kappa + 1 / min(n, B)) S_drift + S_within / n

  name        arg-min over the gallery people
  margin      posterior of the best person among the gallery people, softmax(-d2 / 2)
  typicality  d2_best / k: about 1 for a returning person if kappa is right; a newcomer, a flat or a foreign stream is
              far from EVERY gallery mean in these units, whatever the posterior among the gallery people says
A stream counts as recognised when margin >= g0 and typicality <= t_max.

fit():  standardise with the gallery windows, PCA to k dimensions, pooled within-block covariance S_within, covariance of
block means around their session mean S_drift (bias-corrected), joint diagonalisation (so C_n is diagonal for every n).
"""

import numpy as np


class GaussRec:
    def __init__(self, k=100, kappa=3.0, shrink=0.1, B=6):
        self.k, self.kappa, self.shrink, self.B = k, kappa, shrink, B

    def fit(self, F, person, session, block):
        """F (N, d) gallery windows; person, session, block: labels per window (block = run within the session)."""
        F = np.asarray(F, np.float64)
        self.mu, sd = F.mean(0), F.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        Z = (F - self.mu) / self.sd
        k = min(self.k, len(Z) - 1, Z.shape[1])
        # PCA through the Gram matrix when d > N
        if Z.shape[1] > len(Z):
            w, U = np.linalg.eigh(Z @ Z.T)
            V = (Z.T @ U[:, -k:]) / np.sqrt(np.maximum(w[-k:], 1e-12))
        else:
            w, V = np.linalg.eigh(Z.T @ Z)
            V = V[:, -k:]
        P = Z @ V
        ses = np.array([f"{a}|{b}" for a, b in zip(person, session)])
        blk = np.array([f"{a}|{b}" for a, b in zip(ses, block)])
        R = np.empty_like(P)
        bm, bs, bn = [], [], []
        for b in np.unique(blk):
            q = blk == b
            m = P[q].mean(0)
            R[q] = P[q] - m
            bm.append(m)
            bs.append(ses[q][0])
            bn.append(q.sum())
        bm, bs, bn = np.array(bm), np.array(bs), np.array(bn)
        Sw = R.T @ R / max(len(P) - len(bm), 1)
        D, nd = 0.0, 0
        for s in np.unique(bs):
            q = bs == s
            if q.sum() < 2:
                continue
            dm = bm[q] - bm[q].mean(0)
            D = D + dm.T @ dm
            nd += q.sum() - 1
        Sd = D / max(nd, 1) - Sw / np.mean(bn)            # block means carry within-block noise of their own
        Sw = (1 - self.shrink) * Sw + self.shrink * np.trace(Sw) / k * np.eye(k)
        lw, Uw = np.linalg.eigh(Sw)
        Wh = Uw / np.sqrt(lw)                              # columns: whitening directions of S_within
        lam, U = np.linalg.eigh(Wh.T @ Sd @ Wh)
        self.lam = np.maximum(lam, 0.0)
        self.T = V @ Wh @ U                                # standardised features -> coordinates with S_within = I, S_drift = diag(lam)
        Y = Z @ self.T
        self.people = sorted(set(person.tolist()))
        M = []
        for p in self.people:
            q = person == p
            M.append(np.mean([Y[q & (session == s)].mean(0) for s in np.unique(session[q])], 0))
        self.M = np.array(M)
        # scale for the open-set statistic: squared distance of a gallery person to the nearest OTHER gallery person (median)
        D = ((self.M[:, None] - self.M[None]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        self.R = float(np.median(D.min(1)))
        return self

    def project(self, F):
        return ((np.asarray(F, np.float64) - self.mu) / self.sd) @ self.T

    def scores(self, ybar, n, kappa=None):
        """d2 (S,) of a stream mean after n windows (in projected coordinates)."""
        c = ((self.kappa if kappa is None else kappa) + 1.0 / min(n, self.B)) * self.lam + 1.0 / n
        d = ybar[None] - self.M
        return (d * d / c).sum(1)

    def stream_nn(self, Y, noise="own"):
        """Plain nearest gallery mean in the within-whitened coordinates (no drift model), per delivered window:
        top; ratio = (|mean_n - mu_best|^2 - noise_n) / R, the squared distance to the best person in units of the
        gallery's own nearest-neighbour distance (about 1 for someone who is not in the gallery, well below 1 for a
        returning person); gap = d2_second / d2_best.
        noise "own": the stream's own dispersion, s_n^2 / n with s_n^2 the unbiased variance (trace) of the delivered
        windows around their mean (0 for the first window, so one window alone never recognises anybody);
        "pooled": k / n, the gallery's within-block variance."""
        n, k = Y.shape
        cs = np.cumsum(Y, 0) / np.arange(1, n + 1)[:, None]
        ss = np.cumsum((Y * Y).sum(1))
        top, ratio, gap = np.empty(n, int), np.empty(n), np.empty(n)
        for i in range(n):
            m = i + 1.0
            if noise == "own":
                corr = (ss[i] / m - (cs[i] * cs[i]).sum()) * m / (m - 1.0) / m if i else 0.0
            else:
                corr = k / m
            d2 = np.maximum(((cs[i][None] - self.M) ** 2).sum(1) - corr, 1e-9)
            o = np.argsort(d2)
            top[i], ratio[i], gap[i] = o[0], d2[o[0]] / self.R, d2[o[1]] / d2[o[0]]
        return dict(top=top, ratio=ratio, gap=gap)

    def stream(self, Y, kappa=None):
        """Y (n, k) projected windows in delivered order -> per window: top (index into people), margin, typicality."""
        n = len(Y)
        cs = np.cumsum(Y, 0) / np.arange(1, n + 1)[:, None]
        top, mar, typ = np.empty(n, int), np.empty(n), np.empty(n)
        for i in range(n):
            d2 = self.scores(cs[i], i + 1, kappa)
            j = int(d2.argmin())
            e = np.exp(-0.5 * (d2 - d2[j]))
            top[i], mar[i], typ[i] = j, 1.0 / e.sum(), d2[j] / len(self.lam)
        return dict(top=top, margin=mar, typ=typ)
