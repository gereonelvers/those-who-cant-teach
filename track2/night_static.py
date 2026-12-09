"""Standalone night pipeline: cross-person linear read-outs of the classical views (track2/night_feats.py), one per view
and held-out person, on features standardised inside every session. Also stores the training people's mean
within-session variance of every feature (prior for the causal standardisation of a new stream's first windows).

  .venv/bin/python -m track2.night_static        -> .cache/track2/night/static.npz
"""
import warnings

import numpy as np

SPLITS = {      # recognised folds: held-out (person, session) pairs (track2/night_core.SPLITS)
    "S1k2": [("P04", "2"), ("P04", "3"), ("P10", "2"), ("P10", "3")], "S1k3": [("P04", "3"), ("P10", "3")],
    "K3-s2": [("P04", "1"), ("P04", "3"), ("P10", "1"), ("P10", "3")], "K3-s3": [("P04", "1"), ("P04", "2"), ("P10", "1"), ("P10", "2")],
    "K3-s13": [("P04", "2"), ("P10", "2")]}
FOLDS = [f"P{i:02d}" for i in range(1, 11)] + list(SPLITS)
C_REG = dict(bp=0.01, dc=0.03, bpt=0.003, psd=0.003, slow=0.0003, ts=0.0003)


def main():
    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings("ignore")
    d = np.load("data/track2/official/proteus_windows_uv.npz")
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    sid = np.array([a + "|" + b for a, b in zip(subj, d["session"].astype(str))])
    y = d["y"]
    F = dict(np.load(".cache/track2/night/views.npz"))
    out = {}
    for k, C in C_REG.items():
        Z = F[k].astype(np.float64).copy()
        Zc = Z.copy()
        V = np.zeros_like(Z)
        Mu = np.zeros_like(Z)
        for s in np.unique(sid):
            m = sid == s
            V[m] = Z[m].var(0)
            Mu[m] = Z[m].mean(0)
            Zc[m] = Z[m] - Z[m].mean(0)
            Z[m] = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-6)
        for p in FOLDS:
            te = np.isin(sid, [f"{a}|{b}" for a, b in SPLITS[p]]) if p in SPLITS else subj == p
            lr = LogisticRegression(C=C, max_iter=500).fit(Z[~te], y[~te])
            out[f"{k}/{p}/W"] = lr.coef_.astype(np.float32)
            out[f"{k}/{p}/b"] = lr.intercept_.astype(np.float32)
            out[f"{k}/{p}/var"] = V[~te].mean(0).astype(np.float32)
            out[f"{k}/{p}/mean"] = Mu[~te].mean(0).astype(np.float32)
            # second read-out: features centred inside the session, scaled by ONE scale for everybody (the training
            # people's mean within-session standard deviation); better than per-session scaling (bp 54.4 -> 56.7)
            sd = np.sqrt(V[~te].mean(0)) + 1e-6
            lr2 = LogisticRegression(C=C, max_iter=500).fit(Zc[~te] / sd, y[~te])
            out[f"{k}_1/{p}/W"] = lr2.coef_.astype(np.float32)
            out[f"{k}_1/{p}/b"] = lr2.intercept_.astype(np.float32)
            out[f"{k}_1/{p}/var"] = V[~te].mean(0).astype(np.float32)
            out[f"{k}_1/{p}/mean"] = Mu[~te].mean(0).astype(np.float32)
            print(k, p, "held-out accuracy: per-session scale %.1f, one scale %.1f" % (100 * np.mean(lr.predict(Z[te]) == y[te]),
                                                                                    100 * np.mean(lr2.predict(Zc[te] / sd) == y[te])), flush=True)
    # Population prior for the in-session read-outs: where in a view class information tends to sit, whatever the class.
    # bp, bpt: half identity, half the (trace-normalised) second moment of the training people's own in-session ridge
    # weights; psd: per-feature relevance (mean within-session F statistic). Stored as the map M with Z -> Z M.
    lam = dict(bp=0.3, bpt=1.0)
    for k in ("bp", "bpt", "psd"):
        Z = F[k].astype(np.float64).copy()
        for s in np.unique(sid):
            m = sid == s
            Z[m] = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-6)
        d = Z.shape[1]
        Ws, Fs = {}, {}
        for s in np.unique(sid):
            m = sid == s
            Zs = Z[m]
            mu = np.stack([Zs[y[m] == c].mean(0) for c in range(3)])
            nb = np.array([(y[m] == c).sum() for c in range(3)])
            ssw = sum(((Zs[y[m] == c] - mu[c]) ** 2).sum(0) for c in range(3)) / (m.sum() - 3)
            Fs[s] = (nb[:, None] * mu ** 2).sum(0) / 2 / ssw
            if k in lam:
                K = Zs @ Zs.T
                A = np.linalg.solve(K + lam[k] * np.trace(K) / m.sum() * np.eye(m.sum()), np.eye(3)[y[m]] - 1 / 3)
                W = (Zs.T @ A).T
                W = W - W.mean(0)
                Ws[s] = W / np.linalg.norm(W)
        for p in np.unique(subj):
            trs = [s for s in np.unique(sid) if not s.startswith(p)]
            if k in lam:
                Wall = np.concatenate([Ws[s] for s in trs])
                C = Wall.T @ Wall
                Sg = 0.5 * C / np.trace(C) * d + 0.5 * np.eye(d)
                ev, U = np.linalg.eigh(Sg)
                out[f"{k}/{p}/M"] = ((U * np.sqrt(ev)) @ U.T).astype(np.float32)
            else:
                Fm = np.mean([Fs[s] for s in trs], 0)
                out[f"{k}/{p}/Mdiag"] = np.sqrt(Fm / Fm.mean()).astype(np.float32)
    np.savez(".cache/track2/night/static.npz", **out)


if __name__ == "__main__":
    main()
