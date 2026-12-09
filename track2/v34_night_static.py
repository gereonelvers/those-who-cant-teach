"""gated-v34: the night pipeline's two cross-person linear read-outs (window mean `dc`, band power in four 1-s segments
`bpt_1`) fitted on a given set of training people, exactly as track2/night_static.main fits them (same features
.cache/track2/night/views.npz = pnpl-track2-night:/cache/views.npz, same standardisation, same LogisticRegression);
only the two read-outs the port form M1 uses. Fold "ALL" = all ten released people (the shipped arrays).

  .venv/bin/python -m track2.v34_night_static --folds ALL,P02 --out .cache/track2/v34/static_v34.npz
  .venv/bin/python -m track2.v34_night_static --check P01,P02,...     # equal to .cache/track2/night/static.npz, bit for bit
"""
import argparse
import warnings

import numpy as np

from track2.night_static import C_REG, SPLITS

VIEWS = ".cache/track2/night/views.npz"
REF = ".cache/track2/night/static.npz"


def fit(folds, views=VIEWS, data="data/track2/official/proteus_windows_uv.npz"):
    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings("ignore")
    d = np.load(data)
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    sid = np.array([a + "|" + b for a, b in zip(subj, d["session"].astype(str))])
    y = d["y"]
    with np.load(views) as Fz:
        F = {k: Fz[k] for k in ("dc", "bpt")}
    out = {}
    for k in ("dc", "bpt"):
        C = C_REG[k]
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
        for p in folds:
            te = np.isin(sid, [f"{a}|{b}" for a, b in SPLITS[p]]) if p in SPLITS else subj == p     # "ALL": nobody held out
            if k == "dc":
                lr = LogisticRegression(C=C, max_iter=500).fit(Z[~te], y[~te])
                out[f"{k}/{p}/W"] = lr.coef_.astype(np.float32)
                out[f"{k}/{p}/b"] = lr.intercept_.astype(np.float32)
                out[f"{k}/{p}/var"] = V[~te].mean(0).astype(np.float32)
                out[f"{k}/{p}/mean"] = Mu[~te].mean(0).astype(np.float32)
            else:
                sd = np.sqrt(V[~te].mean(0)) + 1e-6
                lr2 = LogisticRegression(C=C, max_iter=500).fit(Zc[~te] / sd, y[~te])
                out[f"{k}_1/{p}/W"] = lr2.coef_.astype(np.float32)
                out[f"{k}_1/{p}/b"] = lr2.intercept_.astype(np.float32)
                out[f"{k}_1/{p}/var"] = V[~te].mean(0).astype(np.float32)
                out[f"{k}_1/{p}/mean"] = Mu[~te].mean(0).astype(np.float32)
            print(k, p, "training windows", int((~te).sum()), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="ALL")
    ap.add_argument("--out", default="")
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    if a.check:
        folds = a.check.split(",")
        out = fit(folds)
        with np.load(REF) as R:
            bad = [k for k in out if not (k in R.files and R[k].dtype == out[k].dtype and np.array_equal(R[k], out[k]))]
        print("entries", len(out), "not bit-identical to", REF, ":", bad)
        raise SystemExit(1 if bad else 0)
    out = fit(a.folds.split(","))
    if a.out:
        np.savez(a.out, **out)
        print("wrote", a.out, sorted(out))


if __name__ == "__main__":
    main()
