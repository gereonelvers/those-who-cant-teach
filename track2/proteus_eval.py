"""PROTEUS (Track 2 release) model comparison on officially preprocessed windows.

Input: data/track2/official/proteus_windows.npz from track2/official_extract.py
(organizer neuralbench pipeline: 120 Hz, 0.1-75 Hz, notch, per-recording
RobustScaler, clamp 20; 4 s windows from cue + 1 s).

Splits, declared before fitting (cells = subject x session x context, context =
Graz/BH interface; score = mean over cells of 3-class balanced accuracy):

  S1 cross-session: P04 and P10. Fit sessions < k, score sessions >= k
     (k = 2 and k = 3). Optional: the other eight people's session 1 added.
  S2 within-session forward: every person, fit runs 1-4, score runs 5-6.
  S3 leave-one-person-out: fit nine people, score the tenth (unknown person).

Features are cached under data/track2/official/feats/.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/competition"))
sys.path.insert(0, str(ROOT))
from track2 import final_submission as fs  # noqa: E402

# PNPL_PROTEUS_UV=1 selects the neuroai 0.4.0 windows (microvolts, no scaler or
# clamp; the current warm-up and sealed preprocessing) and their feature cache.
UV = os.environ.get("PNPL_PROTEUS_UV") == "1"
DATA = ROOT / ("data/track2/official/proteus_windows_uv.npz" if UV else "data/track2/official/proteus_windows.npz")
FEATS = ROOT / ("data/track2/official/feats_uv" if UV else "data/track2/official/feats")
# PNPL_PROTEUS_XVAR=<name>: replace X by data/track2/official/X_<name>.npy (same
# windows, transformed input), with its own feature cache.
XVAR = os.environ.get("PNPL_PROTEUS_XVAR")
if XVAR:
    FEATS = ROOT / f"data/track2/official/feats_{XVAR}"
# PNPL_FEATS_DIR=<dir>: a separate feature cache (track2/reproduce.py loso rebuilds from scratch)
if os.environ.get("PNPL_FEATS_DIR"):
    FEATS = Path(os.environ["PNPL_FEATS_DIR"])


def load(path=DATA):
    d = np.load(path)
    meta = {k: d[k] for k in ("subject", "session", "task", "run", "start", "y")}
    meta["subject"] = np.array([s.split("/")[-1] for s in meta["subject"]])
    meta["run"] = meta["run"].astype(int)
    meta["context"] = np.array(["BH" if t.endswith("BH") else "Graz" for t in meta["task"]])
    meta["phase"] = np.array(["acq" if t.startswith("Acq") else "online" for t in meta["task"]])
    global CH_NAMES
    CH_NAMES = [str(c) for c in d["ch_names"]]
    if XVAR:
        return np.load(ROOT / f"data/track2/official/X_{XVAR}.npy", mmap_mode="r"), meta, CH_NAMES, float(d["sfreq"])
    return d["X"], meta, CH_NAMES, float(d["sfreq"])


# ---------------------------------------------------------------- features
def erp_features(X, sfreq, hi=6., step=6):
    """Low-pass slow potentials, decimated: (n, c * t/step)."""
    sos = butter(4, hi, fs=sfreq, btype="lowpass", output="sos")
    f = sosfiltfilt(sos, np.asarray(X, np.float64), axis=-1)[..., ::step]
    return f.reshape(len(X), -1)


def logpow_features(X, sfreq, bands=((1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45))):
    out = []
    for lo, hi in bands:
        f = sosfiltfilt(butter(4, (lo, hi), fs=sfreq, btype="bandpass", output="sos"),
                        np.asarray(X, np.float64), axis=-1)
        out.append(np.log(np.mean(f * f, axis=-1) + 1e-8))
    return np.concatenate(out, axis=1)


CH_NAMES = None


def laplacian_matrix(ch_names, k=4):
    """Each channel minus the mean of its k nearest neighbours (standard_1020)."""
    import mne
    pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    P = np.array([pos[c] for c in ch_names])
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    L = np.eye(len(ch_names))
    for i in range(len(ch_names)):
        nb = np.argsort(D[i])[1:k + 1]
        L[i, nb] = -1. / k
    return L


def tf_features(X, sfreq, bands=((4, 8), (8, 13), (13, 20), (20, 30)), seg=1.0):
    """Log band power per channel in consecutive `seg`-second segments."""
    X = np.asarray(X, np.float64)
    L = int(seg * sfreq)
    out = []
    for lo, hi in bands:
        f = sosfiltfilt(butter(4, (lo, hi), fs=sfreq, btype="bandpass", output="sos"), X, axis=-1)
        p = (f[..., :X.shape[-1] // L * L] ** 2).reshape(*f.shape[:-1], -1, L).mean(-1)
        out.append(np.log(p + 1e-8).reshape(len(X), -1))
    return np.concatenate(out, axis=1)


def coh_features(X, sfreq, bands=((8, 13), (13, 30))):
    """Imaginary coherence between all channel pairs per band (analytic signal)."""
    from scipy.signal import hilbert
    X = np.asarray(X, np.float64)
    c = X.shape[1]
    iu = np.triu_indices(c, 1)
    out = []
    for lo, hi in bands:
        a = hilbert(sosfiltfilt(butter(4, (lo, hi), fs=sfreq, btype="bandpass", output="sos"), X, axis=-1), axis=-1)
        S = np.einsum("nct,ndt->ncd", a, a.conj())
        d = np.sqrt(np.einsum("ncc->nc", S).real)
        icoh = S.imag / (d[:, :, None] * d[:, None, :] + 1e-12)
        out.append(icoh[:, iu[0], iu[1]])
    return np.concatenate(out, axis=1)


def features(X, sfreq, kind):
    FEATS.mkdir(parents=True, exist_ok=True)
    path = FEATS / f"{kind}.npy"
    if path.exists():
        return np.load(path)
    t0 = time.time()
    chunks = []
    crop = None
    if "@" in kind:
        kind, rng = kind.split("@")
        a, b = (float(v) for v in rng.split("-"))
        crop = slice(int(a * sfreq), int(b * sfreq))
        path = FEATS / f"{kind}@{rng}.npy"
        if path.exists():
            return np.load(path)
    base = kind
    if kind.endswith("_ea"):
        X = np.load(ROOT / ("data/track2/official/proteus_windows_ea_uv.npy" if UV
                            else "data/track2/official/proteus_windows_ea.npy"), mmap_mode="r")
        base = kind[:-3]
    if kind.endswith("_car") or kind.endswith("_lap"):
        base = kind[:-4]
    if kind.endswith("_lap"):
        Lap = laplacian_matrix(CH_NAMES)
    for i in range(0, len(X), 256):
        x = X[i:i + 256]
        if crop is not None:
            x = x[..., crop]
        if kind.endswith("_car"):
            x = x - x.mean(1, keepdims=True)
        elif kind.endswith("_lap"):
            x = np.einsum("ij,njt->nit", Lap, x)
        kind_ = kind
        kind = base
        if kind == "tf":
            chunks.append(tf_features(x, sfreq))
        elif kind == "coh":
            chunks.append(coh_features(x, sfreq))
        elif kind == "len":
            chunks.append(fs.le_features(x, sfreq, bands=tuple((f, f + 2.) for f in range(4, 30, 2))))
        elif kind == "le":
            chunks.append(fs.le_features(x, sfreq))
        elif kind == "covs":
            chunks.append(fs.band_covs(x, sfreq))
        elif kind == "erp":
            chunks.append(erp_features(x, sfreq))
        elif kind == "erp3":
            chunks.append(erp_features(x, sfreq, hi=3., step=12))
        elif kind == "erp10":
            chunks.append(erp_features(x, sfreq, hi=10., step=4))
        elif kind == "pow":
            chunks.append(logpow_features(x, sfreq))
        else:
            raise ValueError(kind)
        kind = kind_
    F = np.concatenate(chunks).astype(np.float32)
    np.save(path, F)
    print(f"[feat] {kind} {F.shape} {time.time() - t0:.0f}s", flush=True)
    return F


def riemann_mean(C):
    from pyriemann.utils.mean import mean_riemann
    return np.stack([mean_riemann(C[:, b], maxiter=50) for b in range(C.shape[1])])


def ts_project(covs, ref):
    isq = fs.spd_fn(ref, lambda w: 1. / np.sqrt(w))
    return fs.ts_features(covs, isq)


# ---------------------------------------------------------------- scoring
def cell_score(meta, m, pred):
    keys = np.array([f"{s}|{e}|{c}" for s, e, c in
                     zip(meta["subject"][m], meta["session"][m], meta["context"][m])])
    y = meta["y"][m]
    cells = {k: balanced_accuracy_score(y[keys == k], pred[keys == k]) for k in np.unique(keys)}
    return float(np.mean(list(cells.values()))), cells


def lr(Ftr, ytr, C):
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(Ftr), ytr)
    return lambda F: clf.predict_proba(sc.transform(F))


# ---------------------------------------------------------------- models
def make_feats(F, covs, tr, te, kind, meta, recenter):
    """Return train/test feature matrices for model `kind`.

    recenter: None | "subject" | "subject_session" -- per-group Riemannian /
    Euclidean re-centring using that group's own (unlabelled) windows. For the
    test group this uses all test windows of the group (non-causal upper bound;
    the causal version is checked separately)."""
    if kind == "ts":
        groups = _groups(meta, recenter)
        out = np.zeros((len(covs), covs.shape[1] * covs.shape[2] * (covs.shape[2] + 1) // 2), np.float32)
        if groups is None:
            ref = riemann_mean(covs[tr])
            idx = tr | te
            out[idx] = ts_project(covs[idx], ref)
        else:
            for g in np.unique(groups[tr | te]):
                m = (groups == g) & (tr | te)
                out[m] = ts_project(covs[m], riemann_mean(covs[m]))
        return out[tr], out[te]
    X = F
    if recenter is not None:
        groups = _groups(meta, recenter)
        X = X.copy()
        for g in np.unique(groups[tr | te]):
            m = (groups == g) & (tr | te)
            X[m] -= X[m].mean(0)
    return X[tr], X[te]


def _groups(meta, recenter):
    if recenter is None:
        return None
    if recenter == "subject":
        return meta["subject"]
    if recenter == "subject_session":
        return np.char.add(np.char.add(meta["subject"], "|"), meta["session"])
    if recenter == "run":
        return np.array([f"{a}|{b}|{c}" for a, b, c in zip(meta["subject"], meta["session"], meta["run"])])
    raise ValueError(recenter)


def evaluate(F_all, meta, tr, te, kinds, C, recenter, per_subject):
    """Fit LR(s) on tr, average probabilities over feature kinds, score te."""
    P = 0.
    for kind in kinds:
        F = F_all.get(kind)
        Ftr, Fte = make_feats(F, F_all["covs"], tr, te, kind, meta, recenter)
        if per_subject:
            p = np.zeros((te.sum(), 3))
            subs_te = meta["subject"][te]
            for s in np.unique(subs_te):
                mtr = meta["subject"][tr] == s
                p[subs_te == s] = lr(Ftr[mtr], meta["y"][tr][mtr], C)(Fte[subs_te == s])
        else:
            p = lr(Ftr, meta["y"][tr], C)(Fte)
        P = P + p
    pred = np.argmax(P, 1)
    return cell_score(meta, te, pred)


def splits(meta, which):
    s, ses, run = meta["subject"], meta["session"].astype(int), meta["run"]
    if which == "S1k2":
        test = np.isin(s, ["P04", "P10"]) & (ses >= 2)
        return [("S1k2", ~test & np.isin(s, ["P04", "P10"]), test),
                ("S1k2+pool", ~test, test)]
    if which == "S1k3":
        test = np.isin(s, ["P04", "P10"]) & (ses == 3)
        return [("S1k3", ~test & np.isin(s, ["P04", "P10"]), test),
                ("S1k3+pool", ~test, test)]
    if which == "S2":
        return [("S2", run <= 4, run >= 5)]
    if which == "S3":
        out = []
        for h in np.unique(s):
            out.append((f"S3-{h}", (s != h), (s == h) & (ses == 1)))
        return out
    raise ValueError(which)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="S1k2,S1k3,S2")
    ap.add_argument("--models", default="le,ts,erp,pow,le+erp,ts+erp,le+ts+erp")
    ap.add_argument("--C", default="0.01,0.1")
    ap.add_argument("--recenter", default="none,subject_session")
    ap.add_argument("--per-subject", default="1,0")
    ap.add_argument("--out", default=str(ROOT / "reports/track2/proteus-eval-v1.json"))
    args = ap.parse_args()

    X, meta, ch, sfreq = load()
    F_all = {k: features(X, sfreq, k) for k in ("le", "covs", "erp", "pow")}
    F_all["covs"] = F_all["covs"].astype(np.float64)
    results = []
    for sp in args.splits.split(","):
        for name, tr, te in splits(meta, sp):
            for per_subject in [bool(int(v)) for v in args.per_subject.split(",")]:
                if per_subject and name.startswith("S3"):
                    continue
                for rc in args.recenter.split(","):
                    rc = None if rc == "none" else rc
                    for model in args.models.split(","):
                        for C in [float(c) for c in args.C.split(",")]:
                            t0 = time.time()
                            score, cells = evaluate(F_all, meta, tr, te, model.split("+"), C, rc, per_subject)
                            r = dict(split=name, model=model, C=C, recenter=rc or "none",
                                     per_subject=per_subject, score=score, cells=cells)
                            results.append(r)
                            print(f"{name:12s} {model:12s} C={C:<5} rc={r['recenter']:16s} "
                                  f"ps={int(per_subject)} {100 * score:5.1f}  ({time.time() - t0:.0f}s)", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
