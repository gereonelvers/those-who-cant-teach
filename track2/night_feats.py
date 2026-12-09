"""Standalone night pipeline: classical per-window views for the in-stream learner (no fitting, each window on its own).

  bp    log band power, 6 bands x 41 channels (common average reference)
  dc    window mean of every channel (common average reference)
  slow  < 4 Hz waveform, window mean removed, 8 samples per second
  bpt   log band power in four 1-s segments, 3 bands x 41 channels
  psd   log Welch spectrum, 2 to 45 Hz in 2-Hz bins x 41 channels
  state log-covariance of the 38-58 Hz band, a recording-state view (which run a window comes from; no class information)
  hf    log power above 45 Hz, 41 channels: a recording-state view that carries almost no class information
  ts    tangent-space vector of the 8-13, 13-20 and 20-30 Hz covariances at the identity (no session reference)

  .venv/bin/python -m track2.night_feats        -> .cache/track2/night/views.npz
"""
import os

import numpy as np
import scipy.signal as ss

BANDS = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]


def views(X, extras=True, only=None):
    """extras=False skips the per-half and per-second copies (not used by the final pipeline); only = set of view names
    to compute (None = all), for the streaming reference where every millisecond counts."""
    X = np.asarray(X, np.float64)
    n, C, T = X.shape
    F = {}
    lv, covs = [], []
    for lo, hi in BANDS:
        sos = ss.butter(4, [lo, hi], btype="band", fs=120, output="sos")
        Xf = ss.sosfiltfilt(sos, X, axis=-1)[:, :, 30:-30]
        Xf = Xf - Xf.mean(1, keepdims=True)
        lv.append(np.log(Xf.var(-1)))
        if (lo, hi) in ((8, 13), (13, 20), (20, 30)):
            covs.append(np.einsum("nct,ndt->ncd", Xf, Xf) / Xf.shape[-1])
    F["bp"] = np.stack(lv, 1).reshape(n, -1)
    Xc = X - X.mean(1, keepdims=True)
    F["dc"] = Xc.mean(-1)
    sos = ss.butter(4, 4, btype="low", fs=120, output="sos")
    Xl = ss.sosfiltfilt(sos, Xc, axis=-1)[:, :, 7::15]
    F["slow"] = (Xl - Xl.mean(-1, keepdims=True)).reshape(n, -1)
    tc = []
    for lo, hi in ((4, 8), (8, 13), (13, 30)):
        sos = ss.butter(4, [lo, hi], btype="band", fs=120, output="sos")
        Xf = ss.sosfiltfilt(sos, Xc, axis=-1)
        tc.append(np.log((Xf ** 2).reshape(n, C, 4, 120).mean(-1)))
    F["bpt"] = np.concatenate(tc, 1).reshape(n, -1)
    _, P = ss.welch(Xc, fs=120, nperseg=120, noverlap=60, axis=-1)
    F["psd"] = np.log(P[:, :, 2:46].reshape(n, C, 22, 2).mean(-1)).reshape(n, -1)
    sos = ss.butter(4, 45, btype="high", fs=120, output="sos")
    F["hf"] = np.log(ss.sosfiltfilt(sos, Xc, axis=-1).var(-1))
    iu = np.triu_indices(C, 1)
    ts = []
    for Cv in covs:                                   # correlation matrix -> matrix log, off-diagonal part
        d = np.sqrt(np.einsum("nii->ni", Cv))
        Rm = Cv / d[:, :, None] / d[:, None, :] + 1e-3 * np.eye(C)
        w, V = np.linalg.eigh(Rm)
        L = (V * np.log(w)[:, None, :]) @ V.transpose(0, 2, 1)
        ts.append(L[:, iu[0], iu[1]])
    F["ts"] = np.concatenate(ts, 1)
    # recording-state view: log-covariance of the 38-58 Hz band (no re-referencing). Nearest neighbours in it come from
    # the same run in 90% of cases and from the same class at chance level (35%); used to group windows by run.
    Xh = ss.sosfiltfilt(ss.butter(4, [38, 58], btype="band", fs=120, output="sos"), X, axis=-1)
    Ch = np.einsum("nct,ndt->ncd", Xh, Xh) / T
    Ch = Ch + 1e-6 * np.trace(Ch, axis1=1, axis2=2).mean() * np.eye(C)
    wh, Uh = np.linalg.eigh(Ch)
    Lh = (Uh * np.log(np.maximum(wh, 1e-12))[:, None, :]) @ Uh.transpose(0, 2, 1)
    iuh = np.triu_indices(C)
    F["state"] = Lh[:, iuh[0], iuh[1]] * np.where(iuh[0] == iuh[1], 1.0, np.sqrt(2))
    if not extras:
        return {k: v.astype(np.float32) for k, v in F.items() if only is None or k in only}
    # the same views on each half of the window (suffix _a: first 2 s, _b: last 2 s), for the cross-half learner
    lva, lvb = [], []
    for lo, hi in BANDS:
        sos = ss.butter(4, [lo, hi], btype="band", fs=120, output="sos")
        Xf = ss.sosfiltfilt(sos, X, axis=-1)
        Xf = Xf - Xf.mean(1, keepdims=True)
        lva.append(np.log(Xf[:, :, 30:240].var(-1)))
        lvb.append(np.log(Xf[:, :, 240:450].var(-1)))
    F["bp_a"], F["bp_b"] = np.stack(lva, 1).reshape(n, -1), np.stack(lvb, 1).reshape(n, -1)
    bt = F["bpt"].reshape(n, 3, C, 4)
    F["bpt_a"], F["bpt_b"] = bt[..., :2].reshape(n, -1), bt[..., 2:].reshape(n, -1)
    F["dc_a"], F["dc_b"] = Xc[:, :, :240].mean(-1), Xc[:, :, 240:].mean(-1)
    Xl = ss.sosfiltfilt(ss.butter(4, 4, btype="low", fs=120, output="sos"), Xc, axis=-1)[:, :, 7::15]
    for hn, sl in (("a", slice(0, 16)), ("b", slice(16, 32))):
        F["slow_" + hn] = (Xl[:, :, sl] - Xl[:, :, sl].mean(-1, keepdims=True)).reshape(n, -1)
        _, Ph = ss.welch(Xc[:, :, (0 if hn == "a" else 240):(240 if hn == "a" else 480)], fs=120, nperseg=120, noverlap=60, axis=-1)
        F["psd_" + hn] = np.log(Ph[:, :, 2:46].reshape(n, C, 22, 2).mean(-1)).reshape(n, -1)
    # the same views on each single second (suffix _s0 .. _s3), for the leave-one-second-out learner
    lvs = [[] for _ in range(4)]
    for lo, hi in BANDS[1:]:
        sos = ss.butter(4, [lo, hi], btype="band", fs=120, output="sos")
        Xf = ss.sosfiltfilt(sos, X, axis=-1)
        Xf = Xf - Xf.mean(1, keepdims=True)
        for j in range(4):
            lvs[j].append(np.log(Xf[:, :, 120 * j:120 * j + 120].var(-1)))
    for j in range(4):
        F[f"bp_s{j}"] = np.stack(lvs[j], 1).reshape(n, -1)
        F[f"bpt_s{j}"] = bt[..., j].reshape(n, -1)
        F[f"dc_s{j}"] = Xc[:, :, 120 * j:120 * j + 120].mean(-1)
        F[f"slow_s{j}"] = (Xl[:, :, 8 * j:8 * j + 8] - Xl[:, :, 8 * j:8 * j + 8].mean(-1, keepdims=True)).reshape(n, -1)
    return {k: v.astype(np.float32) for k, v in F.items()}


if __name__ == "__main__":
    d = np.load("data/track2/official/proteus_windows_uv.npz")
    F = views(d["X"])
    os.makedirs(".cache/track2/night", exist_ok=True)
    np.savez(".cache/track2/night/views.npz", **F)
    print({k: v.shape for k, v in F.items()})
