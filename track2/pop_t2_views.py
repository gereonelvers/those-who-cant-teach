"""Teacher search 2, round 2 screen: signal aspects that no current view uses, as FIXED in-session views.

Before a stream is trained on a new quantity, the quantity itself is tested as a head view in the exact replay
(track2/pop_t2_replay.py): with TRUE labels (does it hold class information inside a session that the covariance
views and the teacher's features do not?) and label-free in the v26 design. The features are computed from the raw
microvolt window alone (no alignment, no training, no state), so they do not depend on the delivery order; the
running z-score of the x heads is applied to them at replay time.

  traj   time-resolved band power: log power of five bands (4-8, 8-13, 13-20, 20-30, 30-40 Hz) x 41 channels in eight
         0.5 s segments, each trajectory MINUS its window mean (what changes inside the window; no level)
  trajm  the same with the level kept (control)
  aec    amplitude-envelope correlations between channels (4-8, 8-13, 13-30 Hz; Fisher z of the upper triangle):
         fourth-order statistics
  burst  per band and channel: coefficient of variation of the envelope and excess kurtosis of the band signal
  cfc    cross-frequency quantities per channel: correlations between the envelopes of every pair of the five bands,
         and theta-phase / beta- and gamma-amplitude coupling (mean vector length)
  psd    log power spectrum at 1 Hz resolution, 2-45 Hz x 41 channels (finer than the band covariances)
  evk    phase-locked activity up to 12 Hz at 30 Hz sampling (first order; the E view and the slow stream stop at 6 / 8 Hz)
  ilag   lagged relations between channels: imaginary part of coherency in three bands (upper triangle)

  python -m track2.pop_t2_views build            # -> .cache/track2/t2/hand/<name>.npy (2655, d) float32
"""
import os
import sys

import numpy as np

from track2.insession_r11_lib import ROOT

HAND = ROOT + "/.cache/track2/t2/hand"
B5 = ((4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
B3 = ((4, 8), (8, 13), (13, 30))
NAMES = ("traj", "trajm", "aec", "burst", "cfc", "psd", "evk", "ilag")


def _mask(f, lo, hi, tw=1.0):
    r = lambda f0: np.sin(np.pi / 2 * np.clip((f - (f0 - tw / 2)) / tw, 0, 1)) ** 2
    return (r(lo) * (1 - r(hi))).astype(np.float32)


def build(sfreq=120.0, chunk=128):
    import torch
    torch.set_num_threads(4)
    X = np.load(ROOT + "/data/track2/official/proteus_windows_uv.npz")["X"]
    n, C, T = X.shape
    f = np.fft.rfftfreq(T, 1 / sfreq)
    ff = np.fft.fftfreq(T, 1 / sfreq)
    iu = np.triu_indices(C, 1)
    out = {k: [] for k in NAMES}

    def analytic(Xf_full, lo, hi):      # band-limited analytic signal from the full FFT (one-sided spectrum x 2)
        m = torch.as_tensor(np.where(ff > 0, 2.0, 0.0) * _mask(np.abs(ff), lo, hi), dtype=torch.complex64)
        return torch.fft.ifft(Xf_full * m, dim=-1)

    for s in range(0, n, chunk):
        x = torch.as_tensor(X[s:s + chunk])
        x = x - x.mean(-1, keepdim=True)
        Xf = torch.fft.fft(x.to(torch.complex64), dim=-1)
        an = {b: analytic(Xf, *b) for b in set(B5) | set(B3)}
        env = {b: a.abs() for b, a in an.items()}
        # time-resolved band power
        tr = torch.stack([torch.log((env[b] ** 2).reshape(len(x), C, 8, T // 8).mean(-1).clamp_min(1e-8)) for b in B5], 1)   # (B, 5, C, 8)
        out["trajm"].append(tr.flatten(1).numpy())
        out["traj"].append((tr - tr.mean(-1, keepdim=True)).flatten(1).numpy())
        # amplitude-envelope correlations
        a_ = []
        for b in B3:
            e = env[b] - env[b].mean(-1, keepdim=True)
            e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            r = (e @ e.transpose(1, 2)).clamp(-0.999, 0.999)
            a_.append(torch.atanh(r)[:, iu[0], iu[1]])
        out["aec"].append(torch.cat(a_, 1).numpy())
        # burstiness
        b_ = []
        for b in B5:
            e, sig = env[b], an[b].real
            b_.append(e.std(-1) / e.mean(-1).clamp_min(1e-8))
            z = (sig - sig.mean(-1, keepdim=True)) / sig.std(-1, keepdim=True).clamp_min(1e-8)
            b_.append((z ** 4).mean(-1) - 3.0)
        out["burst"].append(torch.cat(b_, 1).numpy())
        # cross-frequency
        c_ = []
        ez = {b: (env[b] - env[b].mean(-1, keepdim=True)) / env[b].std(-1, keepdim=True).clamp_min(1e-8) for b in B5}
        for i in range(len(B5)):
            for j in range(i + 1, len(B5)):
                c_.append((ez[B5[i]] * ez[B5[j]]).mean(-1))
        ph = an[(4, 8)] / an[(4, 8)].abs().clamp_min(1e-8)
        for b in ((13, 20), (20, 30), (30, 40)):
            c_.append((env[b] * ph).mean(-1).abs() / env[b].mean(-1).clamp_min(1e-8))
        out["cfc"].append(torch.cat(c_, 1).numpy())
        # power spectrum at 1 Hz
        w = torch.hann_window(T, periodic=False)
        P = (torch.fft.rfft(x * w, dim=-1).abs() ** 2)
        bins = [(f >= lo - 0.5) & (f < lo + 0.5) for lo in range(2, 46)]
        out["psd"].append(torch.stack([torch.log(P[..., torch.as_tensor(m)].mean(-1).clamp_min(1e-8)) for m in bins], -1).flatten(1).numpy())
        # phase-locked activity up to 12 Hz
        lp = torch.as_tensor(1 - np.sin(np.pi / 2 * np.clip((f - 11.0) / 2.0, 0, 1)) ** 2, dtype=torch.float32)
        out["evk"].append(torch.fft.irfft(torch.fft.rfft(x, dim=-1) * lp, n=T, dim=-1)[..., ::4].flatten(1).numpy())
        # imaginary coherency
        i_ = []
        for b in B3:
            a = an[b]
            S = a @ a.conj().transpose(1, 2) / T
            d = torch.diagonal(S, dim1=1, dim2=2).real.clamp_min(1e-12)
            i_.append((S.imag / torch.sqrt(d[:, :, None] * d[:, None, :]))[:, iu[0], iu[1]])
        out["ilag"].append(torch.cat(i_, 1).numpy())
    os.makedirs(HAND, exist_ok=True)
    for k, v in out.items():
        a = np.concatenate(v).astype(np.float32)
        assert np.isfinite(a).all(), k
        np.save(f"{HAND}/{k}.npy", a)
        print(k, a.shape, flush=True)


_H = {}


def hand(name):
    if name not in _H:
        _H[name] = np.load(f"{HAND}/{name}.npy", mmap_mode="r")
    return _H[name]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()


def loso_readout(names=NAMES, C=0.01):
    """Cross-person read-out of every fixed view: features minus their session mean, standardised with the training
    people, multinomial logistic regression fitted without the held-out person. -> .cache/track2/t2/hand/P_<name>.npy
    (2655, 3) and the cell-mean balanced accuracy per person. (The session mean of the held-out person is taken over
    the whole session: a screen, not a causal estimate.)"""
    import json
    from sklearn.linear_model import LogisticRegression
    from track2.insession_r11_lib import PEOPLE, meta, score
    M = meta()
    y, subj = M["y"], M["subject"]
    seg = np.char.add(np.char.add(subj.astype(str), "|"), M["session"].astype(str))
    res = {}
    for name in names:
        F = np.array(hand(name), np.float64)
        for s in np.unique(seg):
            F[seg == s] -= F[seg == s].mean(0)
        P = np.zeros((len(y), 3))
        for p in PEOPLE:
            tr = subj != p
            sd = F[tr].std(0) + 1e-9
            P[~tr] = LogisticRegression(C=C, max_iter=300).fit(F[tr] / sd, y[tr]).predict_proba(F[~tr] / sd)
        np.save(f"{HAND}/P_{name}.npy", P)
        res[name] = {p: round(score(np.flatnonzero(subj == p), P[subj == p])[0], 1) for p in PEOPLE}
        print("%-6s cross-person accuracy %.1f   per person %s" % (name, np.mean(list(res[name].values())), " ".join("%.0f" % v for v in res[name].values())), flush=True)
    json.dump(res, open(f"{HAND}/loso_readout.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "readout":
    loso_readout()
