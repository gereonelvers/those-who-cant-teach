"""Line v30-slow (15 Nov): the teacher's SLOW STREAM, the one deployable label-free population source at 38% or more on the windows v29 gets
wrong (census of track2/v30_base_census.py).  Shared definitions for stage 0 (anatomy, track2/v30_slow_s0.py) and stage 1 (replay bound,
track2/v30_slow_run.py).

The stream (track2/pop_net.py, inference PopBranch.step in the package), as it is for a fold teacher file (.cache/track2/t2/teachers/tri3-6/<Pxx>.pt,
the six-seed teacher recorded in the fold packages):
    window (41, 480) in microvolts, EA-whitened with the causal mean covariance of the stream (channel means KEPT)
    -> FFT low-pass `lp` (pass below 8 Hz, raised-cosine edge to 10 Hz, DC bin kept) -> every 6th sample (80 samples at 20 Hz)
    -> 16 spatial filters + bias (batch norm folded in) -> mean over pairs of samples (40 values of 100 ms) -> linear read-out of the 640 numbers
    -> softmax; mean over the six seeds.            Per seed 16 x 41 + 16 + 3 x 640 + 3 = 2,595 numbers; no non-linearity before the softmax:
    the class scores are a LINEAR function of the low-passed, whitened window (a rank-16 bilinear model in channel x time).
slow_post() is that computation in numpy and reproduces the recorded posteriors (`v30_slow_s0 check`)."""
import numpy as np
from track2.insession_r11_lib import ROOT, FOLDS, ORDERS, ALL, PEOPLE, meta
C30S = ROOT + '/.cache/track2/v30-slow'
TEACH = ROOT + '/.cache/track2/t2/teachers/tri3-6'
_D = {}


def data():
    """-> X (2655, 41, 480) float32 microvolts, channel names"""
    if not _D:
        z = np.load(ROOT + '/data/track2/official/proteus_windows_uv.npz'); _D['X'] = z['X']; _D['ch'] = [str(c) for c in z['ch_names']]
    return _D['X'], _D['ch']


def model(person):
    import torch
    b = torch.load(f'{TEACH}/{person}.pt', map_location='cpu', weights_only=True); return {k: v.numpy().astype(np.float64) for k, v in b.items()}


def inv_sqrt(R, eps=1e-3):
    R = R + eps * np.trace(R) / len(R) * np.eye(len(R)); w, V = np.linalg.eigh(R); return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


def whiteners(Xr, prior, k0):
    """causal Euclidean alignment of PopBranch.step_raw over the delivered windows Xr (n, 41, 480) -> W (n, 41, 41); aligned window = W_t x_t"""
    S = k0 * prior; n = k0; W = np.empty((len(Xr), Xr.shape[1], Xr.shape[1]))
    for i, x in enumerate(np.asarray(Xr, np.float64)):
        xd = x - x.mean(-1, keepdims=True); S = S + xd @ xd.T / xd.shape[-1]; n += 1; W[i] = inv_sqrt(S / n)
    return W


def slow_post(b, Xal, lp=None, logits=False):
    """Xal (n, 41, 480) aligned windows -> the slow stream's posterior (n, 3), mean over seeds.  lp: another frequency mask (241,)"""
    xs = np.fft.irfft(np.fft.rfft(Xal, axis=-1) * (b['lp'] if lp is None else lp), n=Xal.shape[-1], axis=-1)[:, :, ::6]
    f = np.einsum('skc,nct->nskt', b['slow_w'], xs) + b['slow_b'][None, :, :, None]; f = 0.5 * (f[..., 0::2] + f[..., 1::2])
    z = np.einsum('nsf,skf->nsk', f.reshape(len(Xal), f.shape[1], -1), b['slow_head_w']) + b['slow_head_b'][None]
    if logits: return z.mean(1)
    e = np.exp(z - z.max(-1, keepdims=True)); return (e / e.sum(-1, keepdims=True)).mean(1)


def freq_mask(lo, hi, dc, n=480, sf=120.0, base=None):
    """frequency mask on the FFT bins of a window: the stream's own mask `base` restricted to lo < f <= hi; dc: keep the DC bin"""
    f = np.fft.rfftfreq(n, 1.0 / sf); m = ((f > lo) & (f <= hi)).astype(float) * (1.0 if base is None else base); m[0] = (1.0 if base is None else base[0]) if dc else 0.0; return m


def groups(ch):
    """channel groups by name (10-10 system)"""
    pre = lambda c: ''.join(x for x in c if not x.isdigit() and x != 'z').upper()
    g = {'frontal (Fp, AF, F)': [i for i, c in enumerate(ch) if pre(c) in ('FP', 'AF', 'F')], 'fronto-central and central (FC, C)': [i for i, c in enumerate(ch) if pre(c) in ('FC', 'C')],
         'centro-parietal and parietal (CP, P)': [i for i, c in enumerate(ch) if pre(c) in ('CP', 'P')], 'occipital (PO, O)': [i for i, c in enumerate(ch) if pre(c) in ('PO', 'O')],
         'temporal (FT, T, TP)': [i for i, c in enumerate(ch) if pre(c) in ('FT', 'T', 'TP')]}
    return g


# ---------------------------------------------------------------- the window-mean population model (stage 0: the stream's independent part)
def wm_features(Xr, prior, k0=2.0, drop=None):
    """raw windows (n, 41, 480) of one stream in the delivered order -> whitened window means (n, 41): W_t m_t, W_t = the teacher's causal
    whitening (inverse square root of the running mean covariance, prior = mean covariance of the training windows, k0 pseudo-windows);
    drop: channel indices zeroed in the raw mean before the whitening (e.g. the frontal channels)"""
    Xr = np.asarray(Xr, np.float64); W = whiteners(Xr, prior, k0); m = Xr.mean(-1)
    if drop is not None: m = m.copy(); m[:, drop] = 0.0
    return np.einsum('nij,nj->ni', W, m)


def train_prior(rows):
    X, _ = data(); Xd = X[rows].astype(np.float64); Xd = Xd - Xd.mean(-1, keepdims=True); return np.einsum('nit,njt->ij', Xd, Xd) / (len(rows) * Xd.shape[-1])


def wm_fit(rows, prior=None, k0=2.0, drop=None, shrink=None):
    """window-mean model fitted on the released windows `rows` (every session in recording order): standardisation + shrinkage LDA (Ledoit-Wolf)
    -> dict(prior, k0, drop, mu, sd, A (3, 41), b (3,)): posterior = softmax(A ((f - mu) / sd) + b)"""
    from sklearn.covariance import ledoit_wolf
    X, _ = data(); M = meta(); rows = np.asarray(rows); prior = train_prior(rows) if prior is None else prior; key = np.array([f"{s}|{e}" for s, e in zip(M['subject'][rows], M['session'][rows])]); F = []; y = []
    for k in np.unique(key):
        r = rows[key == k]; r = r[np.lexsort((M['start'][r], M['run'][r]))]; F.append(wm_features(X[r], prior, k0, drop)); y.append(M['y'][r])
    F = np.concatenate(F); y = np.concatenate(y); mu, sd = F.mean(0), F.std(0) + 1e-9; Z = (F - mu) / sd; cm = np.stack([Z[y == c].mean(0) for c in range(3)])
    S = ledoit_wolf(Z - cm[y], assume_centered=True)[0] if shrink is None else (1 - shrink) * np.cov((Z - cm[y]).T, bias=True) + shrink * np.eye(Z.shape[1]) * np.trace(np.cov((Z - cm[y]).T, bias=True)) / Z.shape[1]
    A = cm @ np.linalg.inv(S); return dict(prior=prior, k0=k0, drop=drop, mu=mu, sd=sd, A=A, b=-0.5 * np.einsum('cd,cd->c', A, cm))


def wm_post(mdl, F):
    z = ((F - mdl['mu']) / mdl['sd']) @ mdl['A'].T + mdl['b']; e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
