"""Extra per-window feature views computed from the raw windows (no fitting, no labels; cached per fold).
  coh : imaginary coherence, all channel pairs, bands 4-8 / 8-13 / 13-30 Hz            (820 x 3)
  cor : Fisher-z of the band-limited channel correlation matrix (power divided out),    (820 x 7, TS bands)
  lv  : log variance per channel and band (power only)                                  (41 x 7)
fview(k, name) -> (n, d) float32. Standardisation happens causally inside the head (past-window statistics)."""
import numpy as np, os
from track2.insession_lib import R, C, base, FOLDS
TS_BANDS = ((4., 8.), (8., 12.), (12., 16.), (16., 20.), (20., 24.), (24., 30.), (30., 38.))
_X = None
def _raw():
    global _X
    if _X is None:
        d = np.load(R + '/data/track2/seen/proteus_scherer_uv.npz'); _X = (d['X'], float(d['sfreq']))
    return _X

def _compute(k, name):
    from scipy.signal import butter, sosfiltfilt, hilbert
    X, sf = _raw(); x = X[base(k)['ite']].astype(np.float64); n, c, t = x.shape; iu = np.triu_indices(c, 1); out = []
    if name == 'coh':
        for lo, hi in ((4, 8), (8, 13), (13, 30)):
            a = hilbert(sosfiltfilt(butter(4, (lo, hi), fs=sf, btype='bandpass', output='sos'), x, axis=-1), axis=-1)
            S = np.einsum('nct,ndt->ncd', a, a.conj()); d = np.sqrt(np.einsum('ncc->nc', S).real)
            out.append((S.imag / (d[:, :, None] * d[:, None, :] + 1e-12))[:, iu[0], iu[1]])
    elif name in ('cor', 'lv'):
        for lo, hi in TS_BANDS:
            f = sosfiltfilt(butter(4, (lo, hi), fs=sf, btype='bandpass', output='sos'), x, axis=-1); f -= f.mean(-1, keepdims=True)
            S = f @ f.swapaxes(-1, -2) / t; d = np.sqrt(np.einsum('ncc->nc', S))
            if name == 'lv': out.append(np.log(d + 1e-12))
            else: out.append(np.arctanh(np.clip(S / (d[:, :, None] * d[:, None, :] + 1e-12), -0.999, 0.999))[:, iu[0], iu[1]])
    else:
        raise KeyError(name)
    return np.concatenate(out, 1).astype(np.float32)

def fview(k, name):
    fp = f'{C}/fv-{name}-{k}.npy'
    if not os.path.exists(fp):
        np.save(fp, _compute(k, name))
    return np.load(fp)

if __name__ == '__main__':
    import sys
    for name in sys.argv[1:]:
        for k in FOLDS: print(name, k, fview(k, name).shape, flush=True)
