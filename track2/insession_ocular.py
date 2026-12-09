"""Causal ocular-event view (coordinator's saccade.py feature block, with a RUNNING scale instead of the session MAD).
Frontal derivations H=F6-F5, V=(AF3+AF4)/2-Pz, H2=FC6-FC5, Vf=(AF3+AF4)/2-(FC1+FC2)/2, 20 Hz low-pass (within window);
velocity in units of the running median (over windows <= t of the stream) of the per-window median |diff|;
per 0.5-s bin: rate of +/- velocity events (|v|>6), mean |v|, net displacement, mean position; + max |v|, std, event fractions.
176 features per window. oc(k) -> (n,176) float64 for fold k (cached in .cache/track2/insession/oc-<fold>.npy)."""
import numpy as np, os
from track2.insession_lib import R, C, base, streams, FOLDS
_X = None

def _raw():
    global _X
    if _X is None:
        d = np.load(R + '/data/track2/seen/proteus_scherer_uv.npz')
        _X = (d['X'], [str(c) for c in d['ch_names']], float(d['sfreq']))
    return _X

def oc(k):
    fp = f'{C}/oc-{k}.npy'
    if os.path.exists(fp):
        return np.load(fp)
    from scipy.signal import butter, sosfiltfilt
    X, ch, sf = _raw(); d = base(k)
    x = X[d['ite']].astype(np.float64)
    xl = sosfiltfilt(butter(4, 20., fs=sf, btype='lowpass', output='sos'), x, axis=-1)
    c = lambda n: xl[:, ch.index(n)]
    D = [c('F6') - c('F5'), (c('AF3') + c('AF4')) / 2 - c('Pz'), c('FC6') - c('FC5'), (c('AF3') + c('AF4')) / 2 - (c('FC1') + c('FC2')) / 2]
    n = len(x); F = []
    for s in D:
        med = np.median(np.abs(np.diff(s, axis=-1)), axis=-1) + 1e-9
        sc = np.ones(n)
        for idx in streams(k):
            for j, i in enumerate(idx):
                sc[i] = np.median(med[idx[:j + 1]])            # causal running scale
        v = np.diff(s, axis=-1) / sc[:, None]
        sn = (s - s.mean(-1, keepdims=True)) / (sc[:, None] * 10)
        b = lambda a: a[:, :472].reshape(n, 8, -1)
        F += [b((v > 6).astype(float)).mean(-1), b((v < -6).astype(float)).mean(-1), b(np.abs(v)).mean(-1), b(v).sum(-1), b(sn[:, :-1]).mean(-1),
              np.log(np.abs(v).max(-1, keepdims=True) + 1), np.log(s.std(-1, keepdims=True) / (sc[:, None] * 10) + 1e-3),
              (np.abs(v) > 6).mean(-1, keepdims=True), (np.abs(v) > 15).mean(-1, keepdims=True)]
    F = np.concatenate(F, 1)
    np.save(fp, F)
    return F

if __name__ == '__main__':
    for k in FOLDS:
        print(k, oc(k).shape, flush=True)
