"""Tangent-space feature families from the raw windows (round 2).  Everything is per fold, causal, label-free.

family  = how the SPD matrices are made (bands, re-reference, sub-window, lag augmentation)   -> covs(fam): (4785, nb, c, c)
geometry= how they become vectors:
  'g'  : exactly the cached tsg recipe: tangent space at the Riemannian mean of the fold's TRAINING rows, causal vector
         re-centring (running mean, prior = training mean, k0 5, min_step .03), z-scoring with training-row statistics.
  's<ms>': tangent space at the STREAM'S OWN running reference: R_0 = training Riemannian mean, per window
         R <- R #_a C (geodesic step a = max(1/(5+n), ms)), feature = upper(log(R^-1/2 C R^-1/2)); then z-scoring with the
         statistics of the training streams processed the same way.  ms = 0.03 (tracking) or 0 (plain running mean).
  'le' : log-Euclidean: upper(log C), causal vector re-centring, z-scoring (no whitening by a reference).
xview(fam, geom, fold) -> (n_test, nb*861) float32, cached as .cache/track2/insession/xv-<fam>-<geom>-<fold>.npy
  python -m track2.insession_fam check            reproduce the cached tsg from raw
  python -m track2.insession_fam build fam geom [fam geom ...]"""
import numpy as np, os, sys
from track2.insession_lib import R, C, base, FOLDS
N0 = 2655
TS_BANDS = ((4., 8.), (8., 12.), (12., 16.), (16., 20.), (20., 24.), (24., 30.), (30., 38.))
FAMS = {
    'ts7':   dict(bands=TS_BANDS),                                             # the cached tsg family
    'lo':    dict(bands=((1., 4.),)),
    'hi':    dict(bands=((38., 58.),)),
    'bb':    dict(bands=((4., 40.),)),
    'nb2':   dict(bands=tuple((float(f), float(f + 2)) for f in range(4, 30, 2))),   # 13 bands of 2 Hz
    'ts7car': dict(bands=TS_BANDS, ref='car'),
    'ts7a':  dict(bands=TS_BANDS, seg=(0., 2.)),
    'ts7b':  dict(bands=TS_BANDS, seg=(2., 4.)),
    'lolo':  dict(bands=((1., 4.), (2., 6.))),
    'wide':  dict(bands=((1., 4.), (4., 8.), (8., 13.), (13., 20.), (20., 30.), (30., 45.), (45., 58.))),
    'aug':   dict(bands=((4., 8.), (8., 13.), (13., 30.)), lag=(15, 8, 3)),     # delay-embedded: [x(t); x(t+lag)], lag ~ quarter period
}
_meta = None
def meta():
    global _meta
    if _meta is None:
        d = np.load(R + '/data/track2/seen/proteus_scherer_uv.npz')
        _meta = dict(subject=np.array([s.split('/')[-1] for s in d['subject']]), session=d['session'], sf=float(d['sfreq']))
        _meta['seg'] = np.array([f'{a}|{b}' for a, b in zip(_meta['subject'], _meta['session'])])
    return _meta

def train_rows(k):
    m = meta(); n = len(m['seg']); te = np.zeros(n, bool); te[base(k)['ite']] = True; prot = np.arange(n) < N0
    if k == 'SCH': return np.flatnonzero(~te)
    if k.startswith('S3-'): return np.flatnonzero(prot & (m['subject'] != k[3:]))
    return np.flatnonzero(prot & ~te)

def covs(fam):
    """OAS-shrunk band covariances exactly as final_submission.band_covs, plus re-reference / sub-window / lag options."""
    fp = f'{C}/cov-{fam}.npy'
    if os.path.exists(fp): return np.load(fp, mmap_mode='r')
    from scipy.signal import butter, sosfiltfilt
    spec = FAMS[fam]; d = np.load(R + '/data/track2/seen/proteus_scherer_uv.npz'); sf = float(d['sfreq'])
    X = d['X'].astype(np.float64)
    if spec.get('ref') == 'car': X = X - X.mean(1, keepdims=True)
    n, c, t = X.shape; lag = spec.get('lag'); cc = 2 * c if lag else c
    out = np.empty((n, len(spec['bands']), cc, cc), np.float32); eye = np.eye(cc)
    for b, (lo, hi) in enumerate(spec['bands']):
        for s0 in range(0, n, 512):
            f = sosfiltfilt(butter(4, (lo, hi), fs=sf, btype='bandpass', output='sos'), X[s0:s0 + 512], axis=-1)
            if spec.get('seg'): f = f[..., int(spec['seg'][0] * sf):int(spec['seg'][1] * sf)]
            if lag: f = np.concatenate([f[..., :-lag[b]], f[..., lag[b]:]], 1)
            f = f - f.mean(-1, keepdims=True); tt = f.shape[-1]
            S = f @ f.swapaxes(-1, -2) / tt
            mu = np.trace(S, axis1=-2, axis2=-1) / cc; alpha = np.mean(S ** 2, axis=(-2, -1))
            den = (tt + 1.) * (alpha - mu ** 2 / cc)
            shr = np.where(den > 0, np.minimum((alpha + mu ** 2) / np.maximum(den, 1e-300), 1.), 1.)
            Cm = (1. - shr)[:, None, None] * S + (shr * mu)[:, None, None] * eye
            Cm += (1e-8 * np.maximum(mu, 1e-30))[:, None, None] * eye
            out[s0:s0 + 512, b] = Cm
    np.save(fp, out)
    return np.load(fp, mmap_mode='r')

def spd_fn(Cm, fn):
    w, v = np.linalg.eigh(Cm)
    return (v * fn(np.maximum(w, 1e-12))[..., None, :]) @ np.swapaxes(v, -1, -2)

def upper(L):
    c = L.shape[-1]; iu = np.triu_indices(c); wts = np.where(iu[0] == iu[1], 1., np.sqrt(2.))
    return L[..., iu[0], iu[1]] * wts                      # (..., nb, c(c+1)/2)

def causal_center(F, seg, prior, k0=5., min_step=.03):
    out = np.empty_like(F); m, n, last = prior.copy(), 0, None
    for i in range(len(F)):
        if seg[i] != last: m, n, last = prior.copy(), 0, seg[i]
        n += 1; m += max(1. / (k0 + n), min_step) * (F[i] - m); out[i] = F[i] - m
    return out

def riemann_mean(Cm):
    from pyriemann.utils.mean import mean_riemann
    return np.stack([mean_riemann(Cm[:, b], maxiter=50) for b in range(Cm.shape[1])])

def stream_ref_features(Cm, seg, ref, k0=5., min_step=.03):
    """tangent vectors at the stream's own running (geodesic) reference; state resets to `ref` when seg changes."""
    n, nb, c, _ = Cm.shape; out = np.empty((n, nb, c * (c + 1) // 2)); last = None
    for i in range(n):
        if seg[i] != last:
            Rm, k, last = ref.copy(), 0, seg[i]; w, v = np.linalg.eigh(Rm)
        k += 1; a = max(1. / (k0 + k), min_step); Ci = Cm[i]
        w = np.maximum(w, 1e-12); Rs = (v * np.sqrt(w)[:, None, :]) @ v.swapaxes(-1, -2); Ri = (v / np.sqrt(w)[:, None, :]) @ v.swapaxes(-1, -2)
        Rm = Rs @ spd_fn(Ri @ Ci @ Ri, lambda x: x ** a) @ Rs; Rm = (Rm + Rm.swapaxes(-1, -2)) / 2
        w, v = np.linalg.eigh(Rm); w = np.maximum(w, 1e-12); Ri = (v / np.sqrt(w)[:, None, :]) @ v.swapaxes(-1, -2)
        out[i] = upper(spd_fn(Ri @ Ci @ Ri, np.log))
    return out.reshape(n, -1)

def xview(fam, geom, k, build=True):
    fp = f'{C}/xv-{fam}-{geom}-{k}.npy'
    if os.path.exists(fp): return np.load(fp)
    if not build: raise FileNotFoundError(fp)
    m = meta(); Cm = np.asarray(covs(fam), np.float64); tr = train_rows(k); d = base(k); ite = d['ite']
    if geom == 'le':
        T = upper(spd_fn(Cm, np.log)).reshape(len(Cm), -1)
        prior = T[tr].mean(0); Ttr = causal_center(T[tr], m['seg'][tr], prior); Tte = causal_center(T[ite], d['seg'], prior)
    else:
        ref = riemann_mean(Cm[tr])
        if geom == 'g':
            isq = spd_fn(ref, lambda w: 1. / np.sqrt(w))
            T = upper(spd_fn(isq @ Cm @ isq, np.log)).reshape(len(Cm), -1)
            prior = T[tr].mean(0); Ttr = causal_center(T[tr], m['seg'][tr], prior); Tte = causal_center(T[ite], d['seg'], prior)
        elif geom.startswith('s'):
            ms = float(geom[1:]) if len(geom) > 1 else 0.03
            Ttr = stream_ref_features(Cm[tr], m['seg'][tr], ref, min_step=ms); Tte = stream_ref_features(Cm[ite], d['seg'], ref, min_step=ms)
        else: raise KeyError(geom)
    mu, sd = Ttr.mean(0), Ttr.std(0); sd = np.where(sd > 0, sd, 1.)
    out = ((Tte - mu) / sd).astype(np.float32); np.save(fp, out)
    return out

def _job(a):
    fam, geom, k = a; xview(fam, geom, k); return a

if __name__ == '__main__':
    if sys.argv[1] == 'check':
        from track2.insession_lib import views
        for k in ('S3-P03', 'SCH', 'S1k2'):
            x = xview('ts7', 'g', k); v = views(k)['tsg']
            print(k, x.shape, 'max |raw-rebuilt - cached tsg| = %.3g (cached std %.2f)' % (np.abs(x - v).max(), v.std()), flush=True)
    else:
        from multiprocessing import Pool
        pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
        for fam, _ in pairs: covs(fam)
        jobs = [(f, g, k) for f, g in pairs for k in FOLDS if not os.path.exists(f'{C}/xv-{f}-{g}-{k}.npy')]
        with Pool(5) as pool:
            for a in pool.imap_unordered(_job, jobs): print('built', a, flush=True)
