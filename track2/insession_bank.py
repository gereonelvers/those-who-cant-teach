"""Training-people feature bank per S3 fold, standardised exactly like views3-<fold>.npz (stsealed_eval.ceil3):
causal re-centring per session with the training mean as prior, then z-scoring on the fold's training rows.
bank(k) -> dict(le, tsg, erp (float32, training rows), y, subject, session, run, task, seg)   [labels of TRAINING people only]"""
import numpy as np, os
from track2.insession_lib import R, C, base, views, VIEWS
FD = R + '/data/track2/official/feats_uv'
N0 = 2655
_w = None

def meta():
    global _w
    if _w is None:
        w = np.load(R + '/data/track2/official/proteus_windows_uv.npz')
        _w = {f: w[f] for f in ('y', 'subject', 'session', 'task', 'run', 'start')}
        _w['person'] = np.array([s.split('/')[-1] for s in _w['subject']])
    return _w

def causal_center(F, seg, prior, k0=5., min_step=.03):
    out = np.empty_like(F)
    m, n, last = prior.copy(), 0, None
    for i in range(len(F)):
        if seg[i] != last:
            m, n, last = prior.copy(), 0, seg[i]
        n += 1
        m += max(1. / (k0 + n), min_step) * (F[i] - m)
        out[i] = F[i] - m
    return out

def bank(k, cache=False):
    assert k.startswith('S3-')
    fp = f'{C}/bank-{k}.npz'
    if cache and os.path.exists(fp):
        return dict(np.load(fp))
    m = meta(); p = k[3:]
    tr = np.flatnonzero(m['person'] != p)
    seg = np.array([f'{a}|{b}' for a, b in zip(m['person'][tr], m['session'][tr])])
    out = dict(y=m['y'][tr], person=m['person'][tr], session=m['session'][tr], run=m['run'][tr], task=m['task'][tr], seg=seg, rows=tr)
    ite = base(k)['ite']; chk = {}
    for b in VIEWS:
        F = np.load(f'{FD}/{b}.npy' if b != 'tsg' else f'{FD}/tsg_loso_{p}.npy').astype(np.float64)
        prior = F[tr].mean(0)
        Ftr = causal_center(F[tr], seg, prior)
        mu, sd = Ftr.mean(0), Ftr.std(0); sd = np.where(sd > 0, sd, 1.)
        out[b] = ((Ftr - mu) / sd).astype(np.float32)
        Fte = ((causal_center(F[ite], base(k)['seg'], prior) - mu) / sd).astype(np.float32)
        chk[b] = float(np.abs(Fte - views(k)[b]).max())
    out['chk'] = np.array([chk[b] for b in VIEWS])
    if cache:
        np.savez(fp, **out)
    return out

if __name__ == '__main__':
    import sys
    for k in ([f'S3-P{i:02d}' for i in range(1, 11)] if len(sys.argv) < 2 else sys.argv[1:]):
        b = bank(k)
        print(k, b['le'].shape, 'max |recon - views3| per view:', b['chk'], flush=True)
