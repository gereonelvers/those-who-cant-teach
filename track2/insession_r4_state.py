"""Round 4, delivery order, part 6: a label-free STATE embedding to replace 'time' when the delivery order is unknown.
ORACLE-TIME DIAGNOSTIC (S3 folds): how well do candidate class-poor views identify the run of a window (leave-one-out kNN, k=7, 6 runs),
and how much class information do they carry (same kNN on the class; chance 33)?   Views are un-centred (order-free).
  python -m track2.insession_r4_state build     un-centred 38-58 Hz ('hi') and 1-4 Hz ('lo') tangent vectors for all folds' PROTEUS rows
  python -m track2.insession_r4_state"""
import numpy as np, sys, os
from track2.insession_r4_order import *

def build_raw(a):
    fam, k = a; fp = f'{C}/xraw-{fam}-g-{k}.npz'
    if os.path.exists(fp): return a
    from track2.insession_fam import covs, meta, train_rows, riemann_mean, spd_fn, upper, causal_center as cc
    m = meta(); Cm = covs(fam); tr = np.sort(train_rows(k)); ite = base(k)['ite']; Ctr = np.asarray(Cm[tr], np.float64)
    isq = spd_fn(riemann_mean(Ctr), lambda w: 1. / np.sqrt(w)); f = lambda X: upper(spd_fn(isq @ X @ isq, np.log)).reshape(len(X), -1)
    Ttr = f(Ctr); prior = Ttr.mean(0); sd = (Ttr - prior).std(0)          # scale: plain training std around the training mean (no causal centring involved)
    np.savez(fp, T=f(np.asarray(Cm, np.float32)[ite].astype(np.float64)).astype(np.float32), prior=prior, sd=np.where(sd > 0, sd, 1.)); return a

_SV = {}
def state_view(k, name):
    """un-centred, order-free features of fold k's rows: 'hi' / 'lo' (tangent vectors), 'tsg' 'tsgD' 'erp' 'le' (feats_uv), scaled by training std."""
    if (k, name) not in _SV:
        if name in ('hi', 'lo'):
            z = np.load(f'{C}/xraw-{name}-g-{k}.npz'); X = (z['T'].astype(np.float64) - z['prior']) / z['sd']
        else:
            F, prior, mu, sd = raw_view(k, 'tsg' if name == 'tsgD' else name); X = (F - prior) / sd
            if name == 'tsgD': X = X[:, L4._DG]
        _SV[(k, name)] = X
    return _SV[(k, name)]

def knn_acc(Z, lab, kk=7):
    D = ((Z[:, None] - Z[None]) ** 2).sum(-1); np.fill_diagonal(D, np.inf); nb = np.argsort(D, 1)[:, :kk]; u = np.unique(lab); li = np.searchsorted(u, lab)
    return float(np.mean([np.bincount(li[nb[i]], minlength=len(u)).argmax() == li[i] for i in range(len(Z))]))

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'build':
        from multiprocessing import Pool
        with Pool(5) as pool:
            for a in pool.imap_unordered(build_raw, [(f, k) for f in ('hi', 'lo') for k in S3 + ['S1k2', 'S1k3', 'SCH']]): print('built', a, flush=True)
        sys.exit()
    print('view   PCs | run identification (LOO 7-NN, chance ~17) per person | mean || class from the same embedding (chance 33) mean, max')
    for name in ('hi', 'lo', 'tsg', 'tsgD', 'erp', 'le'):
        for m in (3, 6, 12):
            ra, ca = [], []
            for k in S3:
                X = state_view(k, name); X = X - X.mean(0); U, s, _ = np.linalg.svd(X, full_matrices=False); Z = U[:, :m] * s[:m]
                ra.append(100 * knn_acc(Z, run_ids(k))); ca.append(100 * knn_acc(Z, base(k)['y']))
            print('%-5s %3d | %s | %5.1f || %5.1f %5.1f' % (name, m, ' '.join('%3.0f' % x for x in ra), np.mean(ra), np.mean(ca), np.max(ca)), flush=True)
