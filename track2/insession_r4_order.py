"""Round 4, delivery-order robustness.  A 'virtual fold'  <fold>@<seed>  is the same fold with each stream's windows delivered in a
random permutation (seed 0 = chronological copy, for checking).  Everything that the in-session code computes itself is recomputed
in the delivered order:
  * causal re-centring of the student views from the UN-centred features: tsg / erp / le (S3, S1k2, S1k3 folds: exact, from
    data/track2/official/feats_uv), delay-embedded view 'aug' (S3 folds: exact, from raw covariances; cached by `build`);
  * the deployed causal balancing of the package output, of the teacher, and of the final output; the running-mean gate; Sinkhorn targets.
NOT recomputed (cached in chronological order upstream; rows are only permuted): the package's un-balanced output p_AB, the tri3
teacher's un-balanced probabilities, the raw recognition gate, tri3 features, every view of the SCH fold, 'aug' on the known folds.
  python -m track2.insession_r4_order build     cache the un-centred 'aug' tangent vectors for the S3 folds (slow: Riemannian means)
  python -m track2.insession_r4_order check     exactness of the recomputed views in chronological order"""
import numpy as np, os, sys, json
from track2.insession_r4_lib import *
from track2 import insession_lib as L0, insession_r3_lib as L3, insession_r4_lib as L4
from track2.insession_bank import meta as pmeta, causal_center
_IU2 = np.triu_indices(82); _DG2 = np.tile(_IU2[0] == _IU2[1], 3)
_RAW = {}

def raw_view(k, name):
    """(un-centred features of the fold's rows, prior mean, mu, sd) so that the cached view = (causal_center(F, seg, prior) - mu) / sd."""
    if (k, name) in _RAW: return _RAW[(k, name)]
    if name == 'aug':
        z = np.load(f'{C}/xraw-aug-g-{k}.npz'); out = (z['T'].astype(np.float64), z['prior'], z['mu'], z['sd'])
    else:
        m = pmeta(); ite = base(k)['ite']; n = len(m['y']); te = np.zeros(n, bool); te[ite] = True
        tr = np.flatnonzero(m['person'] != k[3:]) if k.startswith('S3-') else np.flatnonzero(~te)
        fn = (f'tsg_loso_{k[3:]}' if k.startswith('S3-') else f'tsg_split_{k}+pool') if name == 'tsg' else name
        F = np.load(f'{FD}/{fn}.npy').astype(np.float64); seg = np.array([f'{a}|{b}' for a, b in zip(m['person'][tr], m['session'][tr])])
        prior = F[tr].mean(0); Ftr = causal_center(F[tr], seg, prior); mu, sd = Ftr.mean(0), Ftr.std(0); out = (F[ite], prior, mu, np.where(sd > 0, sd, 1.))
    _RAW[(k, name)] = out; return out

def build_aug(k):
    fp = f'{C}/xraw-aug-g-{k}.npz'
    if os.path.exists(fp): return k
    from track2.insession_fam import covs, meta, train_rows, riemann_mean, spd_fn, upper, causal_center as cc
    m = meta(); Cm = covs('aug'); tr = train_rows(k); ite = base(k)['ite']; Ctr = np.asarray(Cm[np.sort(tr)], np.float64)
    isq = spd_fn(riemann_mean(Ctr), lambda w: 1. / np.sqrt(w)); f = lambda X: upper(spd_fn(isq @ X @ isq, np.log)).reshape(len(X), -1)
    Ttr = np.concatenate([f(Ctr[i:i + 256]) for i in range(0, len(Ctr), 256)]); prior = Ttr.mean(0); Tc = cc(Ttr, m['seg'][np.sort(tr)], prior)
    mu, sd = Tc.mean(0), Tc.std(0); T = f(np.asarray(Cm, np.float32)[ite].astype(np.float64))
    np.savez(fp, T=T.astype(np.float32), prior=prior, mu=mu, sd=np.where(sd > 0, sd, 1.)); return k

def view_in_order(k, name, o):
    """view of fold k for delivery order o (row positions of the fold), re-centred causally in that order where the raw features exist."""
    seg = base(k)['seg'][o]; src = {'tsg': 'tsg', 'tsgO': 'tsg', 'tsgD': 'tsg', 'erp': 'erp', 'le': 'le', 'x:aug-g|O': 'aug', 'x:aug-g': 'aug'}.get(name)
    exact = src is not None and ((src == 'aug' and os.path.exists(f'{C}/xraw-aug-g-{k}.npz')) or (src != 'aug' and k != 'SCH'))
    if not exact: return feat(k, name)[o], False
    F, prior, mu, sd = raw_view(k, src); Z = (causal_center(F[o], seg, prior) - mu) / sd
    if name == 'tsgO': Z = Z[:, ~L4._DG]
    if name == 'tsgD': Z = Z[:, L4._DG]
    if name == 'x:aug-g|O': Z = Z[:, ~_DG2]
    return Z, True

def order(k, seed):
    if seed == 0: return np.arange(len(base(k)['y']))
    return np.concatenate([np.random.default_rng(7919 * seed + j).permutation(idx) for j, idx in enumerate(streams(k))])

def vfold(k, seed, views_=(), tnames=('tri3', 'gated:cum')):
    """register the virtual fold and return its key."""
    key = f'{k}@{seed}'
    if key in L0._base: 
        for v in views_:
            if (key, v) not in L4._F: L4._F[(key, v)] = np.ascontiguousarray(view_in_order(k, v, order(k, seed))[0], dtype=np.float64)
        return key
    d = base(k); o = order(k, seed); stp = float(d['bal_step']); nd = {f: d[f][o] for f in ('ite', 'seg', 'y', 'cell', 'p_AB', 'F')}; nd['bal_step'] = d['bal_step']
    nd['P_AB'] = balance(nd['p_AB'], nd['seg'], stp); L0._base[key] = nd
    for v in views_: L4._F[(key, v)] = np.ascontiguousarray(view_in_order(k, v, o)[0], dtype=np.float64)
    gate('SCH'); z = np.load(C + '/gate-deep2.npz'); L3._gate[key] = (np.maximum(z['g_' + k], z['s_' + k]) * z['a_' + k])[o]
    from track2.insession_teacher_full import T as TT
    t3 = nrm(balance(TT(k, 'power' if k == 'SCH' else 'fused')[nd['ite']], nd['seg'], stp)); g = gate(key, 'cum')[:, None]
    L3._T[(key, json.dumps('tri3'))] = t3; L3._T[(key, json.dumps('gated:cum'))] = (1 - g) * t3 + g * nrm(nd['P_AB'])
    return key

if __name__ == '__main__':
    from multiprocessing import Pool
    if sys.argv[1] == 'build':
        with Pool(5) as pool:
            for k in pool.imap_unordered(build_aug, S3): print('built', k, flush=True)
    else:
        for k in ('S3-P03', 'S3-P10', 'S1k2', 'S1k3'):
            o = order(k, 0)
            for v in ('tsg', 'erp', 'le', 'x:aug-g|O'):
                Z, ex = view_in_order(k, v, o); print(k, v, 'exact recompute' if ex else 'cached rows', 'max |recomputed - cached| = %.2g' % np.abs(Z - feat(k, v)).max(), flush=True)
