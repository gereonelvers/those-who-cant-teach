"""Round 12: population features for a learned head metric.  For fold P (held-out person P), the head-input vectors of every OTHER person's windows
under fold P's own references (tangent-space reference and scaling fitted without P): 'tsg' / pool_sd (off-diagonal block = view O, diagonal block
= view D) and 'erp' / pool_sd (view E), with labels, person and session ids.  Label use is confined to the training people.
  python -m track2.insession_r12_pop          builds the ten caches (.cache/track2/bed/r12/pop-<P>.npz)"""
import os, sys, time
import numpy as np
from track2.insession_r12_lib import C12, PEOPLE, data
from track2.insession_r6_bed import view_feats, rows_of
from track2.insession_r7_fit import variant_weights

def masks(W):
    from track2 import proteus_submission as sub
    Do = sub._tri_mask(W['tsg_prior'].size, len(sub.TS_BANDS), 'diag'); return ~Do, Do

def pop(P):
    """{'O', 'D', 'E': (N, d) float32 of the other nine people, 'y', 'subj', 'sess', 'run', 'ctx'}"""
    fp = f'{C12}/pop-{P}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_package as pk
        X, meta, ch, sf = data(); W = variant_weights(P, 'perm2'); tr = np.flatnonzero(meta['subject'] != P); t0 = time.time()
        F = pk.raw_features(X[tr], sf, ('tsg', 'erp'), {'tsg': W['tsg_ts_ref']}); om, dm = masks(W); T = F['tsg'] / W['tsg_pool_sd'][0]
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, O=T[:, om].astype(np.float32), D=T[:, dm].astype(np.float32), E=(F['erp'] / W['erp_pool_sd'][0]).astype(np.float32), y=meta['y'][tr], subj=meta['subject'][tr],
                                                  sess=meta['session'][tr], run=np.asarray(meta['run'][tr]).astype(int), ctx=meta['context'][tr]); os.replace(tmp, fp)
        print(f'[r12 pop] {P}: {len(tr)} windows, {time.time() - t0:.0f}s', flush=True)
    return np.load(fp)

def own(P):
    """the held-out person's own head inputs in canonical row order (index with a stream's 'loc'): {'O', 'D', 'E'} float64; checked against round 10's Gram matrices."""
    W = variant_weights(P, 'perm2'); F = view_feats(P); om, dm = masks(W); T = F['tsg'][:].astype(np.float64) / W['tsg_pool_sd'][0]
    return dict(O=T[:, om], D=T[:, dm], E=F['erp'][:].astype(np.float64) / W['erp_pool_sd'][0])

def _build(P): pop(P)

if __name__ == '__main__':
    from multiprocessing import Pool
    from track2.insession_r10_lib import static
    with Pool(int(os.environ.get('R12_PROCS', 3))) as pool: pool.map(_build, sys.argv[1:] or PEOPLE)
    for P in (sys.argv[1:] or PEOPLE)[:2]:
        Z = own(P); st = static(P); print(P, 'own features vs round-10 Gram matrices: max relative difference', {v: float(np.abs(Z[v] @ Z[v].T - st['G_' + v]).max() / np.abs(st['G_' + v]).max()) for v in 'ODE'})
