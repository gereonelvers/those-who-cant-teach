"""Round 4, ORDER-ROBUST label-free scheme ("state-local v19").  Nothing uses the delivery index as time.
Replaces 'recent in time' by 'near in STATE', where the state of a window is its un-centred 38-58 Hz tangent-space vector
(class-poor, identifies the run of a window with ~80% accuracy):
  * balancing (teacher, package, final output):  q_t = (k0 u + P_t + sum of P over the K nearest previously delivered windows in state space) / (k0 + 1 + K)
    instead of the running mean over the last ~20 delivered windows;                                  out_t = P_t / q_t
  * student views: NO causal re-centring (un-centred features / training std); the kernel is centred on the delivered windows;
    optional: drop the top principal direction of the delivered windows (defl), or centre every delivered window on its K state neighbours (sc).
  * heads / co-teaching / gate exactly as shipped (track2.insession_r4_em.em_stream, retro=False); ramp by the count of delivered windows.
Orders: 0 chronological | 1-3 random permutation of each stream | 101-102 runs in random order, chronological inside a run (PROTEUS folds).
Upstream quantities are cached chronologically (p_AB, tri3 probabilities, raw gate): rows are permuted only.  SCH: student views are cached rows too."""
import numpy as np, sys, json, itertools, os
from multiprocessing import Pool
from track2.insession_r4_order import *
from track2.insession_r4_order import _DG2
from track2.insession_r4_em import em_stream, V18, V19
from track2.insession_r4_order2 import variant
from track2.insession_r4_state import state_view
from track2.insession_teacher_full import T as TT

def order_any(k, seed):
    if seed < 100: return order(k, seed)
    if k == 'SCH': return order(k, 0)
    out = []
    for j, idx in enumerate(streams(k)):
        r = run_ids(k)[idx]; u = list(dict.fromkeys(r.tolist())); rng = np.random.default_rng(7919 * seed + j)
        out.append(np.concatenate([idx[r == u[i]] for i in rng.permutation(len(u))]))
    return np.concatenate(out)

def bal_state(P, Gs, K=20, k0=3.0):
    n = len(P); out = np.empty_like(P); dg = np.diag(Gs); u = np.full(3, 1 / 3)
    for i in range(n):
        if i <= K: nb = np.arange(i)
        else: D = dg[:i] - 2 * Gs[i, :i]; nb = np.argpartition(D, K - 1)[:K]
        q = (k0 * u + P[i] + P[nb].sum(0)) / (k0 + 1 + len(nb)); r = P[i] / np.maximum(q, 1e-6); out[i] = r / r.sum()
    return out

def state_centre(G, Gs, K):
    """Gram of the windows after centring each on the mean of its K nearest state neighbours among ALL windows delivered before it or after it up to
    the current time is not causal for a fixed Gram; here: each window is centred on its K nearest state neighbours among the windows delivered BEFORE it
    (fixed at arrival, causal)."""
    n = len(G); M = np.eye(n); dg = np.diag(Gs)
    for i in range(1, n):
        if i <= K: nb = np.arange(i)
        else: D = dg[:i] - 2 * Gs[i, :i]; nb = np.argpartition(D, K - 1)[:K]
        M[i, nb] -= 1.0 / (len(nb) + 1); M[i, i] -= 1.0 / (len(nb) + 1)
    return M @ G @ M.T

def run_fold(k, seed, specs=V19, balmode='state', K=20, feats='raw', defl=0, sc=0, Tramp=90.0):
    d = base(k); o = order_any(k, seed); seg = d['seg'][o]; stp = float(d['bal_step']); p = d['p_AB'][o]; y = d['y'][o]; cell = d['cell'][o]
    z = np.load(C + '/gate-deep2.npz'); graw = (np.maximum(z['g_' + k], z['s_' + k]) * z['a_' + k])[o]; t3raw = nrm(TT(k, 'power' if k == 'SCH' else 'fused')[d['ite']][o])
    Xs = state_view(k, 'hi')[o] if balmode == 'state' or sc else None; lp = np.empty_like(p); out = np.empty_like(p); pos = 0
    for idx in [np.flatnonzero(seg == s) for s in dict.fromkeys(seg.tolist())]:
        Gs = Xs[idx] @ Xs[idx].T if Xs is not None else None
        B = (lambda P: bal_state(P, Gs, K)) if balmode == 'state' else (lambda P: balance(P, seg[idx], stp))
        t3 = nrm(B(t3raw[idx])); Pb = nrm(B(p[idx])); g = np.clip((np.cumsum(graw[idx]) / np.arange(1, len(idx) + 1) - 0.3) / 0.4, 0, 1); Tt = (1 - g[:, None]) * t3 + g[:, None] * Pb
        G = []
        for s in specs:
            exact_raw = (k != 'SCH') and not (s['view'].startswith('x:aug') and not os.path.exists(f'{C}/xraw-aug-g-{k}.npz'))
            X = variant(k, s['view'], o, feats if exact_raw else 'rows')[idx]; g_ = X @ X.T
            G.append(state_centre(g_, Gs, sc) if sc else g_)
        l = em_stream(G, np.log(p[idx]), Tt, g, [dict(s, defl=defl) for s in specs] if defl else specs, retro=False, T=Tramp); pm = np.exp(l - l.max(1, keepdims=True)); out[idx] = B(pm / pm.sum(1, keepdims=True))
    from sklearn.metrics import balanced_accuracy_score as bas
    return float(np.mean([100 * bas(y[cell == c], out[cell == c].argmax(1)) for c in np.unique(cell)]))

def _job(a):
    k, seed, name, kw = a; return (k, seed, name), run_fold(k, seed, **kw)

def table(cfgs, folds=S3, seeds=(0, 1, 2, 3, 101, 102), pool=None):
    ref = ref_per(); jobs = [(k, s, n, kw) for n, kw in cfgs.items() for k in folds for s in seeds]; R_ = dict(pool.imap_unordered(_job, jobs, chunksize=2)); res = {}
    for n in cfgs:
        row = {}
        for oname, ss in (('chronological', (0,)), ('shuffled', (1, 2, 3)), ('runs shuffled', (101, 102))):
            ss = [s for s in ss if s in seeds]
            if not ss: continue
            per = {k: float(np.mean([R_[(k, s, n)] for s in ss])) - ref[k] for k in folds}; r = {}
            if all(k in per for k in S3): dl = np.array([per[k] for k in S3]); r.update(allLOSO=round(float(dl.mean()), 2), easy=round(float(dl[[0, 1, 5, 6, 7, 8]].mean()), 2), per=dl.round(1).tolist())
            if 'SCH' in per: r.update(SCH=round(per['SCH'], 2), PK=round((per['S1k2'] + per['S1k3']) / 2, 2))
            row[oname] = r
        res[n] = row
        print('%-58s' % n + ' || '.join('%s all %+5.2f easy %+5.2f%s' % (o[:6], r.get('allLOSO', np.nan), r.get('easy', np.nan), (' SCH %+5.2f PK %+5.2f' % (r['SCH'], r['PK'])) if 'SCH' in r else '') for o, r in row.items())
              + ' | shuffled per person ' + ' '.join('%+3.0f' % v for v in row.get('shuffled', {}).get('per', [])), flush=True)
    return res

if __name__ == '__main__':
    cfgs = {'shipped v19 (ema balance, features re-centred in delivered order)': dict(balmode='ema', feats='ema'),
            'ema balance, un-centred features': dict(balmode='ema', feats='raw')}
    for K in (10, 20, 40): cfgs[f'STATE balance K={K}, un-centred features'] = dict(balmode='state', K=K, feats='raw')
    cfgs['STATE balance K=20, un-centred, drop top direction'] = dict(balmode='state', K=20, feats='raw', defl=1)
    cfgs['STATE balance K=20, un-centred, drop top 2'] = dict(balmode='state', K=20, feats='raw', defl=2)
    cfgs['STATE balance K=20, state-centred features (20)'] = dict(balmode='state', K=20, feats='raw', sc=20)
    cfgs['STATE balance K=20, state-centred (20) + drop top'] = dict(balmode='state', K=20, feats='raw', sc=20, defl=1)
    cfgs['STATE balance K=20, cached chrono-centred features'] = dict(balmode='state', K=20, feats='rows')
    with Pool(6) as pool: res = table(cfgs, pool=pool)
    json.dump(res, open(C + '/r4-robust-s3.json', 'w'), indent=1)
