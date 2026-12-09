"""Round 4: every Stage-1 (ORACLE) and Stage-2 (label-free) result under (i) chronological delivery and (ii) a random permutation of
each stream's windows (seeds 1-3, mean).  Deltas are against the fixed chronological gated-v15-cal reference; 'package (same order)'
is the cached package output re-balanced in the delivered order.  See track2/insession_r4_order.py for what is and is not recomputed.
  python -m track2.insession_r4_order_eval  -> 'delivery order' block of reports/track2/insession-search-r4.json"""
import numpy as np, sys, json
from multiprocessing import Pool
from track2.insession_r4_order import *
from track2.insession_r4_em import em_stream, V18, V19
from track2.insession_urn import urn_filter
S = lambda v, lam, a, sh=0.75: dict(view=v, lam=lam, a=a, sh=sh)
OD = [S('tsgO', 0.1, 1.0), S('tsgD', 0.3, 0.3)]; DEEP = [S('p:osc', 0.3, 0.2, 1.0), S('p:sh', 0.3, 0.1, 1.0), S('p:slow', 1.0, 0.1, 1.0)]
ORACLE = {'ORACLE O D, product': (OD, dict(T=0, min_n=6)), 'ORACLE v19 set, product': (V19, dict(T=0, min_n=6)), 'ORACLE v19 set, LOO-stack': (V19, dict(T=0, min_n=6, mode='stack', rho=3.0, fit_from=18)),
          'ORACLE v19 + tri3 features, product': (V19 + DEEP, dict(T=0, min_n=6)), 'ORACLE v19 + tri3 features, LOO-stack': (V19 + DEEP, dict(T=0, min_n=6, mode='stack', rho=3.0, fit_from=18))}
S2 = {'package (same order)': None, 'v18 (O D) co-taught': (V18, dict(retro=False)), 'v19 (O D A E) co-taught': (V19, dict(retro=False)), 'v19, ramp 45': (V19, dict(retro=False, T=45.0)),
      'v19, retrospective relabelling, 3 rounds': (V19, dict(retro=True, rounds=3)), 'v19 + global urn (n/3 per class, tau 1)': (V19, dict(retro=False, urn=('n3', 1.0))),
      'v19 + global urn (n/3 per class, tau 3)': (V19, dict(retro=False, urn=('n3', 3.0))), 'v19 + global urn (66 per class, tau 3)': (V19, dict(retro=False, urn=(66, 3.0)))}

def s2_out(key, specs, urn=None, **kw):
    d = base(key); Tt = teacher(key, 'gated:cum'); gm = gate(key, 'cum'); lpk = np.log(d['p_AB']); lp = np.empty_like(lpk); Pb = np.log(nrm(d['P_AB']))
    for idx in streams(key):
        lp[idx] = em_stream([gram(key, s['view'])[np.ix_(idx, idx)] for s in specs], lpk[idx], Tt[idx], gm[idx], specs, Pbal=Pb[idx], **kw)
    p = np.exp(lp - lp.max(1, keepdims=True)); out = balance(p / p.sum(1, keepdims=True), d['seg'], float(d['bal_step']))
    if urn:
        for idx in streams(key): out[idx] = urn_filter(out[idx], int(np.ceil(len(idx) / 3)) if urn[0] == 'n3' else urn[0], urn[1], 0.05)
    return out

def job(a):
    k, seed, tag = a
    if tag in ORACLE:
        specs, kw = ORACLE[tag]; key = vfold(k, seed, [s['view'] for s in specs]); out = engine(key, specs, targets='true', **kw)
    elif S2[tag] is None: key = vfold(k, seed); out = base(key)['P_AB']
    else:
        specs, kw = S2[tag]; key = vfold(k, seed, [s['view'] for s in specs]); out = s2_out(key, specs, **kw)
    d = base(key); ok = out.argmax(1) == d['y']; pk = d['P_AB'].argmax(1) == d['y']; b = []
    if k.startswith('S3-'): b = [100 * float(ok[lo:hi].mean() - pk[lo:hi].mean()) for lo, hi in BINS]
    return (k, seed, tag), fold_score(key, out), b

if __name__ == '__main__':
    ref = ref_per(); REF = proxies_from_per(ref); seeds = (0, 1, 2, 3)
    jobs = [(k, s, t) for t in ORACLE for k in S3 for s in seeds] + [(k, s, t) for t in S2 for k in FOLDS for s in seeds]
    with Pool(6) as pool: R_ = {a: (sc, b) for a, sc, b in pool.imap_unordered(job, jobs, chunksize=2)}
    res = {}
    for tag in list(ORACLE) + list(S2):
        row = {}
        for name, ss in (('chronological', (0,)), ('shuffled (mean of 3)', (1, 2, 3))):
            dl = np.mean([[R_[(k, s, tag)][0] - ref[k] for k in S3] for s in ss], 0); r = dict(allLOSO=round(float(dl.mean()), 2), easy=round(float(dl[[0, 1, 5, 6, 7, 8]].mean()), 2), per=dl.round(1).tolist(),
                 bins=np.mean([[R_[(k, s, tag)][1] for k in S3] for s in ss], (0, 1)).round(1).tolist(), per_seed=[round(float(np.mean([R_[(k, s, tag)][0] - ref[k] for k in S3])), 2) for s in ss])
            if tag in S2:
                r['SCH'] = round(float(np.mean([R_[('SCH', s, tag)][0] - ref['SCH'] for s in ss])), 2)
                r['PK'] = round(float(np.mean([(R_[('S1k2', s, tag)][0] - ref['S1k2'] + R_[('S1k3', s, tag)][0] - ref['S1k3']) / 2 for s in ss])), 2)
            row[name] = r
            print('%-44s %-21s all %+6.2f easy %+5.2f%s | %s | bins %s%s' % (tag, name, r['allLOSO'], r['easy'], (' SCH %+5.2f PK %+5.2f' % (r['SCH'], r['PK'])) if 'SCH' in r else '', ' '.join('%+3.0f' % v for v in dl),
                  ' '.join('%+.0f' % v for v in r['bins']), ('  seeds ' + ' '.join('%+.2f' % v for v in r['per_seed'])) if len(ss) > 1 else ''), flush=True)
        res[tag] = row
    OUT = R + '/reports/track2/insession-search-r4.json'; full = json.load(open(OUT)); full['delivery order (chronological vs random permutation of each stream)'] = res; json.dump(full, open(OUT, 'w'), indent=1)
