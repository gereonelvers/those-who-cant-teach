"""Round 4, delivery order, part 2 (S3 folds): WHY the heads lose under shuffled delivery, and label-free repairs.
Feature variants of every student view (suffix after '#'):
  rows : the cached chronologically re-centred view, rows permuted            (isolates the head's own order dependence)
  ema  : causal running-mean re-centring recomputed in the DELIVERED order    (what the shipped feature code would do; = cached when chronological)
  raw  : no causal re-centring at all ((F - training mean) / training std); the kernel is centred on the delivered windows anyway
  run  : ORACLE TIME INFORMATION: each window minus the mean of the already delivered windows of its true run (shrunk to the stream mean)
Kernel options on 'raw': defl k (drop the top-k principal directions of the delivered windows), pw (spectrum ^ pw).
Rows: ORACLE true labels (v19 set, product) and LABEL-FREE (v19 co-taught, tri3 teacher re-balanced in the delivered order)."""
import numpy as np, sys, json
from multiprocessing import Pool
from track2.insession_r4_order import *
from track2.insession_r4_order import _DG2
from track2.insession_r4_em import em_stream, V19
from track2.insession_r4_order_eval import s2_out
SRC = {'tsgO': 'tsg', 'tsgD': 'tsg', 'erp': 'erp', 'x:aug-g|O': 'aug'}

def variant(k, name, o, var):
    if var == 'rows': return feat(k, name)[o]
    if var == 'ema': return view_in_order(k, name, o)[0]
    F, prior, mu, sd = raw_view(k, SRC[name]); X = F[o] - prior
    if var == 'run':
        run = run_ids(k)[o]; tot = np.zeros(X.shape[1]); acc = {}; cnt = {}; out = np.empty_like(X)
        for i in range(len(X)):
            tot += X[i]; r = run[i]; acc[r] = acc.get(r, 0) + X[i]; cnt[r] = cnt.get(r, 0) + 1; out[i] = X[i] - (acc[r] + 2.0 * tot / (i + 1)) / (cnt[r] + 2.0)
        X = out
    Z = X / sd
    return Z[:, ~L4._DG] if name == 'tsgO' else Z[:, L4._DG] if name == 'tsgD' else Z[:, ~_DG2] if name == 'x:aug-g|O' else Z

def job(a):
    k, seed, var, kopt, oracle = a; key = vfold(k, seed); o = order(k, seed); specs = []
    for s in V19:
        nm = f"{s['view']}#{var}"
        if (key, nm) not in L4._F: L4._F[(key, nm)] = np.ascontiguousarray(variant(k, s['view'], o, var))
        specs.append(dict(s, view=nm, **kopt))
    out = engine(key, specs, targets='true', T=0, min_n=6) if oracle else s2_out(key, specs, retro=False)
    return (k, seed, var, json.dumps(kopt), oracle), fold_score(key, out)

if __name__ == '__main__':
    ref = ref_per(); rows = [(v, {}) for v in ('rows', 'ema', 'raw', 'run')] + [('raw', dict(defl=d)) for d in (1, 2, 4, 8)] + [('raw', dict(pw=p)) for p in (0.5, 0.25)] + [('raw', dict(defl=2, pw=0.5)), ('ema', dict(defl=2)), ('ema', dict(pw=0.5))]
    jobs = [(k, s, v, ko, orc) for v, ko in rows for orc in (True, False) for k in S3 for s in (0, 1, 2, 3)]
    with Pool(6) as pool: R_ = dict(pool.imap_unordered(job, jobs, chunksize=2))
    res = {}
    for orc in (True, False):
        print('\n' + ('ORACLE (true labels), v19 head set, product' if orc else 'LABEL-FREE v19 co-taught (tri3 teacher)') + ': allLOSO chronological | shuffled mean of 3 (per seed) | per person shuffled')
        for v, ko in rows:
            c = np.array([R_[(k, 0, v, json.dumps(ko), orc)] - ref[k] for k in S3]); sh = np.mean([[R_[(k, s, v, json.dumps(ko), orc)] - ref[k] for k in S3] for s in (1, 2, 3)], 0)
            ps = [np.mean([R_[(k, s, v, json.dumps(ko), orc)] - ref[k] for k in S3]) for s in (1, 2, 3)]
            res[f"{'oracle' if orc else 'label-free'} | {v} {ko}"] = dict(chronological=round(float(c.mean()), 2), shuffled=round(float(sh.mean()), 2), shuffled_easy=round(float(sh[[0, 1, 5, 6, 7, 8]].mean()), 2), shuffled_per=sh.round(1).tolist())
            print('  features %-5s %-22s chrono %+6.2f | shuffled %+6.2f (%s) easy %+5.2f | %s' % (v, ko or '', c.mean(), sh.mean(), ' '.join('%+.1f' % x for x in ps), sh[[0, 1, 5, 6, 7, 8]].mean(), ' '.join('%+3.0f' % x for x in sh)), flush=True)
    OUT = R + '/reports/track2/insession-search-r4.json'; full = json.load(open(OUT)); full['delivery order, part 2: feature re-centring variants and kernel repairs (S3)'] = res; json.dump(full, open(OUT, 'w'), indent=1)
