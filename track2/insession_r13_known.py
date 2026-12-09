"""Round 13 safety check: the population metric for the head kernels of O / D / E (low-rank within-class scatter, see insession_r13_metric) on
RECOGNISED people, replayed on the recordings of the real split packages S1k2 (one released session of P04 / P10 known, later sessions tested)
and S1k3 (two known).  Here the metric is learned on everything the split's package was fitted on, which INCLUDES the tested person's released
session(s), as it would in a shipped package.  Variants: plain bed kernels (control), metric always on, metric x (1 - g) (off for recognised
streams; g = the heads' recognition gate).
  python -m track2.insession_r13_known"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
from track2.insession_r13_lib import *
RANK, WC = 32, 10.0
_K = {}

def split_grams(split):
    """{'rows': test rows, 'Gb' / 'Gw': {view: Gram of the split's test windows, plain / under the rank-32 metric}}"""
    fp = f'{C13}/known-{split}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_package as pk
        from track2 import insession_r7_bed as kb
        from track2.insession_r7_fit import variant_weights
        from track2.insession_r12_pop import masks
        X, meta, ch, sf = kb.data(); W = variant_weights(split, 'perm2'); te = kb.test_rows(split); m = np.ones(len(meta['y']), bool); m[te] = False; tr = np.flatnonzero(m); om, dm = masks(W)
        F = pk.raw_features(X[tr], sf, ('tsg', 'erp'), {'tsg': W['tsg_ts_ref']}); T = F['tsg'] / W['tsg_pool_sd'][0]; Rv = dict(O=T[:, om], D=T[:, dm], E=F['erp'] / W['erp_pool_sd'][0])
        Fo = kb.feats_split(split); To = Fo['tsg'][:].astype(np.float64) / W['tsg_pool_sd'][0]; Zo = dict(O=To[:, om], D=To[:, dm], E=Fo['erp'][:].astype(np.float64) / W['erp_pool_sd'][0])
        g = np.unique(np.array([f'{a}|{b}|{c}' for a, b, c in zip(meta['subject'][tr], meta['session'][tr], meta['y'][tr])]), return_inverse=True)[1]; out = dict(rows=te)
        for v in 'ODE':
            R = Rv[v].astype(np.float64)
            for k in np.unique(g): R[g == k] -= R[g == k].mean(0)
            G = R @ R.T; ev, U = np.linalg.eigh(G); ev, U = ev[-RANK:], U[:, -RANK:]; ZRU = Zo[v] @ R.T @ U; lam = WC * np.trace(G) / len(G); out['Gb_' + v] = Zo[v] @ Zo[v].T; out['Gw_' + v] = out['Gb_' + v] - (ZRU / (ev + lam)) @ ZRU.T
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    if split not in _K: _K[split] = dict(np.load(fp))
    return _K[split]

VAR = {'v26': {}, 'CONTROL: plain bed kernels': dict(src='Gb'), 'metric on': dict(src='Gw'), 'metric x (1 - g)': dict(src='Gw', gg=True)}

def job(a):
    split, mode, seed, name = a; z = split_grams(split); pos = {g: i for i, g in enumerate(z['rows'])}; outs = []; ss = sessions(split, mode, seed)
    for s in ss:
        kw = dict(REC); v = VAR[name]
        if v:
            loc = np.array([pos[g] for g in s['rows']]); ix = np.ix_(loc, loc); kw['gmix'] = dict(G={k: z[f"{v['src']}_{k}"][ix] for k in 'ODE'}, w=1.0, gg=v.get('gg', False))
        outs.append(engine13(s, **kw)[0])
    rows = np.concatenate([s['rows'] for s in ss]); return a, score(rows, np.concatenate(outs))[0], float(np.mean([s['gate'].mean() for s in ss]))

if __name__ == '__main__':
    for sp in KNOWN:
        z = split_grams(sp); s = sessions(sp, 'shuffle', 0)[0]; pos = {g: i for i, g in enumerate(z['rows'])}; loc = np.array([pos[g] for g in s['rows']])
        print(sp, 'bed kernels vs recorded kernels of the real split package (first session), correlation:', {v: round(float(np.corrcoef(z['Gb_' + v][np.ix_(loc, loc)].ravel(), s['G'][v].ravel())[0, 1]), 5) for v in 'ODE'}, flush=True)
    jobs = [(sp, m, sd, n) for sp in KNOWN for (m, sd) in ALL for n in VAR if have(sp, m, sd)]
    with Pool(4) as pool: R = {a: (sc, g) for a, sc, g in pool.imap_unordered(job, jobs)}
    out = {}
    for sp in KNOWN:
        print(f'RECOGNISED {sp} (mean raw gate {np.mean([g for a, (sc, g) in R.items() if a[0] == sp]):.2f}): ' + ' | '.join(k[:6] for k in ORDERS) + ' || change vs v26')
        for n in VAR:
            mean = {k: float(np.mean([R[(sp, m, sd, n)][0] for m, sd in os_])) for k, os_ in ORDERS.items()}; ref = {k: float(np.mean([R[(sp, m, sd, 'v26')][0] for m, sd in os_])) for k, os_ in ORDERS.items()}
            out.setdefault(sp, {})[n] = {k: dict(mean=round(mean[k], 2), change=round(mean[k] - ref[k], 2)) for k in ORDERS}
            print('  %-30s %s || %s' % (n, ' | '.join('%5.2f' % mean[k] for k in ORDERS), ' | '.join('%+5.2f' % (mean[k] - ref[k]) for k in ORDERS)), flush=True)
    json.dump(out, open(C13 + '/known.json', 'w'), indent=1)
