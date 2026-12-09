"""Round 12, step 3: CAUSAL check of the candidates inside the full product (base x heads) on the decomposed ten-stranger bed, through round 10's
engine (track2/insession_r10_engine: the code behind round 10's tables; every answer uses the current and earlier windows only).
References on this benchmark: 'current' = the v24 / v25 heads (round 10 "F8"), 'BOUND' = the same heads given the true labels of the earlier
windows, 'base' = the package blend with its own balancing.  `check` compares the three with round 10's stored results.
Candidates (the ones with the best transductive numbers in insession_r12_trans; none was clearly ahead there):
  gamma       target sharpening 2 / 8 instead of 4 (confidence-weighted targets)
  white-c     head kernels of O / D / E under a metric learned on the other nine people: K = Z (S_w + c t I)^-1 Z', S_w = within-class,
              within-session scatter of the training people's head inputs (track2/insession_r12_pop), t = its mean eigenvalue scale
  src         an eighth head on the read-outs of the nine source-person classifiers of the package (270 numbers per window)
  loo3        three teaching rounds with leave-one-out re-scoring (round 10's variant, for reference)
  consensus EM / ridge selection / confident-learning pruning: through insession_r12_engine (same design, pluggable labeller)
  python -m track2.insession_r12_run check | run"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_r12_lib import *
from track2.insession_r10_run import jkey, load as load10
STORE = C12 + '/results.jsonl'
VAR = {'current': dict(F8), 'BOUND true labels (seven views)': dict(ORACLE), 'BOUND true labels (covariance views)': dict(ORACLE4), 'base': None,
       'gamma 2': dict(F8, gamma=2.0, xgamma=2.0), 'gamma 8': dict(F8, gamma=8.0, xgamma=8.0), 'gamma 2, covariance heads only': dict(F8, gamma=2.0),
       'loo3': dict(F8, co='loo', rounds=3),
       'white-3': dict(F8, _white=3.0), 'white-10': dict(F8, _white=10.0), 'white-30': dict(F8, _white=30.0), 'white-10 + gamma 2': dict(F8, _white=10.0, gamma=2.0, xgamma=2.0),
       'src (ridge 1, exponent 0.3)': dict(F8, _src=(1.0, 0.3)), 'src (ridge 1, exponent 0.15)': dict(F8, _src=(1.0, 0.15)),
       'BOUND true labels + white-10': dict(ORACLE, _white=10.0),
       # labellers through the round-12 engine (insession_r12_engine: one labelling Q of the earlier windows, then all seven heads fitted to it)
       'Q = teacher targets (one round, control)': dict(_learner='teacher'), 'consensus EM, 2 rounds': dict(_learner='em-2'), 'consensus EM, 3 rounds': dict(_learner='em-3'),
       'label-free ridge selection': dict(_learner='ridge'), 'confident learning: prune 20 %': dict(_learner='prune-20'), 'confident learning: prune 35 %': dict(_learner='prune-35'),
       # ORACLE SIMULATIONS (labels used to build the teacher): what a teacher of a given accuracy is worth when its errors are independent of the features
       **{f'SIM teacher {int(100 * a)} %, independent errors': dict(F8, _synth=a) for a in (0.5, 0.6, 0.7, 0.8, 0.9)},
       'SIM teacher with each stream\'s real confusion matrix, independent errors': dict(F8, _synth='conf')}
SIM = [n for n in VAR if n.startswith('SIM')]

def synth(s, a, seed):
    """synthetic teacher posterior (0.8 on its label): label = truth with probability a, else one of the other two (a float), or drawn from the
    confusion matrix of the real, stream-balanced teacher (a 'conf'); independent of the features either way."""
    y = s['y']; n = len(y); rng = np.random.default_rng(seed)
    if a == 'conf':
        tl = bal_session(s['t3']).argmax(1); C = np.array([[((y == i) & (tl == j)).sum() for j in range(3)] for i in range(3)], float) + 1e-9; C /= C.sum(1, keepdims=True); lab = np.array([rng.choice(3, p=C[i]) for i in y])
    else: lab = np.where(rng.random(n) < a, y, (y + rng.integers(1, 3, n)) % 3)
    return np.full((n, 3), 0.1) + 0.7 * np.eye(3)[lab]
R10 = {'current': 'F8: X heads + un-scaled state + detector-gated retro balance', 'BOUND true labels (seven views)': 'ORACLE v22 heads + tri3 feats, un-scaled state', 'base': 'base'}
_W = {}

def white(P, c):
    """person-wide whitened Gram matrices {'O', 'D', 'E'} of the held-out person (canonical row order)."""
    fp = f'{C12}/white-{P}.npz'
    if not os.path.exists(fp):
        from track2.insession_r12_pop import pop, own
        z = pop(P); Zo = own(P); g = np.unique(np.array([f'{a}|{b}|{c_}' for a, b, c_ in zip(z['subj'], z['sess'], z['y'])]), return_inverse=True)[1]; out = {}
        for v in 'ODE':
            Rw = z[v].astype(np.float64)
            for k in np.unique(g): Rw[g == k] -= Rw[g == k].mean(0)
            G = Rw @ Rw.T; ev, U = np.linalg.eigh(G); ZR = Zo[v] @ Rw.T @ U; out[f'{v}_ZZ'] = Zo[v] @ Zo[v].T; out[f'{v}_ZRU'] = ZR; out[f'{v}_ev'] = ev; out[f'{v}_tau'] = np.array(np.trace(G) / len(G))
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    if P not in _W: _W[P] = dict(np.load(fp))
    z = _W[P]; return {v: z[f'{v}_ZZ'] - (z[f'{v}_ZRU'] / (z[f'{v}_ev'] + c * z[f'{v}_tau'])) @ z[f'{v}_ZRU'].T for v in 'ODE'}

def src_gram(P):
    """Gram matrix of the source-person read-outs (logits of the package's nine per-person heads on its ten views; stateless, no running mean)."""
    if ('src', P) not in _W:
        from track2.insession_r6_bed import view_feats, VIEWS as PV
        from track2.insession_r7_fit import variant_weights
        W = variant_weights(P, 'perm2'); F = view_feats(P); U = []
        for b in PV:
            x = F[b][:].astype(np.float64); U.append((np.einsum('nhd,hkd->nhk', (x[:, None, :] - W[f'{b}_head_mu'][None]) / W[f'{b}_head_sd'][None], W[f'{b}_head_coef']) + W[f'{b}_head_b'][None]).reshape(len(x), -1))
        U = np.concatenate(U, 1); _W[('src', P)] = U @ U.T
    return _W[('src', P)]

def _job(j):
    P, order, name = j; kw = VAR[name]; ss = streams(P, order); t0 = time.time()
    if kw is None: outs = [base_out(s['p']) for s in ss]
    else:
        kw = dict(kw); c = kw.pop('_white', None); src = kw.pop('_src', None); sy = kw.pop('_synth', None)
        if sy is not None:
            for j, s in enumerate(ss): s['t3'] = synth(s, sy, 1000 * int(P[1:]) + 37 * j + sum(map(ord, order)))
        if c is not None:
            Gw = white(P, c)
            for s in ss: s['G'].update({v: Gw[v][np.ix_(s['loc'], s['loc'])] for v in 'ODE'})
        if src is not None:
            Gs = src_gram(P); kw['spec'] = {**V22, 'U': src}
            for s in ss: s['G']['U'] = Gs[np.ix_(s['loc'], s['loc'])]
        if '_learner' in kw:
            from track2.insession_r12_engine import engine12
            outs = [engine12(s, learner=kw['_learner']) for s in ss]
        else: outs = [engine(s, **kw)[0] for s in ss]
    rows = np.concatenate([s['rows'] for s in ss]); out = np.concatenate(outs); y = np.concatenate([s['y'] for s in ss]); pos = np.concatenate([np.arange(len(s['rows'])) for s in ss]); ok = out.argmax(1) == y
    return json.dumps([P, order, name]), dict(cells=cells(rows, out), bins=[[int(ok[(pos >= a) & (pos < b)].sum()), int(((pos >= a) & (pos < b)).sum())] for a, b in BINS], sec=round(time.time() - t0, 2))

def load():
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try: d = json.loads(line); done[d['key']] = d['res']
            except Exception: pass
    return done

def run(names, orders):
    done = load(); todo = [(P, o, n) for n in names for o in orders for P in PEOPLE if json.dumps([P, o, n]) not in done]; t0 = time.time()
    if todo:
        with Pool(int(os.environ.get('R12_PROCS', 5))) as pool, open(STORE, 'a') as f:
            for k, res in pool.imap_unordered(_job, todo, chunksize=4): f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
        print(f'[r12] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def per(done, name, orders=ORDERS15):
    """{order kind: (draws x people) person scores}"""
    return {kind: np.array([[np.mean(list(done[json.dumps([P, o, name])]['cells'].values())) for P in PEOPLE] for o in os_]) for kind, os_ in orders.items()}

def bins(done, name, kind='random permutation', orders=ORDERS15):
    b = np.sum([[done[json.dumps([P, o, name])]['bins'] for P in PEOPLE] for o in orders[kind]], (0, 1)); return 100 * b[:, 0] / b[:, 1]

def summary(done, names, ref='current', orders=ORDERS15):
    hi = [PEOPLE.index(p) for p in HARD]; ei = [PEOPLE.index(p) for p in EASY5]; R = per(done, ref, orders); out = {}
    print('%-40s %s || gain over current: %s | hard5 / easy5 (random) | people up (random) | sd of the gain over random draws | per person (random) %s' % ('', ' | '.join(k[:6] for k in orders), ' | '.join(k[:6] for k in orders), ' '.join(PEOPLE)))
    for n in names:
        r = per(done, n, orders); g = {k: r[k].mean() - R[k].mean() for k in orders}; dp = (r['random permutation'] - R['random permutation']).mean(0); gd = (r['random permutation'] - R['random permutation']).mean(1)
        out[n] = dict(mean={k: float(r[k].mean()) for k in orders}, gain={k: float(g[k]) for k in orders}, per_person_random=r['random permutation'].mean(0).round(2).tolist(), gain_per_person_random=dp.round(2).tolist(), gain_hard_random=float(dp[hi].mean()), gain_easy_random=float(dp[ei].mean()),
                      people_up_random=int((dp > 0.05).sum()), sd_gain_over_random_draws=float(gd.std()), se_gain_random=float(gd.std() / np.sqrt(len(gd))), by_position_random=bins(done, n, orders=orders).round(1).tolist())
        print('%-40s %s || %s | %+5.2f / %+5.2f | %2d/10 | %.2f | %s' % (n[:40], ' | '.join('%5.2f' % r[k].mean() for k in orders), ' | '.join('%+5.2f' % g[k] for k in orders), dp[hi].mean(), dp[ei].mean(), (dp > 0.05).sum(), gd.std(), ' '.join('%+5.1f' % v for v in dp)), flush=True)
    return out

def nested(done, names, ref='current', orders=ORDERS15):
    """leave-one-person-out selection among `names` and the reference, by the worst order on the other nine people."""
    cand = [ref] + [n for n in names if n != ref]; M = np.array([[per(done, n, orders)[k].mean(0) for k in orders] for n in cand]); vals = np.zeros((len(orders), 10)); picks = []
    for i in range(10):
        j = int(np.delete(M, i, 2).mean(2).min(1).argmax()); picks.append(cand[j]); vals[:, i] = M[j, :, i]
    return dict(gain=dict(zip(orders, (vals.mean(1) - M[0].mean(1)).round(2).tolist())), picks={n: picks.count(n) for n in sorted(set(picks))})

if __name__ == '__main__':
    cmd = sys.argv[1]; allo = [o for v in ORDERS15.values() for o in v]
    if cmd == 'check':
        d10 = load10(); done = run(list(R10), allo); worst = {}
        for n, n10 in R10.items(): worst[n] = max(abs(done[json.dumps([P, o, n])]['cells'][c] - v) for P in PEOPLE for o in allo for c, v in d10[jkey(P, o, 'a', n10)]['cells'].items())
        print('max |this benchmark - round 10 store| over every cell, 10 people x 22 orders:', worst)
        for n in R10:
            r = per(done, n); print('%-34s %s | per person (random, 15 draws): %s' % (n, ' / '.join('%.2f' % r[k].mean() for k in ORDERS15), ' '.join('%.1f' % v for v in r['random permutation'].mean(0))))
    else:
        names = [n for n in VAR]; done = run(names, allo); cands = [n for n in names if 'BOUND' not in n and n not in ('current', 'base') and n not in SIM]
        res = summary(done, ['base', 'current'] + cands + [n for n in names if 'BOUND' in n] + SIM); nst = nested(done, cands); print('nested (leave-one-person-out choice among the candidates and the current design, by the worst order on the other nine):', nst)
        json.dump(dict(table=res, nested=nst), open(C12 + '/causal.json', 'w'), indent=1)
