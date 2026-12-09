"""Round 5 library: order-robust in-session heads with a selectable balancing rule, state proxy and ORDER DETECTOR; four delivery orders.

Orders (seed): 0 chronological | 1-3 random permutation of each stream | 101-103 runs in random order, chronological inside |
               200 runs grouped by task name (task, run, time) -- PROTEUS folds; SCH has one run per stream, so 101+ / 200 = chronological there.
State distance between two delivered windows: sum over the chosen state views of ||x_s - x_t||^2 / dim (un-centred, training-scaled vectors).
ORDER DETECTOR (label-free, causal): for each new window i >= 3, r_i = fraction of the earlier windows that are CLOSER to i (detector distance)
  than the window delivered just before it.  Under any delivery order that is exchangeable (random permutation) r_i is uniform on [0, 1);
  z_i = sum_j<=i (0.5 - r_j) / sqrt(n / 12) is then ~ N(0, 1).  Temporal coherence of the delivery order makes z grow like sqrt(n).
  w_i = clip((z_i - z0) / (z1 - z0), 0, 1)  = weight of the TIME-local prior.
Balancing rules (teacher, package, output; same plan for all three):
  'ema'   q = deployed running mean (step 0.05)                 'state'  q = (k0 u + P_i + sum over K nearest earlier windows in state space) / (k0 + 1 + K)
  'blend' q = w_i q_ema + (1 - w_i) q_state                     'joint'  K nearest in  D_state / median + beta * w_i * (i - s) / K
Upstream caveat as in round 4 (p_AB, tri3 probabilities, raw gate: cached chronologically, rows permuted)."""
import numpy as np, os, json
from track2.insession_r4_order import *
from track2.insession_r4_em import em_stream, V18, V19
from track2.insession_r4_order2 import variant
from track2.insession_teacher_full import T as TT
ORDERS = {'chronological': (0,), 'random': (1, 2, 3), 'runs shuffled': (101, 102, 103), 'task-grouped': (200,)}
_meta = {}

def _pm():
    if not _meta:
        w = np.load(R + '/data/track2/official/proteus_windows_uv.npz'); _meta.update(task=w['task'], run=w['run'])
    return _meta

def order5(k, seed):
    if seed < 100 or k == 'SCH': return order(k, seed if seed < 100 else 0)
    m = _pm(); ite = base(k)['ite']; out = []
    for j, idx in enumerate(streams(k)):
        r = m['run'][ite[idx]]; t = m['task'][ite[idx]]; u = list(dict.fromkeys(r.tolist()))
        if seed == 200: u = sorted(u, key=lambda x: (str(t[r == x][0]), x))
        else: u = [u[i] for i in np.random.default_rng(7919 * seed + j).permutation(len(u))]
        out.append(np.concatenate([idx[r == x] for x in u]))
    return np.concatenate(out)

_SV = {}
def sview(k, name):
    """un-centred, training-scaled state candidates: hi (38-58 Hz) hiD hiO | lo (1-4 Hz) | wide<digits> (bands of 1-4,4-8,8-13,13-20,20-30,30-45,45-58)
    | tsg tsgD erp le pow (feats_uv; not SCH)."""
    if (k, name) not in _SV:
        iu = np.triu_indices(41); dg = iu[0] == iu[1]
        if name in ('hi', 'hiD', 'hiO', 'lo'):
            z = np.load(f'{C}/xraw-{name[:2]}-g-{k}.npz'); X = (z['T'].astype(np.float64) - z['prior']) / z['sd']
            if name == 'hiD': X = X[:, dg]
            if name == 'hiO': X = X[:, ~dg]
        elif name.startswith('wide'):
            z = np.load(f'{C}/xraw-wide-g-{k}.npz'); X = ((z['T'].astype(np.float64) - z['prior']) / z['sd']).reshape(-1, 7, 861)[:, [int(c) - 1 for c in name[4:]]].reshape(len(z['T']), -1)
        elif name == 'wD':
            z = np.load(f'{C}/xraw-wide-g-{k}.npz'); X = ((z['T'].astype(np.float64) - z['prior']) / z['sd'])[:, np.tile(dg, 7)]
        elif k == 'SCH': X = feat(k, name)          # harness limitation: no un-centred classical views cached for the Scherer fold (cached chronologically centred rows)
        else:
            F, prior, mu, sd = raw_view(k, 'tsg' if name == 'tsgD' else name); X = (F - prior) / sd
            if name == 'tsgD': X = X[:, L4._DG]
        _SV[(k, name)] = X
    return _SV[(k, name)]

def sqdist(k, names, rows):
    D = 0.0
    for nm in names:
        X = sview(k, nm)[rows]; g = X @ X.T; d = np.diag(g); D = D + (d[:, None] + d[None] - 2 * g) / X.shape[1]
    return D

def detector(Dd, z0=2.0, z1=4.0, lag=1):
    n = len(Dd); z = np.zeros(n); S = 0.0; m = 0
    for i in range(3, n):
        r = (Dd[i, :i] < Dd[i, i - 1]).sum() / (i - 1.0); S += 0.5 - r - 0.5 / (i - 1.0) * 0; m += 1; z[i] = S / np.sqrt(m / 12.0)
    return z, np.clip((z - z0) / (z1 - z0), 0, 1)

def plan(Ds, w, K=10, joint=0.0):
    n = len(Ds); nb = []
    for i in range(n):
        if i <= K: nb.append(np.arange(i)); continue
        d = Ds[i, :i]
        if joint: d = d / np.median(d) + joint * w[i] * (i - np.arange(i)) / K
        nb.append(np.argpartition(d, K - 1)[:K])
    return nb

def bal(P, mode, nb, w, step, k0=3.0):
    if mode == 'none': return P
    n = len(P); out = np.empty_like(P); u = np.full(3, 1 / 3); qt = u.copy()
    for i in range(n):
        qt = qt + max(1.0 / (3.0 + i + 1), step) * (P[i] - qt)
        if mode != 'ema':
            qs = (k0 * u + P[i] + P[nb[i]].sum(0)) / (k0 + 1 + len(nb[i])); q = qs if mode in ('state', 'joint') else w[i] * qt + (1 - w[i]) * qs
        else: q = qt
        r = P[i] / np.maximum(q, 1e-6); out[i] = r / r.sum()
    return out

DEF = dict(specs=V19, bal='blend', K=10, k0=3.0, state=('hi',), det=('hi',), z0=2.0, z1=4.0, joint=0.0, feats='raw', T=90.0, min_n=12, tseed=None, heads=True, wfix=None, bal_o=None, K_o=None)

def run5(k, seed, ret='score', **kw):
    c = dict(DEF, **kw); d = base(k); o = order5(k, seed); seg = d['seg'][o]; stp = float(d['bal_step']); p = d['p_AB'][o]; y = d['y'][o]; cell = d['cell'][o]
    z = np.load(C + '/gate-deep2.npz'); graw = (np.maximum(z['g_' + k], z['s_' + k]) * z['a_' + k])[o]
    if c['tseed'] is not None and k.startswith('S3-'):
        from track2.v7_reference import P as PR
        t3raw = nrm(PR(f"pop-tri3-s{c['tseed']}", '120')[d['ite']][o])
    else: t3raw = nrm(TT(k, 'power' if k == 'SCH' else 'fused')[d['ite']][o])
    out = np.empty_like(p); W = np.zeros(len(p)); Z = np.zeros(len(p))
    for idx in [np.flatnonzero(seg == s) for s in dict.fromkeys(seg.tolist())]:
        rows = o[idx]; need_state = c['bal'] in ('state', 'blend', 'joint')
        if c['bal'] in ('blend', 'joint') and c['wfix'] is None: zz, w = detector(sqdist(k, c['det'], rows), c['z0'], c['z1'])
        else: zz = np.zeros(len(idx)); w = np.full(len(idx), 0.0 if c['wfix'] is None else c['wfix'])
        nb = plan(sqdist(k, c['state'], rows), w, c['K'], c['joint'] if c['bal'] == 'joint' else 0.0) if need_state else None
        B = lambda P: bal(P, c['bal'], nb, w, stp, c['k0']); W[idx] = w; Z[idx] = zz; Bo = B
        if c['bal_o'] or c['K_o']:          # separate rule / neighbourhood size for the final output
            mo = c['bal_o'] or c['bal']; nbo = plan(sqdist(k, c['state'], rows), w, c['K_o'] or c['K']) if mo in ('state', 'blend') else None
            Bo = lambda P: bal(P, mo, nbo, w, stp, c['k0'])
        if not c['heads']: out[idx] = B(p[idx]); continue
        t3 = nrm(B(t3raw[idx])); Pb = nrm(B(p[idx])); g = np.clip((np.cumsum(graw[idx]) / np.arange(1, len(idx) + 1) - 0.3) / 0.4, 0, 1); Tt = (1 - g[:, None]) * t3 + g[:, None] * Pb; G = []
        for s in c['specs']:
            exact = (k != 'SCH') and not (s['view'].startswith('x:aug') and not os.path.exists(f'{C}/xraw-aug-g-{k}.npz'))
            X = variant(k, s['view'], o, c['feats'] if exact else 'rows')[idx]; G.append(X @ X.T)
        l = em_stream(G, np.log(p[idx]), Tt, g, c['specs'], retro=False, T=c['T'], min_n=c['min_n']); pm = np.exp(l - l.max(1, keepdims=True)); out[idx] = Bo(pm / pm.sum(1, keepdims=True))
    if ret == 'all': return out, W, Z, o
    from sklearn.metrics import balanced_accuracy_score as bas
    return float(np.mean([100 * bas(y[cell == cl], out[cell == cl].argmax(1)) for cl in np.unique(cell)]))

def _job(a):
    k, seed, name, kw = a; return (k, seed, name), run5(k, seed, **kw)

def sweep(cfgs, pool, folds=FOLDS, orders=ORDERS):
    """-> {name: {fold: {order: mean score delta}}}"""
    ref = ref_per(); seeds = sorted({s for ss in orders.values() for s in ss})
    R_ = dict(pool.imap_unordered(_job, [(k, s, n, kw) for n, kw in cfgs.items() for k in folds for s in seeds if not (k == 'SCH' and s >= 100)], chunksize=2))
    return {n: {k: {on: float(np.mean([R_[(k, s if not (k == 'SCH' and s >= 100) else 0, n)] for s in ss])) - ref[k] for on, ss in orders.items()} for k in folds} for n in cfgs}

def prox(res_n, on):
    """four proxies of one config under one order from sweep output."""
    d = {k: v[on] for k, v in res_n.items()}; o = {}
    if all(k in d for k in S3): o['allLOSO'] = float(np.mean([d[k] for k in S3])); o['easy'] = float(np.mean([d[f'S3-{p}'] for p in EASY]))
    if 'SCH' in d: o['SCH'] = d['SCH']; o['PK'] = (d['S1k2'] + d['S1k3']) / 2
    return o

def show(res, orders=ORDERS):
    for n, r in res.items():
        parts = []
        for on in orders:
            pr = prox(r, on); parts.append('%s %+5.2f/%+5.2f' % (on[:6], pr.get('allLOSO', np.nan), pr.get('easy', np.nan)) + ('/%+5.2f/%+5.2f' % (pr['SCH'], pr['PK']) if 'SCH' in pr else ''))
        worst = min(prox(r, on).get('allLOSO', np.nan) for on in orders)
        print('%-52s %s | worst all %+5.2f' % (n[:52], ' | '.join(parts), worst), flush=True)
