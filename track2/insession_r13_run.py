"""Round 13 runner: slow-start variants of the v26 design on the exact replay of the real fold packages (ten strangers, full deep base).
One job = (fold, order, seed, variant) -> fold score (official metric) and correct / total by delivered position.  Store .cache/track2/r13/results.jsonl
  python -m track2.insession_r13_run check                 v26 through the round-13 engine == round 11's stored results
  python -m track2.insession_r13_run run <group> [...]     R13_ORDERS="shuffle:0,shuffle:1,chrono:0" restricts the orders (screening)"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_r13_lib import *
STORE = C13 + '/results.jsonl'
VAR, GROUPS = {}, {}
def V(group, name, need=(), lam_p=1.0, wrank=0, **kw): VAR[name] = dict(kw=kw, need=tuple(need), lam_p=lam_p, wrank=wrank); GROUPS.setdefault(group, []).append(name)
KIND = {'chrono': 'chronological', 'task': 'grouped by task', 'shuffle': 'random permutation', 'runshuffle': 'runs shuffled'}

V('ref', 'v26'); V('ref', 'package blend alone', spec={}, groups=[]); V('ref', 'v26 + ORACLE labels', teachers=['oracle'], xteach='T')
# ---- 3 / 4: the teacher's own posterior of the current window in the product
for w in (0.25, 0.5, 1.0): V('tmix', f'teacher in the product, weight {w}, constant', tmix=dict(w=w))
for w in (0.5, 1.0, 1.5, 2.0): V('tmix', f'teacher in the product, weight {w}, x (1 - heads ramp)', tmix=dict(w=w, ramp=90.0))
for w, f1 in ((1.0, 30.0), (1.0, 60.0), (1.0, 130.0), (1.5, 60.0), (0.5, 189.0)): V('tmix', f'teacher in the product, weight {w}, fading to 0 at window {f1:g}', tmix=dict(w=w, f0=0.0, f1=f1))
V('tmix', 'teacher in the product, weight 1.0, full until 12, to 0 at 90', tmix=dict(w=1.0, f0=12.0, f1=90.0)); V('tmix', 'teacher in the product, weight 1.0, first 12 windows only', tmix=dict(w=1.0, f0=11.5, f1=12.0))
V('tmix', 'RAW teacher in the product, weight 1.0, x (1 - heads ramp)', tmix=dict(w=1.0, ramp=90.0, src='raw')); V('tmix', 'RAW teacher in the product, weight 0.5, constant', tmix=dict(w=0.5, src='raw'))

# ---- 1: position-scheduled heads on low-dimensional POPULATION read-outs (taught like the x heads: teacher x leave-one-out consensus)
EARLY = dict(rise=24.0, f0=45.0, f1=120.0); COMP = dict(rise=18.0, ramp=90.0); NP = ('U', 'S0', 'pz')
def G2(view, lam, a): return [X24, {view: (lam, a)}]
V('prior', 'U head, v26 ramp over the whole stream, exponent 0.3', need=NP, groups=G2('U', 1.0, 0.3))
for a_ in (0.3, 0.6, 1.0): V('prior', f'U head EARLY (rise 24, fade 45-120), exponent {a_}', need=NP, groups=G2('U', 1.0, a_), gsched=[None, EARLY])
V('prior', 'U head early, x (1 - heads ramp), exponent 0.6', need=NP, groups=G2('U', 1.0, 0.6), gsched=[None, COMP]); V('prior', 'U head early, ridge 0.3, exponent 0.6', need=NP, groups=G2('U', 0.3, 0.6), gsched=[None, EARLY])
V('prior', 'U head early, fast fade 30-60, exponent 0.6', need=NP, groups=G2('U', 1.0, 0.6), gsched=[None, dict(rise=18.0, f0=30.0, f1=60.0)])
V('prior', 'S0 head early (population ridge read-outs of O / D / E), exponent 0.6', need=NP, groups=G2('S0', 1.0, 0.6), gsched=[None, EARLY])
V('prior', 'L head early (deep-seed logits), exponent 0.3', need=NP, groups=G2('L', 0.3, 0.3), gsched=[None, EARLY]); V('prior', 'L head early, exponent 0.6', need=NP, groups=G2('L', 0.3, 0.6), gsched=[None, EARLY])
V('prior', 'pz head early (teacher-member logits), exponent 0.3', need=NP, groups=G2('pz', 0.3, 0.3), gsched=[None, EARLY])
V('prior', 'U + L + pz heads early, exponent 0.3 each', need=NP, groups=[X24, {'U': (1.0, 0.3), 'L': (0.3, 0.3), 'pz': (0.3, 0.3)}], gsched=[None, EARLY])
# ---- 2: heads that start from a population prior (prior mean of the ridge fit) and the population read-out itself in the product
for c0, n0 in ((1.0, None), (1.0, 30.0), (1.0, 90.0), (2.0, 30.0), (0.5, None), (2.0, None)): V('pmean', f'prior mean for O / D / E, weight {c0:g}' + (f' x {n0:g} / ({n0:g} + t)' if n0 else ' (constant)'), need=('S0',), _pm=dict(views='ODE', c0=c0, n0=n0))
V('pmean', 'prior mean for O only, weight 1 (constant)', need=('S0',), _pm=dict(views='O', c0=1.0, n0=None)); V('pmean', 'prior mean O / D / E, weight 1, population ridge 0.1', need=('S0',), lam_p=0.1, _pm=dict(views='ODE', c0=1.0, n0=None))
V('pmean', 'prior mean O / D / E, weight 1 x 30 / (30 + t), heads from window 6, ramp min(1, max(t / 90, 0.3))', need=('S0',), _pm=dict(views='ODE', c0=1.0, n0=30.0), min_n=6, _hs=0.3)
for w_ in (1.0, 2.0, 4.0): V('pmix', f'population read-out in the product, weight {w_:g} x (1 - heads ramp)', need=('S0',), _px=dict(w=w_, ramp=90.0))
V('pmix', 'population read-out in the product, weight 2, constant', need=('S0',), _px=dict(w=2.0)); V('pmix', 'population read-out in the product, weight 2, fading to 0 at 60', need=('S0',), _px=dict(w=2.0, f0=0.0, f1=60.0))
# ---- 3: heads before window 12
V('early', 'heads from window 6', min_n=6); V('early', 'heads from window 6, ridge x max(1, 24 / t)', min_n=6, lamt=24.0); V('early', 'heads from window 6, ridge x max(1, 48 / t)', min_n=6, lamt=48.0)
V('early', 'heads from window 12, ridge x max(1, 36 / t)', lamt=36.0); V('early', 'heads from window 4, ridge x max(1, 36 / t), ramp min(1, max(t / 90, 0.2))', min_n=4, lamt=36.0, _hs=0.2)
V('early', 'ramp min(1, max(t / 90, 0.2)) from window 12', _hs=0.2); V('early', 'ramp sqrt(t / 90)', _hs='sqrt')

# ---- bounds: the same options with the TRUE labels of the earlier windows (does a population prior make the heads more label-efficient early?)
ORA = dict(teachers=['oracle'], xteach='T')
V('obound', 'ORACLE + U head early, exponent 0.6', need=NP, groups=G2('U', 1.0, 0.6), gsched=[None, EARLY], **ORA); V('obound', 'ORACLE + L head early, exponent 0.6', need=NP, groups=G2('L', 0.3, 0.6), gsched=[None, EARLY], **ORA)
V('obound', 'ORACLE + prior mean for O / D / E, weight 1 (constant)', need=('S0',), _pm=dict(views='ODE', c0=1.0, n0=None), **ORA); V('obound', 'ORACLE + population read-out in the product, weight 2 x (1 - heads ramp)', need=('S0',), _px=dict(w=2.0, ramp=90.0), **ORA)
V('obound', 'ORACLE + heads from window 6, ridge x max(1, 24 / t)', min_n=6, lamt=24.0, **ORA); V('obound', 'ORACLE + ramp sqrt(t / 90)', _hs='sqrt', **ORA); V('obound', 'ORACLE + no ramp', _hs=1.0, **ORA)

# ---- 4: slow-start ideas of this round
for w_, sd in ((0.5, {}), (1.0, {}), (1.0, dict(ramp=90.0)), (1.0, dict(f0=20.0, f1=120.0)), (0.5, dict(ramp=90.0)), (1.0, dict(ramp=189.0))):
    V('relax', f'relaxed class balance of the targets, eta {w_:g}' + (' x (1 - t / %g)' % sd['ramp'] if 'ramp' in sd else ' fading 20-120' if sd else ' (constant)'), skrelax=dict(w=w_, **sd))
V('relax', 'ORACLE + relaxed class balance, eta 1 (constant)', skrelax=dict(w=1.0), **ORA)
for a0, a1, cap in ((0.5, 0.7, 1.0), (0.45, 0.65, 1.0), (0.55, 0.75, 1.0), (0.5, 0.7, 0.6), (0.4, 0.6, 1.0)): V('aramp', f'ramp raised by the heads agreement with the teacher: {a0:g} -> {a1:g}, cap {cap:g}', aramp=dict(a0=a0, a1=a1, cap=cap))

# ---- final sets (all 17 passes)
V('tfin', 'teacher in the product, weight 0.5, full until 12, to 0 at 30', tmix=dict(w=0.5, f0=12.0, f1=30.0)); V('tfin', 'teacher in the product, weight 0.5, full until 12, to 0 at 45', tmix=dict(w=0.5, f0=12.0, f1=45.0))
V('tfin', 'teacher in the product, weight 0.25, x (1 - heads ramp)', tmix=dict(w=0.25, ramp=90.0)); V('tfin', 'teacher in the product, weight 0.5, first 12 windows only', tmix=dict(w=0.5, f0=11.5, f1=12.0))
GROUPS['tfin'] += ['teacher in the product, weight 0.5, x (1 - heads ramp)', 'teacher in the product, weight 0.25, constant']
V('nfin', 'teacher in the product, weight 0.5, full until 12, to 0 at 30, x (1 - order detector)', tmix=dict(w=0.5, f0=12.0, f1=30.0, det=True)); V('nfin', 'teacher in the product, weight 0.25 x (1 - heads ramp) x (1 - order detector)', tmix=dict(w=0.25, ramp=90.0, det=True))
GROUPS['nfin'] += ['U head EARLY (rise 24, fade 45-120), exponent 0.3', 'pz head early (teacher-member logits), exponent 0.3', 'U + L + pz heads early, exponent 0.3 each', 'prior mean for O / D / E, weight 1 x 90 / (90 + t)',
                  'prior mean O / D / E, weight 1 x 30 / (30 + t), heads from window 6, ramp min(1, max(t / 90, 0.3))', 'heads from window 6', 'ramp sqrt(t / 90)', 'relaxed class balance of the targets, eta 1 fading 20-120',
                  'ramp raised by the heads agreement with the teacher: 0.5 -> 0.7, cap 0.6', 'v26 + ORACLE labels', 'ORACLE + no ramp']

# ---- 1b: head kernels of O / D / E under the population-learned metric of round 12, constant and position-scheduled
V('white', 'CONTROL: O / D / E kernels from the bed features, plain', need=('W',), _gm=dict(src='Gb', w=1.0)); V('white', 'whitened O / D / E kernels (c 10), whole stream', need=('W',), _gm=dict(src='Gw', w=1.0))
V('white', 'whitened O / D / E kernels, full until 30, fading to 0 at 90', need=('W',), _gm=dict(src='Gw', w=1.0, f0=30.0, f1=90.0)); V('white', 'whitened O / D / E kernels x (1 - heads ramp)', need=('W',), _gm=dict(src='Gw', w=1.0, ramp=90.0))
V('white', 'whitened O / D / E kernels, full until 60, fading to 0 at 150', need=('W',), _gm=dict(src='Gw', w=1.0, f0=60.0, f1=150.0)); V('white', 'ORACLE + whitened O / D / E kernels, whole stream', need=('W',), _gm=dict(src='Gw', w=1.0), **ORA)

for r_ in (32, 128, 512): V('wrank', f'whitened O / D / E kernels, whole stream, rank {r_}', need=('W',), wrank=r_, _gm=dict(src='Gw', w=1.0))

def _job(j):
    fold, mode, seed, name = j; v = VAR[name]; ss = prep(fold, mode, seed, v['need'], v['lam_p'], wrank=v['wrank']); kw = dict(REC, **v['kw'])
    if kw.get('pmean') == 'S0': kw['pmean'] = None
    outs = []
    for s in ss:
        k2 = dict(kw)
        if '_hs' in k2: h_ = k2.pop('_hs'); k2['hsched'] = (lambda t: min(1.0, (t / 90.0) ** 0.5)) if h_ == 'sqrt' else (lambda t, h_=h_: min(1.0, max(t / 90.0, h_)))
        if '_px' in k2: px = k2.pop('_px'); k2['pmix'] = dict(px, S=sum(s['S0'][vv] for vv in 'ODE')) if 'S0' in s else None
        if '_gm' in k2: gm = dict(k2.pop('_gm')); k2['gmix'] = dict(gm, G=s[gm.pop('src')]) if 'Gw' in s else None
        if '_pm' in k2: pm = k2.pop('_pm'); k2['pmean'] = dict(S0={vv: s['S0'][vv] for vv in pm['views']}, c0=pm['c0'], n0=pm.get('n0')) if 'S0' in s else None
        outs.append(engine13(s, **k2)[0])
    rows = np.concatenate([s['rows'] for s in ss]); out = np.concatenate(outs); y = np.concatenate([s['y'] for s in ss]); pos = np.concatenate([np.arange(len(s['rows'])) for s in ss]); ok = out.argmax(1) == y
    return json.dumps(list(j)), dict(score=score(rows, out)[0], bins=[[int(ok[(pos >= a) & (pos < b)].sum()), int(((pos >= a) & (pos < b)).sum())] for a, b in BINS])

def jk(fold, mode, seed, name): return json.dumps([fold, mode, seed, name])
def load_store():
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try: d = json.loads(line); done[d['key']] = d['res']
            except Exception: pass
    return done

def run(names, folds=FOLDS, orders=ALL, procs=None):
    done = load_store(); todo = [(f, m, s, n) for n in names for (m, s) in orders for f in folds if jk(f, m, s, n) not in done and have(f, m, s)]; t0 = time.time()
    if todo:
        todo.sort(key=lambda j: (j[1], j[2], j[0]))
        import multiprocessing as mp
        with Pool(procs or int(os.environ.get('R13_PROCS', 4))) as pool, open(STORE, 'a') as f:
            it = pool.imap_unordered(_job, todo)
            while True:
                try: k, res = it.next(timeout=300)
                except StopIteration: break
                except mp.TimeoutError:          # workers lost (killed from outside): finished jobs are in the store; start again with a new pool
                    print(f'[r13] no result for 300 s after {len(done)} stored jobs: restarting the pool', flush=True); pool.terminate(); return run(names, folds, orders, procs)
                f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
        print(f'[r13] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def table(done, name, folds=FOLDS, orders=ORDERS):
    out = {}
    for kind, os_ in orders.items():
        per = np.array([[done[jk(f, m, s, name)]['score'] for f in folds] for (m, s) in os_]); b = np.sum([[done[jk(f, m, s, name)]['bins'] for f in folds] for (m, s) in os_], (0, 1))
        out[kind] = dict(mean=float(per.mean()), per=per.mean(0), draws=per.mean(1), bins=100 * b[:, 0] / b[:, 1])
    return out

def show(done, names, ref='v26', folds=FOLDS, orders=ORDERS):
    R = table(done, ref, folds, orders); kinds = list(orders); kr = 'random permutation'; res = {}
    print('%-66s %s || gain vs %s: %s || random: people up | se over people | sd over draws || by position (random) %s || per person (random)' % ('', ' | '.join(k[:6] for k in kinds), ref, ' | '.join(k[:6] for k in kinds), ' '.join(f'{a}-{b if b < 400 else ""}' for a, b in BINS)))
    for n in names:
        try: r = table(done, n, folds, orders)
        except KeyError: continue
        res[n] = r; dp = r[kr]['per'] - R[kr]['per']; gd = r[kr]['draws'] - R[kr]['draws']; db = r[kr]['bins'] - R[kr]['bins']
        print('%-66s %s || %s || %2d/%d | %.2f | %.2f || %s || %s' % (n[:66], ' | '.join('%5.2f' % r[k]['mean'] for k in kinds), ' | '.join('%+5.2f' % (r[k]['mean'] - R[k]['mean']) for k in kinds), (dp > 0.05).sum(), len(dp), dp.std(ddof=1) / np.sqrt(len(dp)) if len(dp) > 1 else 0, gd.std(ddof=1) if len(gd) > 1 else 0,
              ' '.join('%4.1f' % v for v in r[kr]['bins']) if n == ref else ' '.join('%+4.1f' % v for v in db), ' '.join('%+5.1f' % v for v in dp)), flush=True)
    return res

def nested(done, names, ref='v26', folds=FOLDS, orders=ORDERS, tol=0.2):
    """leave-one-person-out choice among `names` and the reference: best random-permutation gain on the other nine among the variants that lose at most `tol` in every other order there."""
    cand = [ref] + [n for n in names if n != ref]; M = np.array([[table(done, n, folds, orders)[k]['per'] for k in orders] for n in cand]); kinds = list(orders); ir = kinds.index('random permutation'); vals = np.zeros((len(kinds), len(folds))); picks = []
    for i in range(len(folds)):
        gn = np.delete(M, i, 2).mean(2) - np.delete(M[0], i, 1).mean(1); okv = (np.delete(gn, ir, 1).min(1) >= -tol) if len(kinds) > 1 else np.ones(len(cand), bool); sc_ = np.where(okv, gn[:, ir], -np.inf); j = int(sc_.argmax()); picks.append(cand[j]); vals[:, i] = M[j, :, i]
    return dict(gain=dict(zip(kinds, (vals.mean(1) - M[0].mean(1)).round(2).tolist())), picks={n: picks.count(n) for n in sorted(set(picks))})

def orders_env():
    if not os.environ.get('R13_ORDERS'): return ALL, ORDERS
    od = [(a.split(':')[0], int(a.split(':')[1])) for a in os.environ['R13_ORDERS'].split(',')]; kinds = {}
    for m, s_ in od: kinds.setdefault(KIND[m], []).append((m, s_))
    return od, kinds

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        from track2 import insession_r11_run as r11
        d11 = r11.load_store(); done = run(['v26', 'package blend alone']); R = 'RECOMMENDED: C4-6, gate 0.6, back-teaching off for recognised streams'
        print('max |round-13 store - round-11 store| over 10 folds x 17 passes: v26 score %.1e, package blend alone %.1e' % (max(abs(done[jk(f, m, s, 'v26')]['score'] - d11[r11.jk(f, m, s, R)]['score']) for f in FOLDS for m, s in ALL),
              max(abs(done[jk(f, m, s, 'package blend alone')]['score'] - d11[r11.jk(f, m, s, 'package blend alone')]['score']) for f in FOLDS for m, s in ALL)))
        show(done, ['package blend alone', 'v26'])
    else:
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; od, kinds = orders_env(); done = run(names + ['v26'], orders=od); show(done, ['v26'] + names, orders=kinds)
        lab = [n for n in names if 'ORACLE' not in n and n not in ('v26', 'package blend alone')]
        if lab and len(kinds) == 4: print('nested (leave-one-person-out; best random-permutation gain on the other nine among variants losing at most 0.2 in any other order):', nested(done, lab, orders=kinds))
