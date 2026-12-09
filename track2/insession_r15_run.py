"""Round 15 runner, part A: rank-reduced covariance views and the slow-band covariance view in the in-session heads, exact replay of the real
fold packages (ten strangers; recordings of track2/insession_r11_lib), v26 configuration with ocw 0.25 (insession_stream9.RECOMMENDED_11B).
One job = (fold, order, seed, variant) -> fold score (official metric), correct / total by delivered position.  Store .cache/track2/r15/results.jsonl
Variant fields:  gm {head view: Gram key of insession_r15_feats.grams}  replaces that head's kernel (the order detector keeps the recorded D);
                 extra {new view name: Gram key}  further Gram matrices;  kw  engine options (spec / groups / teachers ...);  sched  schedule of gm
  python -m track2.insession_r15_run check | run <group> [...] | known <group or names>      R15_ORDERS="shuffle:0,chrono:0" restricts the orders"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_r11_lib import *
from track2.insession_r15_engine import engine15, REC15, V22, X24, XV
from track2.insession_r15_feats import C15, grams, grams_c, grams_w, grams_m
from track2 import insession_r13_run as r13
STORE = C15 + '/results.jsonl'; KIND = r13.KIND
VAR, GROUPS = {}, {}
ORA = dict(teachers=['oracle'], xteach='T')
def V(group, name, gm=None, extra=None, sched=None, oracle=False, **kw):
    for o in ((False, True) if oracle == 'both' else (oracle,)):
        n = ('TRUE LABELS | ' if o else '') + name; VAR[n] = dict(gm=gm or {}, extra=extra or {}, sched=sched or {}, kw=dict(kw, **(ORA if o else {}))); GROUPS.setdefault(group + ('-true' if o else ''), []).append(n)
def od(k, u=''): return {'O': f'O{k}{u}', 'D': f'D{k}{u}'}
def cs(f, extra=None): return {**{v: (l, a * f) for v, (l, a) in V22.items()}, **(extra or {})}

V('ref', 'v26 (ocw 0.25)', oracle='both'); V('ref', 'CONTROL: O / D / A recomputed from the raw windows (package features)', gm={'O': 'Ob', 'D': 'Db', 'A': 'Ab'}, oracle='both')
V('ref', 'CONTROL: rank 41 (package view in the rotated basis, sd of session-centred training features)', gm=od(41), oracle='both')
# ---- lead 1: O and D from rank-k features
for k in (12, 16, 20, 24, 28): V('rank', f'O / D rank {k}', gm=od(k), oracle='both')
for k in (16, 20): V('ranku', f'O / D rank {k}, unscaled', gm=od(k, 'u'), oracle='both')
V('ranku', 'CONTROL: rank 41, unscaled', gm=od(41, 'u'), oracle='both')
for k in (24, 40, 56): V('ranka', f'A rank {k} (O / D as recorded)', gm={'A': f'A{k}'}, oracle='both')
for k, ka in ((16, 40), (20, 40), (20, 56), (24, 56)): V('rankall', f'O / D rank {k} + A rank {ka}', gm={**od(k), 'A': f'A{ka}'}, oracle='both')
for k in (16, 20): V('rankod', f'O rank {k}, D as recorded', gm={'O': f'O{k}'}, oracle='both'); V('rankod', f'D rank {k}, O as recorded', gm={'D': f'D{k}'}, oracle='both')
# ---- both feature sets: two O-type (and D-type) heads, or the reduced view early and the full view late
for k in (16, 20):
    V('both', f'full + rank {k} heads, exponents x0.5 each', extra={'Ok': f'O{k}', 'Dk': f'D{k}'}, spec=cs(1.0, {'O': (0.1, 0.375), 'D': (0.3, 0.15), 'Ok': (0.1, 0.375), 'Dk': (0.3, 0.15)}), keep=('O', 'D', 'Ok', 'Dk'), oracle='both')
    V('both', f'full + rank {k} heads, exponents x0.7 each', extra={'Ok': f'O{k}', 'Dk': f'D{k}'}, spec=cs(1.0, {'O': (0.1, 0.525), 'D': (0.3, 0.21), 'Ok': (0.1, 0.525), 'Dk': (0.3, 0.21)}), keep=('O', 'D', 'Ok', 'Dk'), oracle='both')
    V('both', f'rank {k} until window 60, fading to the full view at 120', gm=od(k), sched=dict(f0=60.0, f1=120.0), oracle='both'); V('both', f'rank {k} until window 30, fading to the full view at 90', gm=od(k), sched=dict(f0=30.0, f1=90.0), oracle='both')
# ---- lead 3: 0.3-4 Hz covariance view as a further head
for kw_ in (12, 20, 41):
    V('slow', f'+ slow-band covariance head rank {kw_}, co-taught, ridge 0.3, exponent 0.3', extra={'W': f'W{kw_}'}, spec=cs(1.0, {'W': (0.3, 0.3)}), oracle='both')
V('slow', '+ slow-band covariance head rank 20, co-taught, exponent 0.15', extra={'W': 'W20'}, spec=cs(1.0, {'W': (0.3, 0.15)}), oracle='both'); V('slow', '+ slow-band covariance head rank 20, co-taught, ridge 1, exponent 0.3', extra={'W': 'W20'}, spec=cs(1.0, {'W': (1.0, 0.3)}), oracle='both')
V('slow', '+ slow-band covariance head rank 20, taught by teacher x consensus, exponent 0.3', extra={'W': 'W20'}, groups=[X24, {'W': (0.3, 0.3)}], oracle='both')

# ---- the same in the CHANNEL basis with the package's own scaling and O / D split (insession_r15_feats.grams_c): the like-for-like test
def odc(k, t='c'): return {'O': f'O{t}{k}', 'D': f'D{t}{k}'}
V('chan', 'CONTROL: channel basis, rank 41, package scaling (= package view)', gm=odc(41), oracle='both'); V('chan', 'CONTROL: channel basis, rank 41, sd of session-centred training features', gm=odc(41, 'cs'), oracle='both')
for k in (16, 20, 24, 28): V('chan', f'O / D rank {k}, channel basis, package scaling', gm=odc(k), oracle='both')
V('chan', 'O / D rank 12, channel basis, package scaling', gm=odc(12), oracle='both'); V('chan', 'O / D rank 20, channel basis, sd of session-centred training features', gm=odc(20, 'cs'), oracle='both')
for k in (24, 40, 56): V('chana', f'A rank {k}, channel basis, package scaling (O / D as recorded)', gm={'A': f'Ac{k}'}, oracle='both')
for k, ka in ((20, 40), (24, 56)): V('chanall', f'O / D rank {k} + A rank {ka}, channel basis', gm={**odc(k), 'A': f'Ac{ka}'}, oracle='both')
for k in (20, 24):
    V('chanboth', f'full + rank {k} (channel basis) heads, exponents x0.5 each', extra={'Ok': f'Oc{k}', 'Dk': f'Dc{k}'}, spec=cs(1.0, {'O': (0.1, 0.375), 'D': (0.3, 0.15), 'Ok': (0.1, 0.375), 'Dk': (0.3, 0.15)}), keep=('O', 'D', 'Ok', 'Dk'), oracle='both')
    V('chanboth', f'rank {k} (channel basis) until window 30, fading to the full view at 90', gm=odc(k), sched=dict(f0=30.0, f1=90.0), oracle='both')

for kw_ in (12, 20, 41): V('slowc', f'+ slow-band covariance head (package layout) rank {kw_}, co-taught, ridge 0.3, exponent 0.3', extra={'W': f'Wc{kw_}'}, spec=cs(1.0, {'W': (0.3, 0.3)}), oracle='both')
V('slowc', '+ slow-band head rank 20 (package layout), co-taught, exponent 0.15', extra={'W': 'Wc20'}, spec=cs(1.0, {'W': (0.3, 0.15)}), oracle='both'); V('slowc', '+ slow-band head rank 20 (package layout), taught by teacher x consensus, exponent 0.3', extra={'W': 'Wc20'}, groups=[X24, {'W': (0.3, 0.3)}], oracle='both')
V('slowc', '+ slow-band head rank 20 (package layout), off-diagonal entries only, co-taught, exponent 0.3', extra={'W': 'WOc20'}, spec=cs(1.0, {'W': (0.3, 0.3)}), oracle='both')
V('comb', 'O / D rank 20 (channel basis) + slow-band head rank 20, exponent 0.3', gm=odc(20), extra={'W': 'Wc20'}, spec=cs(1.0, {'W': (0.3, 0.3)}), oracle='both')
V('comb', 'O / D rank 24 (channel basis) + A rank 40', gm={**odc(24), 'A': 'Ac40'}, oracle='both')

# ---- combination with round 13's population metric (stranger folds)
V('metric', 'population metric of round 13 (rank 32) on O / D / E', gm={'O': 'Om41', 'D': 'Dm41', 'E': 'Em'}); V('metric', 'O / D rank 20 (channel basis) + population metric on O / D / E', gm={'O': 'Om20', 'D': 'Dm20', 'E': 'Em'})
V('metric', 'O / D rank 24 (channel basis) + population metric on O / D / E', gm={'O': 'Om24', 'D': 'Dm24', 'E': 'Em'})
V('metric', 'full + rank 20 heads, exponents x0.5 each, + population metric on all', gm={'O': 'Om41', 'D': 'Dm41', 'E': 'Em'}, extra={'Ok': 'Om20', 'Dk': 'Dm20'}, spec=cs(1.0, {'O': (0.1, 0.375), 'D': (0.3, 0.15), 'Ok': (0.1, 0.375), 'Dk': (0.3, 0.15)}), keep=('O', 'D', 'Ok', 'Dk'))

_G = {}
def _grams(fold):
    if fold not in _G:
        z = grams(fold); zc = grams_c(fold); assert (z['rows'] == zc['rows']).all()
        class Both(dict):
            def __missing__(self, k):
                if k.startswith('W') and 'c' in k: v = grams_w(fold)[k]
                elif k in ('Em',) or k[:2] in ('Om', 'Dm'): v = grams_m(fold)[k]
                else: v = zc[k] if k in zc.files else z[k]
                self[k] = v; return v
        _G[fold] = (Both(), {g: i for i, g in enumerate(z['rows'])})
    return _G[fold]

def _job(j):
    fold, mode, seed, name = j; v = VAR[name]; z, pos = _grams(fold); outs = []; ss = sessions(fold, mode, seed, light=True)
    for s in ss:
        kw = dict(REC15, **v['kw']); loc = np.array([pos[g] for g in s['rows']]); ix = np.ix_(loc, loc)
        if v['gm']: kw['gmix'] = dict(G={h: z[key][ix] for h, key in v['gm'].items()}, w=1.0, **v['sched'])
        if v['extra']: s = dict(s, G=dict(s['G'], **{h: z[key][ix] for h, key in v['extra'].items()}))
        outs.append(engine15(s, **kw)[0])
    rows = np.concatenate([s['rows'] for s in ss]); out = np.concatenate(outs); y = np.concatenate([s['y'] for s in ss]); p_ = np.concatenate([np.arange(len(s['rows'])) for s in ss]); ok = out.argmax(1) == y
    return json.dumps(list(j)), dict(score=score(rows, out)[0], bins=[[int(ok[(p_ >= a) & (p_ < b)].sum()), int(((p_ >= a) & (p_ < b)).sum())] for a, b in BINS])

def load_store():
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try: d = json.loads(line); done[d['key']] = d['res']
            except Exception: pass
    return done

def run(names, folds=FOLDS, orders=ALL, procs=None):
    import multiprocessing as mp
    done = load_store(); todo = [(f, m, s, n) for n in names for (m, s) in orders for f in folds if r13.jk(f, m, s, n) not in done and have(f, m, s)]; t0 = time.time()
    if todo:
        todo.sort(key=lambda j: (j[1], j[2], j[0]))
        with Pool(procs or int(os.environ.get('R15_PROCS', 4))) as pool, open(STORE, 'a') as f:
            it = pool.imap_unordered(_job, todo)
            while True:
                try: k, res = it.next(timeout=600)
                except StopIteration: break
                except mp.TimeoutError: print('[r15] no result for 600 s: restarting the pool', flush=True); pool.terminate(); return run(names, folds, orders, procs)
                f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
        print(f'[r15] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

REF = 'v26 (ocw 0.25)'; TREF = 'TRUE LABELS | ' + REF
def show(done, names, orders=ORDERS, folds=FOLDS):
    lab = [n for n in names if not n.startswith('TRUE')]; tru = [n for n in names if n.startswith('TRUE')]
    if lab: print('LABEL-FREE'); r13.show(done, [REF] + [n for n in lab if n != REF], ref=REF, folds=folds, orders=orders)
    if tru: print('TRUE LABELS of the earlier windows (bound)'); r13.show(done, [TREF] + [n for n in tru if n != TREF], ref=TREF, folds=folds, orders=orders)

if __name__ == '__main__':
    cmd = sys.argv[1]; od_, kinds = (ALL, ORDERS)
    if os.environ.get('R15_ORDERS'):
        od_ = [(a.split(':')[0], int(a.split(':')[1])) for a in os.environ['R15_ORDERS'].split(',')]; kinds = {}
        for m, s_ in od_: kinds.setdefault(KIND[m], []).append((m, s_))
    if cmd == 'check':
        from track2 import insession_r11b_run as rb
        db = rb.load_store() if hasattr(rb, 'load_store') else {}; done = run(GROUPS['ref'] + GROUPS['ref-true']); nb = 'output balance: cumulative mean, weight 0.25'
        try: print('max |round-15 store - round-11b store| for the reference over 10 folds x 17 passes: %.1e' % max(abs(done[r13.jk(f, m, s, REF)]['score'] - db[json.dumps([f, m, s, nb])]['score']) for f in FOLDS for m, s in ALL))
        except Exception as e: print('round-11b store not comparable:', repr(e))
        show(done, GROUPS['ref'] + GROUPS['ref-true'])
    elif cmd == 'known':
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; done = run(names + [REF], folds=KNOWN)
        for f in KNOWN:
            R = r13.table(done, REF, [f]); print(f'RECOGNISED {f}: ' + ' | '.join(k[:6] for k in ORDERS) + ' || change vs v26 (ocw 0.25)')
            for n in [REF] + names:
                r = r13.table(done, n, [f]); print('  %-70s %s || %s' % (n[:70], ' | '.join('%5.2f' % r[k]['mean'] for k in ORDERS), ' | '.join('%+5.2f' % (r[k]['mean'] - R[k]['mean']) for k in ORDERS)), flush=True)
    else:
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; done = run(names + [REF, TREF], orders=od_); show(done, names, orders=kinds)
        lab = [n for n in names if not n.startswith(('TRUE', 'CONTROL')) and n != REF]
        if lab and len(kinds) == 4: print('nested (leave-one-person-out; best random-permutation gain on the other nine):', r13.nested(done, lab, ref=REF, tol=1e9), '| among variants losing at most 0.3 in any other order:', r13.nested(done, lab, ref=REF, tol=0.3))
