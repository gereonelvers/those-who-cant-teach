"""Round 11b (follow-up): checks ON TOP of the round-11 RECOMMENDED configuration, on the same exact replay (recorded real fold packages, ten
strangers, four orders; recognised splits S1k2 / S1k3).  Engine: track2/insession_r11b_engine.py (= the round-11 engine + options for the
package exponent, the output balance).  Store: .cache/track2/r11/results-b.jsonl.  Gains are against 'REC' (the round-11 recommendation).
  python -m track2.insession_r11b_run check | run <group> [...] | known <group or name> [...] | report"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_r11_lib import *
from track2.insession_r11b_engine import engine, V22, X24
from track2 import insession_r11_engine as e11
STORE = C11 + '/results-b.jsonl'; XV = ('osc', 'sh', 'slow')
REC = dict(partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3)
VAR, GROUPS = {}, {}
def V(group, name, **kw): VAR[name] = dict(REC, **kw); GROUPS.setdefault(group, []).append(name)
def cs(f): return {k: (l, a * f) for k, (l, a) in V22.items()}
def xs(f): return {k: (l, a * f) for k, (l, a) in X24.items()}
V('ref', 'REC'); VAR['v24'] = {}; GROUPS['ref'].append('v24')
# 1. weights after the change
for f in (0.8, 1.2, 1.4, 1.7, 2.0): V('w', f'covariance exponents x{f}', spec=cs(f))
for f in (0.5, 1.5, 2.0, 3.0): V('w', f'x exponents x{f}', groups=[xs(f)])
for T in (45, 60, 120): V('w', f'ramp t_full {T}', t_full=float(T))
for m in (8, 16): V('w', f'min_n {m}', min_n=m)
for b in (2.0, 4.0, 5.0): V('w', f'beta {b}', beta=b)
for g_ in (2.0, 3.0, 6.0): V('w', f'gamma {g_} (co-teaching and x targets)', gamma=g_, xgamma=g_)
V('w', 'gamma 4, x-target gamma 2', xgamma=2.0); V('w', 'gamma 4, x-target gamma 6', xgamma=6.0)
V('w', 'covariance x1.4 and x exponents x1.5', spec=cs(1.4), groups=[xs(1.5)]); V('w', 'all head exponents x0.8', spec=cs(0.8), groups=[xs(0.8)])
# 2. the package's weight in the product
for c_ in (0.15, 0.3, 0.5): V('pw', f'package exponent 1 - {c_} r (same ramp)', pwr=c_)
for c_ in (0.3, 0.5): V('pw', f'package exponent 1 - {c_} from window 90 to 150', pwr=c_, pw0=90.0, pw1=150.0)
V('pw', 'package exponent 1 + 0.3 r (control: more weight)', pwr=-0.3)
# 3. balancing of the final output
for k_ in (6, 15, 20, 30, 50): V('ob', f'output balance: K {k_} state neighbours', oK=k_)
for w_ in (0.25, 0.5, 1.0): V('ob', f'output balance: cumulative mean, weight {w_}', ocw=w_)
V('ob', 'output balance: K 20 + cumulative 0.5', oK=20, ocw=0.5); V('ob', 'all balances: K 20 (teacher, package, output)', K=20); V('ob', 'all balances: K 15', K=15); V('ob', 'all balances: K 6', K=6)
# 4. small positives of round 11
V('sm', '+ output state regression 3 PCs (gated)', opart=3); V('sm', '+ teacher state regression 3 PCs (on top, ungated)', tpart=3, tkeep=True, tgated=False); V('sm', '+ teacher state regression 3 PCs (on top, gated)', tpart=3, tkeep=True)
V('sm', '+ REVE view zR as x head (partialled), 0.15', groups=[{**X24, 'zR': (0.3, 0.15)}], pviews=XV + ('zR',)); V('sm', '+ zR as co-taught head 0.3', spec={**V22, 'zR': (0.3, 0.3)})
V('sm', 'state partialled out of ALL head views (4 PCs), not only the x views', partial=('pc', 4), pviews=None)
V('sm', 'no retro re-balancing', retro=False); V('sm', '3 PCs instead of 4', partial=('pc', 3)); V('sm', '5 PCs instead of 4', partial=('pc', 5)); V('sm', 'back-teaching weight 0.35', back=0.35)

# combinations of the pieces that were individually positive but within the noise
V('combo', 'A: ramp 60 + output cumulative 0.25 + package exponent 1 - 0.15 r', t_full=60.0, ocw=0.25, pwr=0.15)
V('combo', 'B: A + zR as co-taught head 0.3', t_full=60.0, ocw=0.25, pwr=0.15, spec={**V22, 'zR': (0.3, 0.3)})
V('combo', 'C: ramp 60 + zR as co-taught head 0.3', t_full=60.0, spec={**V22, 'zR': (0.3, 0.3)})
V('combo', 'D: output cumulative 0.25 + package exponent 1 - 0.15 r + zR as x head 0.15', ocw=0.25, pwr=0.15, groups=[{**X24, 'zR': (0.3, 0.15)}], pviews=XV + ('zR',))
V('combo', 'E: ramp 60 + covariance exponents x1.2 + output cumulative 0.25', t_full=60.0, spec=cs(1.2), ocw=0.25)
def _job(j):
    fold, mode, seed, name = j; kw = VAR[name]; light = not any('z' + k in json.dumps(kw, default=str) for k in 'SFIR')
    if not light:
        from track2 import insession_r11_lib as L_
        if (fold, mode, seed) in L_._C and 'zR' not in L_._C[(fold, mode, seed)][0]['G']: L_._C.pop((fold, mode, seed))
    ss = sessions(fold, mode, seed, light=light); outs = [engine(s, **kw)[0] for s in ss]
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
    done = load_store(); todo = [(f, m, s, n) for n in names for (m, s) in orders for f in folds if jk(f, m, s, n) not in done]; t0 = time.time()
    if todo:
        todo.sort(key=lambda j: (j[1], j[2], j[0]))
        with Pool(procs or int(os.environ.get('R11_PROCS', 6))) as pool, open(STORE, 'a') as f:
            for k, res in pool.imap_unordered(_job, todo, chunksize=4): f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
        print(f'[r11b] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def table(done, name, folds=FOLDS):
    out = {}
    for kind, os_ in ORDERS.items():
        per = np.array([[done[jk(f, m, s, name)]['score'] for f in folds] for (m, s) in os_]); b = np.sum([[done[jk(f, m, s, name)]['bins'] for f in folds] for (m, s) in os_], (0, 1))
        out[kind] = dict(mean=float(per.mean()), per=per.mean(0), draws=per.mean(1), bins=100 * b[:, 0] / b[:, 1])
    return out

def row(done, n, ref='REC', folds=FOLDS):
    try: r = table(done, n, folds); R = table(done, ref, folds)
    except KeyError: return None
    out = {}
    for k in ORDERS:
        gp = r[k]['per'] - R[k]['per']; gd = r[k]['draws'] - R[k]['draws']
        out[k] = dict(mean=round(r[k]['mean'], 2), gain=round(r[k]['mean'] - R[k]['mean'], 2), people_up=int((gp > 0.05).sum()), people_down=int((gp < -0.05).sum()), sem_people=round(float(gp.std(ddof=1) / np.sqrt(len(gp))), 2) if len(gp) > 1 else None,
                      se_draws=round(float(gd.std(ddof=1) / np.sqrt(len(gd))), 2) if len(gd) > 1 else None, per_person_gain=np.round(gp, 1).tolist())
    return out

def show(done, names, ref='REC'):
    kinds = list(ORDERS); print('%-70s gain vs %s: %s || random: people up/down | s.e. over draws | s.e. over people || per person (random) P01..P10' % ('TEN STRANGERS', ref, ' | '.join(k[:6] for k in kinds)))
    for n in names:
        r = row(done, n, ref)
        if r: q = r['random permutation']; print('%-70s %s || %d/%d | %.2f | %.2f || %s' % (n[:70], ' | '.join('%+5.2f' % r[k]['gain'] for k in kinds), q['people_up'], q['people_down'], q['se_draws'], q['sem_people'], ' '.join('%+5.1f' % v for v in q['per_person_gain'])), flush=True)

def nested(done, names, ref='REC', folds=FOLDS):
    """leave-one-person-out: the variant (or the reference) with the best RANDOM-PERMUTATION gain on the other nine that loses no more than 0.2 in any other order there."""
    cand = [ref] + [n for n in names if n != ref]; M = np.array([[table(done, n, folds)[k]['per'] for k in ORDERS] for n in cand]); kinds = list(ORDERS); ir = kinds.index('random permutation'); vals = np.zeros((4, len(folds))); picks = []
    for i in range(len(folds)):
        gn = np.delete(M, i, 2).mean(2) - np.delete(M[0], i, 1).mean(1); okv = gn.min(1) > -0.2; sc_ = np.where(okv, gn[:, ir], -9); j = int(sc_.argmax()); picks.append(cand[j]); vals[:, i] = M[j, :, i]
    return dict(gain=dict(zip(kinds, (vals.mean(1) - M[0].mean(1)).round(2).tolist())), picks={n: picks.count(n) for n in sorted(set(picks))})

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        w = 0.0; k11 = dict(REC)
        for f, m, s_ in (('LOSO-P09', 'shuffle', 1), ('LOSO-P02', 'chrono', 0), ('S1k2', 'shuffle', 0), ('LOSO-P10', 'runshuffle', 1)):
            for s in sessions(f, m, s_, light=True): w = max(w, np.abs(engine(s, **REC)[0] - e11.engine(s, **k11)[0]).max(), np.abs(engine(s)[0] - s['P']).max())
        print('r11b engine with default new options: max difference to the round-11 engine (RECOMMENDED) and to the package output (v24) = %.1e' % w)
    elif cmd == 'run':
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; done = run(names + ['REC', 'v24']); show(done, names); lab = [n for n in names if n not in ('REC', 'v24')]
        if lab: print('nested (leave-one-person-out; best random-permutation gain on the other nine among variants losing at most 0.2 elsewhere):', nested(done, lab))
    elif cmd == 'known':
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; done = run(names + ['REC', 'v24'], folds=KNOWN)
        for f in KNOWN:
            print(f'RECOGNISED {f}: change vs REC  ' + ' | '.join(k[:6] for k in ORDERS))
            for n in ['v24'] + names:
                r = row(done, n, 'REC', [f]); print('  %-70s %s' % (n[:70], ' | '.join('%+5.2f' % r[k]['gain'] for k in ORDERS)), flush=True)
