"""Round 11 runner: head designs replayed on the recorded honest fold packages (ten strangers, full deep base, every order recomputed by the
real package; track2/insession_r11_lib).  One job = (fold, order, seed, variant) -> fold score (official metric), accuracy by position.
Store: .cache/track2/r11/results.jsonl.
  python -m track2.insession_r11_run check              the v24 design through the engine == the package's own recorded output; == loso-order.json
  python -m track2.insession_r11_run run <group> [...]  run and print a group of variants (gain over the v24 design)"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_r11_lib import *
from track2.insession_r11_engine import engine, V22, X24
STORE = C11 + '/results.jsonl'
VAR, GROUPS, PRE = {}, {}, {}
def V(group, name, **kw): VAR[name] = kw; GROUPS.setdefault(group, []).append(name)

V('base', 'v24'); V('base', 'v22 heads (no x heads, no retro)', groups=[], retro=False); V('base', 'package blend alone', spec={}, groups=[])
# ---- 1. true-label bound: which views add
ORA = dict(teachers=['oracle'], xteach='T')
V('bound', 'ORACLE v22 heads', groups=[], **ORA); V('bound', 'ORACLE v24 views', **ORA)
for k in 'SFIR':
    V('bound', f'ORACLE v24 views + f{k}', groups=[X24, {'f' + k: (0.3, 0.3)}], **ORA); V('bound', f'ORACLE v24 views + z{k}', groups=[X24, {'z' + k: (0.3, 0.3)}], **ORA)
V('bound', 'ORACLE v24 views + L', groups=[X24, {'L': (0.3, 0.3)}], **ORA)
V('bound', 'ORACLE v24 views + zS zF zI zR', groups=[X24, {'z' + k: (0.3, 0.2) for k in 'SFIR'}], **ORA)
V('bound', 'ORACLE v24 views + fS fF fI fR', groups=[X24, {'f' + k: (0.3, 0.2) for k in 'SFIR'}], **ORA)
V('bound', 'ORACLE v22 heads + zS zF zI zR (no tri3 x)', groups=[{'z' + k: (0.3, 0.2) for k in 'SFIR'}], **ORA)

# ---- 2. label-free heads on the deep-branch views (lead 1).  DZ = running z-score, DF = as they are
def dz(e, keys='SFIR', pre='z', lam=0.3): return {pre + k: (lam, e) for k in keys}
for e in (0.1, 0.2, 0.3): V('deep', f'+ zS zF zI zR, exponent {e} (second group, same targets)', groups=[X24, dz(e)])
V('deep', '+ zS zF zI zR 0.2, cascade (targets include the tri3 x heads)', groups=[X24, dz(0.2)], cascade=True)
V('deep', '+ fS fF fI fR 0.2 (no z-score)', groups=[X24, dz(0.2, pre='f')])
for k in 'SFIR': V('deep', f'+ z{k} 0.3', groups=[X24, dz(0.3, k)])
V('deep', '+ L 0.3 (shared-head logits of every deep seed)', groups=[X24, {'L': (0.3, 0.3)}]); V('deep', '+ zI zR 0.3', groups=[X24, dz(0.3, 'IR')]); V('deep', '+ zS zF 0.3', groups=[X24, dz(0.3, 'SF')])
V('deep', 'zS zF zI zR 0.2 INSTEAD of the tri3 x heads', groups=[dz(0.2)]); V('deep', '+ zS zF zI zR 0.2 taught by the teacher alone', groups=[X24, dz(0.2)], xteach='T')
V('deep', '+ zS zF zI zR 0.2, ridge 1.0', groups=[X24, dz(0.2, lam=1.0)]); V('deep', '+ zS zF zI zR 0.2, ridge 0.1', groups=[X24, dz(0.2, lam=0.1)])
V('deep', '+ zS zF zI zR as CO-TAUGHT heads 0.2', spec={**V22, **dz(0.2)}); V('deep', '+ zR as CO-TAUGHT head 0.3', spec={**V22, 'zR': (0.3, 0.3)})
# ---- 3. teachers (lead 2): independent head sets per teacher, or one mixed teacher
def _mix(s):
    T = dict(s['teachers']); n_ = lambda a: a / a.sum(1, keepdims=True); T['deep'] = n_(T['bS'] + T['bF'] + T['bI'] + T['bR']); T['t3+deep'] = n_(n_(T['t3']) + T['deep']); T['t3*deep'] = n_(np.sqrt(n_(T['t3']) * T['deep']))
    T['t3*bR'] = n_(np.sqrt(n_(T['t3']) * n_(T['bR']))); T['t3+pkg'] = n_(n_(T['t3']) + n_(T['pkg'])); return dict(s, teachers=T)
PRE['mix'] = _mix
V('teach', 'head sets: t3 and deep-branch mean', teachers=['t3', 'deep'], pre='mix'); V('teach', 'head sets: t3, bS, bF, bI, bR', teachers=['t3', 'bS', 'bF', 'bI', 'bR'], pre='mix')
V('teach', 'head sets: t3 (weight 2), bR', teachers=['t3', 'bR'], tw=[2, 1], pre='mix'); V('teach', 'head sets: tri3 streams osc, sh, slow', teachers=['osc', 'sh', 'slow'], pre='mix')
V('teach', 'head sets: t3, osc, sh', teachers=['t3', 'osc', 'sh'], pre='mix'); V('teach', 'one teacher: t3 + deep (arithmetic)', teachers=['t3+deep'], pre='mix'); V('teach', 'one teacher: t3 x deep (geometric)', teachers=['t3*deep'], pre='mix')
V('teach', 'one teacher: t3 x bR (geometric)', teachers=['t3*bR'], pre='mix'); V('teach', 'one teacher: deep-branch mean', teachers=['deep'], pre='mix'); V('teach', 'one teacher: the package blend', teachers=['pkg'], pre='mix')
V('teach', 'one teacher: t3 + package blend', teachers=['t3+pkg'], pre='mix'); V('teach', 'head sets: t3, package blend', teachers=['t3', 'pkg'], pre='mix')
# ---- 4. recognition gate of the heads (lead 3)
V('gate', 'heads ignore the gate', nogate=True); V('gate', 'gate threshold 0.5 (width 0.4)', gate_lo=0.5); V('gate', 'gate threshold 0.6 (width 0.3)', gate_lo=0.6, gate_width=0.3)
V('gate', 'x heads stay on for recognised streams (xsh 0)', xsh=0.0); V('gate', 'x heads half on (xsh 0.5)', xsh=0.5)
# ---- 5. neighbourhood space of the balancing
for v in ('fR', 'zR', 'fI', 'fS', 'fF', 'L', 'D', 'osc'): V('nb', f'balance neighbourhoods in {v}', nbview=v)

# ---- 6. own ideas
# (a) ORACLE-STRUCTURE diagnostics: every view centred within the true run / task / interface context (non-causal: whole-session group means)
def _grp_centre(kind):
    def f(s):
        M = meta(); lab = {'run': s['run'], 'task': np.unique(M['task'][s['rows']], return_inverse=True)[1], 'ctx': np.unique(M['context'][s['rows']], return_inverse=True)[1]}[kind]
        A = (lab[:, None] == lab[None]).astype(float); A /= A.sum(1, keepdims=True); C = np.eye(len(lab)) - A; G = dict(s['G'])
        for v in G:
            if v not in ('S', 'D'): G[v] = C @ G[v] @ C.T
        G['D'] = s['G']['D']; G['Dc'] = C @ s['G']['D'] @ C.T
        return dict(s, G=G)
    return f
for kind in ('run', 'task', 'ctx'):
    PRE[kind + 'c'] = _grp_centre(kind); spc = {'O': V22['O'], 'Dc': V22['D'], 'A': V22['A'], 'E': V22['E']}
    V('struct', f'DIAG views centred within the true {kind} (labels-free heads otherwise as v24)', pre=kind + 'c', spec=spc); V('struct', f'DIAG views centred within the true {kind} + ORACLE labels', pre=kind + 'c', spec=spc, **ORA)
V('struct', 'ORACLE v24 views (reference)', **ORA)
# (a2) the same causally (group means over the earlier windows, recomputed at every step; the current window enters no mean), and label-free
for k0 in (0.0, 3.0): V('cen2', f'ORACLE-RUN causal centring, k0 {k0:g}', centre=('run', k0)); V('cen2', f'ORACLE-TASK causal centring, k0 {k0:g}', centre=('task', k0))
V('cen2', 'ORACLE-RUN causal centring + ORACLE labels', centre=('run', 0.0), **ORA)
for K_ in (5, 10, 20, 30): V('cen2', f'state-KNN centring, K {K_}', centre=('knn', K_, 0.0))
V('cen2', 'state-KNN centring, K 10, k0 3', centre=('knn', 10, 3.0)); V('cen2', 'state-KNN centring, K 20, k0 3', centre=('knn', 20, 3.0))
V('cen2', 'state-KNN centring K 20, covariance views only', centre=('knn', 20, 0.0), cviews=('O', 'D', 'A', 'E')); V('cen2', 'state-KNN centring K 20, x views only', centre=('knn', 20, 0.0), cviews=('osc', 'sh', 'slow'))
V('cen2', 'state-KNN centring K 20 + ORACLE labels', centre=('knn', 20, 0.0), **ORA)
for k_ in (3, 4, 6, 9): V('km', f'state-cluster centring, k {k_}, k0 3', centre=('km', 3.0, k_))
V('km', 'state-cluster centring, k 6, k0 0', centre=('km', 0.0, 6)); V('km', 'state-cluster centring k 6, x views only', centre=('km', 3.0, 6), cviews=('osc', 'sh', 'slow'))
V('km', 'state-cluster centring k 6 + ORACLE labels', centre=('km', 3.0, 6), **ORA)
XV = ('osc', 'sh', 'slow'); CV = ('O', 'D', 'A', 'E')
for r_ in (2, 4, 8, 16): V('part', f'state partialled out of all head views, top {r_} PCs', partial=('pc', r_))
for l_ in (0.03, 0.1, 0.3, 1.0): V('part', f'state partialled out of all head views, ridge {l_}', partial=('ridge', l_))
V('part', 'state partialled out, top 4 PCs, x views only', partial=('pc', 4), pviews=XV); V('part', 'state partialled out, top 4 PCs, covariance views only', partial=('pc', 4), pviews=CV)
V('part', 'state partialled out, ridge 0.1, x views only', partial=('ridge', 0.1), pviews=XV); V('part', 'state partialled out, ridge 0.1, covariance views only', partial=('ridge', 0.1), pviews=CV)
V('part', 'state partialled out, top 4 PCs + ORACLE labels', partial=('pc', 4), **ORA); V('part', 'state partialled out, ridge 0.1 + ORACLE labels', partial=('ridge', 0.1), **ORA)
for d_ in (1, 2, 4): V('part', f'drop the top {d_} principal direction(s) of every head view', defl=d_)
V('part', 'drop the top 2 principal directions + ORACLE labels', defl=2, **ORA)
for r_ in (1, 2, 3, 6, 8, 12): V('px', f'x views: state partialled out, top {r_} PCs', partial=('pc', r_), pviews=XV)
V('px', 'x views: ORACLE-RUN causal centring, k0 3', centre=('run', 3.0), cviews=XV); V('px', 'covariance views: ORACLE-RUN causal centring, k0 3', centre=('run', 3.0), cviews=CV)
V('px', 'x views: ORACLE-TASK causal centring, k0 3', centre=('task', 3.0), cviews=XV)
def xs(f): return {k: (l, a * f) for k, (l, a) in X24.items()}
for f_ in (1.5, 2.0): V('px', f'x views: state partialled out (4 PCs), x exponents x{f_}', partial=('pc', 4), pviews=XV, groups=[xs(f_)])
V('px', 'x views: 4 PCs out; covariance views: 2 PCs out (all views 2, x 4 not separable: all 2)', partial=('pc', 2))
V('px', 'x views: state partialled out (4 PCs) + ORACLE labels', partial=('pc', 4), pviews=XV, **ORA)
V('px', 'x views osc + sh only (no slow), 4 PCs out', partial=('pc', 4), pviews=XV, groups=[{k: X24[k] for k in ('osc', 'sh')}])
V('px', 'x views: 4 PCs out, heads ignore the gate', partial=('pc', 4), pviews=XV, nogate=True)
V('px', 'x views: 4 PCs out, no retro re-balancing', partial=('pc', 4), pviews=XV, retro=False)
PX = dict(partial=('pc', 3), pviews=XV)
for r_ in (2, 3, 4, 6): V('tp', f'teacher: state regression out, {r_} PCs (gated, replaces re-balancing)', tpart=r_)
V('tp', 'teacher: state regression out, 3 PCs, ungated', tpart=3, tgated=False); V('tp', 'teacher: state regression out, 3 PCs, on top of the re-balanced targets', tpart=3, tkeep=True)
V('tp', 'teacher: state regression out, 3 PCs, on top, ungated', tpart=3, tkeep=True, tgated=False)
for r_ in (2, 3, 4): V('tp', f'output: state regression out, {r_} PCs (gated)', opart=r_)
V('tp', 'output: state regression out, 3 PCs, ungated', opart=3, ogated=False)
V('tp', 'x views 3 PCs out + teacher 3 PCs out', **PX, tpart=3); V('tp', 'x views 3 PCs out + teacher 3 PCs out (on top)', **PX, tpart=3, tkeep=True)
V('tp', 'x views 3 PCs out + teacher 3 PCs + output 3 PCs', **PX, tpart=3, opart=3); V('tp', 'x views 3 PCs out + output 3 PCs', **PX, opart=3)
V('tp', 'x views 3 PCs out (reference)', **PX)
for b_ in (0.5, 1.0): V('back', f'third round (x heads teach the co-taught heads), weight {b_}, x views as v24', back=b_); V('back', f'third round, weight {b_}, x views 3 PCs out', back=b_, **PX)
V('back', 'third round 1.0 incl. x heads, x views 3 PCs out', back=1.0, back_x=True, **PX); V('back', 'third round 1.0, x views 3 PCs out, x exponents x1.5', back=1.0, **PX, groups=[xs(1.5)])
V('back', 'third round 1.0, x views 3 PCs out + ORACLE labels', back=1.0, **PX, **ORA)
for e in (0.5, 1.0): V('self', f'own earlier outputs in the second-round targets ^{e}', spk=e); V('self', f'own earlier outputs in the x-head targets ^{e}', sxk=e)
V('self', 'own earlier outputs in both ^0.5, x views 3 PCs out', spk=0.5, sxk=0.5, **PX)
def FB(r_=3, b_=0.5, **kw): return dict(dict(partial=('pc', r_), pviews=XV, back=b_), **kw)
V('fin', 'R: x views 3 PCs out + third round 0.5', **FB())
for r_ in (2, 4): V('fin', f'R with {r_} PCs', **FB(r_))
for b_ in (0.25, 0.75): V('fin', f'R with third-round weight {b_}', **FB(3, b_))
V('fin', 'R, x exponents x1.5', **FB(groups=[xs(1.5)])); V('fin', 'R, x exponents x0.67', **FB(groups=[xs(2 / 3)])); V('fin', 'R + third round for the x heads too', **FB(back_x=True))
V('fin', 'R + teacher state regression 3 PCs (on top, ungated)', **FB(tpart=3, tkeep=True, tgated=False)); V('fin', 'R + teacher state regression 3 PCs (on top, gated)', **FB(tpart=3, tkeep=True))
V('fin', 'R, heads ignore the gate', **FB(nogate=True)); V('fin', 'R, gate threshold 0.6 (width 0.3)', **FB(gate_lo=0.6, gate_width=0.3)); V('fin', 'R, no retro re-balancing', **FB(retro=False))
V('fin', 'R + ORACLE labels', **FB(), **ORA); V('fin', 'R, third round only for O and D', **FB(), back_only=('O', 'D'))
V('fin2', 'R4: x views 4 PCs out + third round 0.5', **FB(4)); V('fin2', 'R4, two back-teaching iterations', **FB(4, back_iters=2)); V('fin2', 'R4, three back-teaching iterations', **FB(4, back_iters=3))
DV = {'zR': (0.3, 0.15)}; DA = {'z' + k: (0.3, 0.1) for k in 'SFIR'}
V('fin2', 'R4 + zR as x head (partialled), 0.15', **FB(4, groups=[{**X24, **DV}], pviews=XV + ('zR',))); V('fin2', 'R4 + zS zF zI zR as x heads (partialled), 0.1', **FB(4, groups=[{**X24, **DA}], pviews=XV + tuple(DA)))
V('fin2', 'R4 + L as x head (partialled), 0.15', **FB(4, groups=[{**X24, 'L': (0.3, 0.15)}], pviews=XV + ('L',))); V('fin2', 'R4, gate threshold 0.6 (width 0.3)', **FB(4, gate_lo=0.6, gate_width=0.3))
V('fin2', 'R4, gate 0.6, third round for the x heads too', **FB(4, gate_lo=0.6, gate_width=0.3, back_x=True)); V('fin2', 'R4, third-round weight 0.25', **FB(4, 0.25)); V('fin2', 'R4, x exponents x1.5', **FB(4, groups=[xs(1.5)]))
V('fin2', 'R5: 5 PCs', **FB(5)); V('fin2', 'R4, own earlier outputs in the x-head targets ^0.5', **FB(4, sxk=0.5))
G6 = dict(gate_lo=0.6, gate_width=0.3)
for it in (4, 6): V('fin3', f'R4, {it} back-teaching iterations', **FB(4, back_iters=it))
for b_ in (0.75, 1.0): V('fin3', f'R4, 3 iterations, weight {b_}', **FB(4, b_, back_iters=3))
V('fin3', 'R3, 3 iterations', **FB(3, back_iters=3)); V('fin3', 'R4, 3 iterations, gate threshold 0.6', **FB(4, back_iters=3, **G6)); V('fin3', 'R4, 3 iterations, x exponents x1.5', **FB(4, back_iters=3, groups=[xs(1.5)]))
V('fin3', 'R4, 3 iterations + ORACLE labels', **FB(4, back_iters=3), **ORA); V('fin3', 'R4, 3 iterations, no retro re-balancing', **FB(4, back_iters=3, retro=False))
V('fin3', '3 iterations WITHOUT state partialling (x views as v24)', back=0.5, back_iters=3); V('fin3', 'R4, 3 iterations, weight 0.75, gate 0.6', **FB(4, 0.75, back_iters=3, **G6))
V('fin3', 'R6, 3 iterations', **FB(6, back_iters=3)); V('fin3', 'R2, 3 iterations', **FB(2, back_iters=3))
for it in (1, 2, 3, 4, 6, 10, 15): V('fin4', f'C4-{it}: x views 4 PCs out, {it} co-training pass(es), weight 0.5', **FB(4, back_iters=it))
V('fin4', 'C4-6, gate threshold 0.6', **FB(4, back_iters=6, **G6)); V('fin4', 'C4-10, gate threshold 0.6', **FB(4, back_iters=10, **G6)); V('fin4', 'C3-6: 3 PCs, 6 passes', **FB(3, back_iters=6)); V('fin4', 'C5-6: 5 PCs, 6 passes', **FB(5, back_iters=6))
V('fin4', 'C4-6, weight 0.35', **FB(4, 0.35, back_iters=6)); V('fin4', 'C4-6, weight 0.7', **FB(4, 0.7, back_iters=6)); V('fin4', 'C4-6, x exponents x1.5', **FB(4, back_iters=6, groups=[xs(1.5)]))
V('fin4', 'C4-6, no retro re-balancing', **FB(4, back_iters=6, retro=False)); V('fin4', 'C4-6 + ORACLE labels', **FB(4, back_iters=6), **ORA); V('fin4', 'C4-6, heads ignore the gate', **FB(4, back_iters=6, nogate=True))
V('fin4', 'C4-6, gate 0.6, + teacher state regression 3 PCs (on top, ungated)', **FB(4, back_iters=6, tpart=3, tkeep=True, tgated=False, **G6))
V('rec', 'RECOMMENDED: C4-6, gate 0.6, back-teaching off for recognised streams', **FB(4, back_iters=6, back_g=True, **G6)); V('rec', 'C4-6, gate 0.3 (v24), back-teaching off for recognised streams', **FB(4, back_iters=6, back_g=True))
V('rec', 'C4-4, gate 0.6, back-teaching off for recognised streams', **FB(4, back_iters=4, back_g=True, **G6)); V('rec', 'C3-6, gate 0.6, back-teaching off for recognised streams', **FB(3, back_iters=6, back_g=True, **G6))
V('rec', 'RECOMMENDED + ORACLE labels', **FB(4, back_iters=6, back_g=True, **G6), **ORA)
# (b) the package's posterior in the targets
for e in (0.5, 1.0): V('pk', f'x-head targets x package posterior ^{e}', xpk=e); V('pk', f'second-round targets of the co-taught heads x package posterior ^{e}', cpk=e)
V('pk', 'both, ^0.5', xpk=0.5, cpk=0.5)

def _job(j):
    fold, mode, seed, name = j; kw = dict(VAR[name]); pre = kw.pop('pre', None); ss = sessions(fold, mode, seed); outs = []; dg = {}
    for s in ss:
        if pre: s = PRE[pre](s)
        o, d = engine(s, **kw); outs.append(o)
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
        with Pool(procs or int(os.environ.get('R11_PROCS', 6))) as pool, open(STORE, 'a') as f:
            for k, res in pool.imap_unordered(_job, todo, chunksize=4): f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
        print(f'[r11] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def table(done, name, folds=FOLDS, orders=ORDERS):
    out = {}
    for kind, os_ in orders.items():
        per = np.array([[done[jk(f, m, s, name)]['score'] for f in folds] for (m, s) in os_]); b = np.sum([[done[jk(f, m, s, name)]['bins'] for f in folds] for (m, s) in os_], (0, 1))
        out[kind] = dict(mean=float(per.mean()), per=per.mean(0), draws=per.mean(1), bins=100 * b[:, 0] / b[:, 1])
    out['worst'] = min(out[k]['mean'] for k in orders); return out

def show(done, names, ref='v24', folds=FOLDS, per=True, orders=ORDERS):
    R = table(done, ref, folds, orders); res = {}; kinds = list(orders)
    print('%-64s %s | worst || gain vs %s: %s || people up (random) | sd of gain over random draws' % ('TEN STRANGERS, REAL FOLD PACKAGES' if folds is FOLDS else str(folds), ' | '.join(k[:6] for k in kinds), ref, ' | '.join(k[:6] for k in kinds)))
    for nme in names:
        try: r = table(done, nme, folds, orders)
        except KeyError: continue
        res[nme] = r; kr_ = 'random permutation'; dp = r[kr_]['per'] - R[kr_]['per']; gd = r[kr_]['draws'] - R[kr_]['draws']
        print('%-64s %s | %5.2f || %s || %2d/%d | %.2f' % (nme[:64], ' | '.join('%5.2f' % r[k]['mean'] for k in kinds), r['worst'], ' | '.join('%+5.2f' % (r[k]['mean'] - R[k]['mean']) for k in kinds), (dp > 0.05).sum(), len(dp), gd.std(ddof=1) if len(gd) > 1 else 0), flush=True)
        if per: print('%64s per person (random) %s | by position %s' % ('', ' '.join('%+5.1f' % v for v in dp), ' '.join('%4.1f' % v for v in r[kr_]['bins'])))
    return res

def nested(done, names, ref='v24', folds=FOLDS, orders=ORDERS, crit='worstgain'):
    """leave-one-person-out selection among `names` (and the reference): the variant with the best worst-order GAIN on the other nine people."""
    cand = [ref] + [n for n in names if n != ref]; M = np.array([[table(done, n, folds, orders)[k]['per'] for k in orders] for n in cand]); vals = np.zeros((len(orders), len(folds))); picks = []
    for i in range(len(folds)):
        gn = np.delete(M, i, 2).mean(2) - np.delete(M[0], i, 1).mean(1); j = int(gn.min(1).argmax()); picks.append(cand[j]); vals[:, i] = M[j, :, i]
    return dict(gain=dict(zip(orders, (vals.mean(1) - M[0].mean(1)).round(2).tolist())), picks={n: picks.count(n) for n in sorted(set(picks))})

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        worst = 0.0; rep = json.load(open(ROOT + '/reports/track2/loso-order.json')); dsc = 0.0; nchk = 0
        for f in FOLDS + KNOWN:
            for (m, s) in ALL:
                if not have(f, m, s): continue
                ss = sessions(f, m, s, light=True); rows = np.concatenate([x['rows'] for x in ss]); P = np.concatenate([x['P'] for x in ss]); o = np.concatenate([engine(x)[0] for x in ss]); worst = max(worst, float(np.abs(o - P).max())); nchk += 1
                if f in FOLDS and s < len(rep['people'][f[5:]]['g-v24'][m]['draw_scores']): dsc = max(dsc, abs(score(rows, P)[0] - rep['people'][f[5:]]['g-v24'][m]['draw_scores'][s]))
            print(f, 'passes checked so far', nchk, '| max |engine(v24 design) - package output| = %.1e | max |recorded package score - loso-order.json draw score| = %.2f' % (worst, dsc), flush=True)
    elif cmd == 'known':        # recognised people (S1k2: one released session, S1k3: two): score of the split per order, change against v24
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; done = run(names + ['v24'], folds=KNOWN)
        for f in KNOWN:
            R = table(done, 'v24', [f]); print(f'RECOGNISED {f}: ' + ' | '.join(k[:6] for k in ORDERS) + ' || change vs v24')
            for n in ['v24'] + names:
                r = table(done, n, [f]); print('  %-62s %s || %s' % (n[:62], ' | '.join('%5.2f' % r[k]['mean'] for k in ORDERS), ' | '.join('%+5.2f' % (r[k]['mean'] - R[k]['mean']) for k in ORDERS)), flush=True)
    elif cmd == 'run':
        names = [n for g in sys.argv[2:] for n in GROUPS[g]]
        if os.environ.get('R11_ORDERS'):          # preliminary runs on a subset: R11_ORDERS="shuffle:0,shuffle:1" (folds that have all of them)
            od = [(a.split(':')[0], int(a.split(':')[1])) for a in os.environ['R11_ORDERS'].split(',')]; fo = [f for f in FOLDS if all(have(f, m, s_) for m, s_ in od)]; kinds = {}
            for m, s_ in od: kinds.setdefault({'chrono': 'chronological', 'task': 'grouped by task', 'shuffle': 'random permutation', 'runshuffle': 'runs shuffled'}[m], []).append((m, s_))
            kinds.setdefault('random permutation', od[:1]); done = run(names + ['v24'], fo, od); print('folds', fo); show(done, names, folds=fo, orders=kinds, per='PER' in os.environ); sys.exit()
        done = run(names + ['v24']); show(done, names, per='NOPER' not in os.environ)
        lab = [n for n in names if 'ORACLE' not in n and n != 'v24']
        if lab: print('nested (leave-one-person-out, best worst-order gain on the other nine):', nested(done, lab))
