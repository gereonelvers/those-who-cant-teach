"""Round 10 runner: variants of the generalised heads (track2/insession_r10_engine) on the decomposed ten-stranger bed (track2/insession_r10_lib).
One job = (person, order, teacher seed set, variant) -> per-cell balanced accuracy, per-window correctness by delivered position, diagnostics.
Store: .cache/track2/bed/r10/results.jsonl (append-only; keyed by person, order, seed set, variant name).
  python -m track2.insession_r10_run check              v22 through the engine == the real package (round-8 store), base == round-8 base
  python -m track2.insession_r10_run run <group> [...]  run the variants of a group (see VAR) and print the table"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_r10_lib import *
from track2.insession_r10_engine import engine, V22, XS
STORE = C10 + '/results.jsonl'
VAR = {}; GROUPS = {}
def V(group, name, **kw): VAR[name] = kw; GROUPS.setdefault(group, []).append(name)

O100 = {**V22, 'O': (0.1, 1.0)}
V('bound', 'base'); V('bound', 'v22'); V('bound', 'ORACLE v22 heads', teacher='oracle'); V('bound', 'ORACLE O 1.0', teacher='oracle', spec=O100)
V('bound', 'ORACLE v22 heads + tri3 feats (causal align, cz)', teacher='oracle', xspec=XS, xteach='T')
V('bound', 'ORACLE v22 heads + tri3 feats, no ramp', teacher='oracle', xspec=XS, xteach='T', t_full=0.0)
V('bound', 'ORACLE v22 heads, no ramp', teacher='oracle', t_full=0.0)
V('bound', 'v22, no ramp', t_full=0.0)

V('retro', 'teacher re-aligned with the WHOLE session (non-causal bound)', teacher='retro', retro='final')
V('retro', 're-balance over all delivered (nbset all)', nbset='all')
V('retro', 'whole-session alignment (bound) + re-balance all', teacher='retro', retro='final', nbset='all')
V('retro', 'LOO re-scoring, 2 rounds', co='loo', rounds=2); V('retro', 'LOO re-scoring, 3 rounds', co='loo', rounds=3); V('retro', 'LOO re-scoring, 5 rounds', co='loo', rounds=5)
V('retro', 're-balance all + LOO 2 rounds', nbset='all', co='loo', rounds=2); V('retro', 're-balance all + LOO 3 rounds', nbset='all', co='loo', rounds=3)
V('retro', 'one round (no co-teaching)', co='none')
V('x', 'x swap, arrival', xspec=XS); V('x', 'x swap, LOO consensus', xspec=XS, xco='loo'); V('x', 'x swapT, arrival', xspec=XS, xteach='swapT'); V('x', 'x swapT, LOO consensus', xspec=XS, xteach='swapT', xco='loo')
V('x', 'x taught by tri3 (self-training)', xspec=XS, xteach='T'); V('x', 'x swap, arrival, back-teaching', xspec=XS, xback=True); V('x', 'x swapT, arrival, back-teaching', xspec=XS, xteach='swapT', xback=True)
V('x', 'x swap, arrival, exponents x0.5', xspec={k: (l, a / 2) for k, (l, a) in XS.items()}); V('x', 'x swap, arrival, osc only', xspec={'osc': XS['osc']})

for fk in ('mem', 'fus', 'geo'):
    V('cal', f'teacher calibrated ({fk}), state balance arrival', teacher='retro', retro=f'cal-{fk}'); V('cal', f'teacher calibrated ({fk}), no state balance', teacher='retro', retro=f'cal-{fk}', nbset='none')
V('cal', 'teacher calibrated (mem), state balance all', teacher='retro', retro='cal-mem', nbset='all'); V('cal', 'teacher calibrated (mem, n0 6), no state balance', teacher='retro', retro='cal-mem-6', nbset='none')
V('cal', 'raw teacher, no state balance (control)', nbset='none')
V('time', 'ORACLE-TIME neighbours for every balance (K 10)', nbmode='time'); V('time', 'ORACLE-TIME neighbours, K 6', nbmode='time', K=6); V('time', 'ORACLE-TIME neighbours, K 20', nbmode='time', K=20)
V('time', 'ORACLE-TIME neighbours + ORACLE labels', nbmode='time', teacher='oracle')
V('bias', 'DIAG teacher bias of each whole RUN removed (non-causal, true run ids), no state balance', teacher='retro', retro='runfree', nbset='none')
V('bias', 'DIAG teacher bias of the whole SESSION removed (non-causal), no state balance', teacher='retro', retro='sessfree', nbset='none')
V('bias', 'DIAG run bias removed + state balance arrival', teacher='retro', retro='runfree')
V('bias', 'DIAG run bias removed + ORACLE labels for round 2 only', teacher='retro', retro='runfree', nbset='none', t_full=45.0)
V('run', 'ORACLE-RUN retro balance (causal, true run ids)', nbset='run'); V('run', 'ORACLE-RUN retro balance, k0 1', nbset='run', rk0=1.0); V('run', 'ORACLE-RUN retro balance, k0 6', nbset='run', rk0=6.0)
V('run', 'ORACLE-TIME retro balance, K 10', nbset='all', nbmode='time'); V('run', 'ORACLE-TIME retro balance, K max(10, t/6)', nbset='all', nbmode='time', kfrac=1 / 6)
V('run', 'retro balance (state), K max(10, t/6)', nbset='all', kfrac=1 / 6); V('run', 'retro balance (state), K max(10, t/10)', nbset='all', kfrac=0.1)
V('run', 'ORACLE-RUN retro balance + LOO 3 rounds', nbset='run', co='loo', rounds=3)
XT = dict(xspec=XS, xteach='swapT', xco='loo')
def xs(f=1.0, lam=None, keys=('osc', 'sh', 'slow')): return {k: (lam or XS[k][0], XS[k][1] * f) for k in keys}
V('x2', 'X', **XT); V('x2', 'X, raw features (no running z-score)', **XT, xfeat='raw'); V('x2', 'X, exponents x0.5', **{**XT, 'xspec': xs(0.5)}); V('x2', 'X, exponents x1.5', **{**XT, 'xspec': xs(1.5)})
V('x2', 'X, ridge 0.1', **{**XT, 'xspec': xs(lam=0.1)}); V('x2', 'X, ridge 1.0', **{**XT, 'xspec': xs(lam=1.0)}); V('x2', 'X, osc + sh', **{**XT, 'xspec': xs(keys=('osc', 'sh'))}); V('x2', 'X, osc + slow', **{**XT, 'xspec': xs(keys=('osc', 'slow'))})
V('x2', 'X, target sharpening 2', **XT, xgamma=2.0); V('x2', 'X, target sharpening 8', **XT, xgamma=8.0); V('x2', 'X, x heads from window 24', **XT, xmin_n=24)
V('x2', 'X + retro balance all', **XT, nbset='all'); V('x2', 'X + retro balance all + LOO 3 rounds', **XT, nbset='all', co='loo', rounds=3); V('x2', 'X + LOO 2 rounds', **XT, co='loo', rounds=2)
V('x2', 'X + LOO 3 rounds', **XT, co='loo', rounds=3)
V('r8', 'r8 emulation: self-taught x heads refine the teacher (both rounds), not in the product', xspec=XS, xteach='T', xback='both', xout=False)
V('r8', 'self-taught x heads in the product only', xspec=XS, xteach='T'); V('r8', 'self-taught x heads: refine the teacher AND in the product', xspec=XS, xteach='T', xback='both')
RF = dict(teacher='retro', retro='runfree', nbset='none')
V('r8', 'DIAG run-bias-free teacher', **RF); V('r8', 'DIAG run-bias-free teacher + r8 emulation', **RF, xspec=XS, xteach='T', xback='both', xout=False)
V('r8', 'DIAG run-bias-free teacher + self-taught x heads in the product only', **RF, xspec=XS, xteach='T')
GROUPS['final'] = ['base', 'X', 'X, exponents x0.5', 'X + retro balance all', 'x taught by tri3 (self-training)', 'ORACLE v22 heads', 'ORACLE v22 heads + tri3 feats (causal align, cz)']
V('em', 'ORACLE-RUN causal offsets per true run (EM, n0 3), no state balance', teacher='retro', retro='runem-3', nbset='none'); V('em', 'ORACLE-RUN causal offsets (EM, n0 1)', teacher='retro', retro='runem-1', nbset='none')
V('em', 'ORACLE-RUN causal offsets (EM, n0 3) + state balance arrival', teacher='retro', retro='runem-3')
for kk in (4, 6, 9): V('em', f'state clusters k {kk}: causal offsets per cluster (EM, n0 3), no state balance', teacher='retro', retro=f'clem-{kk}-3', nbset='none')
V('em', 'state clusters k 6: offsets per cluster + state balance arrival', teacher='retro', retro='clem-6-3')
V('state', 'neighbours from the UN-SCALED state vector (K 10)', nbmode='gram'); V('state', 'un-scaled neighbours, K 15', nbmode='gram', K=15); V('state', 'un-scaled neighbours, K 20', nbmode='gram', K=20); V('state', 'un-scaled neighbours, K 6', nbmode='gram', K=6)
V('state', 'un-scaled state for detector and neighbours (K 10)', state='unscaled'); V('state', 'un-scaled neighbours + retro balance all', nbmode='gram', nbset='all')
V('state', 'un-scaled neighbours + retro balance all, K max(10, t/10)', nbmode='gram', nbset='all', kfrac=0.1); V('state', 'un-scaled neighbours + X', nbmode='gram', **XT)
V('state', 'un-scaled neighbours + X, exponents x0.5', nbmode='gram', **{**XT, 'xspec': xs(0.5)}); V('state', 'un-scaled neighbours + ORACLE labels', nbmode='gram', teacher='oracle')
XH = {**XT, 'xspec': xs(0.5)}
V('final2', 'F1: X heads (exponents 0.3 / 0.15 / 0.15)', **XH); V('final2', 'F2: un-scaled state vector', state='unscaled'); V('final2', 'F3: X heads + un-scaled state vector', state='unscaled', **XH)
V('final2', 'F4: X heads + un-scaled state + retro balance', state='unscaled', nbset='all', **XH); V('final2', 'F5: un-scaled state + retro balance', state='unscaled', nbset='all')
V('final2', 'F6: X heads (exponents 0.6 / 0.3 / 0.3) + un-scaled state vector', state='unscaled', **XT); V('final2', 'F7: X heads + un-scaled state, K 15', state='unscaled', K=15, **XH)
V('final2', 'ORACLE v22 heads, un-scaled state', state='unscaled', teacher='oracle'); V('final2', 'ORACLE v22 heads + tri3 feats, un-scaled state', state='unscaled', teacher='oracle', xspec=XS, xteach='T')
V('final2', 'F8: X heads + un-scaled state + detector-gated retro balance', state='unscaled', nbset='allg', **XH); V('final2', 'F9: un-scaled state + detector-gated retro balance', state='unscaled', nbset='allg')
V('final2', 'F10: X heads + detector-gated retro balance (package state vector)', nbset='allg', **XH)
ORDERS15 = {**ORDERS, 'random permutation': [f'random:{s}' for s in range(1, 16)]}

_S = {}
def inputs(P, order, tset='a', xfeat=None, retro=None):
    """list of per-session engine inputs."""
    X, meta, ch, sf = data(); key = (P, order, tset)
    if key not in _S:
        st = static(P) if P not in _S else _S[P]; _S[P] = st; d = dyn(P, order, tset); out = []; k = 0; sn = static_n(P)
        crank = {g: i for oc in session_orders(P, 'chrono') for i, g in enumerate(oc)}
        for o, loc in stream_index(P, order):
            n = len(o); assert (d['rows'][k:k + n] == o).all()
            out.append(dict(rows=o, loc=loc, GN=sn['G_N'][np.ix_(loc, loc)], nscale=float(sn['scale']), run=np.asarray(meta['run'][o]).astype(int), tpos=np.array([crank[g] for g in o], float), G={v: st['G_' + v][np.ix_(loc, loc)] for v in 'ODAES'}, nS=int(st['nS']), nD=int(st['nD']), p=d['p'][k:k + n], t3=d['t3'][k:k + n], y=meta['y'][o])); k += n
        _S[key] = out
    out = [dict(s, G=dict(s['G'])) for s in _S[key]]
    if xfeat:
        for s, g in zip(out, xgram(P, order, tset[0], xfeat)): s['G'].update(g)
    if retro:
        for j, (s, R) in enumerate(zip(out, retro_fn(P, order, tset[0], retro))): s['R'] = R
    return out

def causal_cz(F):
    """running z-score with the causal floor of insession_stream6.SelfRefinedTeacher._norm (window t uses windows 0..t)."""
    F = F.astype(np.float64); n = np.arange(1, len(F) + 1)[:, None]; m = np.cumsum(F, 0) / n; sd = np.sqrt(np.maximum(np.cumsum(F * F, 0) / n - m * m, 0.0)); sd[0] = 1.0
    cs = np.cumsum(np.where(n > 5, sd, 0.0), 0); floor = 0.1 * np.maximum(np.where(n > 5, cs / np.maximum(n - 5, 1), sd), 1e-6); return (F - m) / np.maximum(sd, floor)

def xgram(P, order, tset, kind):
    """Gram matrices of the tri3 head inputs per session.  kind 'causal': features under the alignment of the arrival step, osc / slow with the running
    z-score (as round 8); 'raw': the same without any z-score; 'final': NON-causal diagnostic (alignment and z-score of the whole session)."""
    fp = f'{C10}/xgram-{kind}-{P}-{order.replace(":", "")}{"" if tset == "a" else "-" + tset}.npz'
    if not os.path.exists(fp):
        out = {}
        for j, f in enumerate(tri3_feats(P, order, 'final' if kind == 'final' else 'causal', tset)):
            for v in ('osc', 'sh', 'slow'):
                Z = f[v].astype(np.float64)
                if v != 'sh' and kind != 'raw': Z = causal_cz(Z) if kind == 'causal' else (Z - Z.mean(0)) / np.maximum(Z.std(0), 1e-6)
                out[f'{v}{j}'] = (Z @ Z.T).astype(np.float32)
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    z = np.load(fp); return [{v: z[f'{v}{j}'].astype(np.float64) for v in ('osc', 'sh', 'slow')} for j in range(len(z.files) // 3)]

def retro_fn(P, order, tset, kind):
    """per session: R(t) -> (t + 1, 3) raw fused teacher posteriors of windows 0..t as known at step t.
    'final' NON-causal bound: every window under the whole-session whitener."""
    if kind in ('runfree', 'sessfree'):      # NON-causal diagnostics: teacher bias removed with the offsets of the whole session / of each whole run (true run ids)
        from track2.insession_r10_calib import calibrated
        X, meta, ch, sf = data(); out = []
        for (o, loc), Z in zip(stream_index(P, order), tri3_logits(P, order, tset)):
            run = np.asarray(meta['run'][o]); Pf = np.empty((len(o), 3))
            if kind == 'sessfree': Pf = calibrated(Z, 'fus')[0]
            else:
                for u in np.unique(run): Pf[run == u] = calibrated(Z[run == u], 'fus')[0]
            out.append(lambda t, Pf=Pf: Pf[:t + 1])
        return out
    if kind.startswith(('runem', 'clem')):   # causal group-wise offsets: 'runem-<n0>' true run ids (ORACLE), 'clem-<k>-<n0>' label-free state clusters
        from track2.insession_r10_calib import group_em, state_clusters
        X, meta, ch, sf = data(); st_ = static(P); parts = kind.split('-'); out = []
        for (o, loc), Z in zip(stream_index(P, order), tri3_logits(P, order, tset)):
            run = np.asarray(meta['run'][o]); GSs = st_['G_S'][np.ix_(loc, loc)]
            def mk(Z=Z, run=run, GSs=GSs):
                st = {}; cs = {}
                if parts[0] == 'runem': return lambda t: group_em(Z, run, t, float(parts[1]), st)
                return lambda t: group_em(Z, state_clusters(GSs, t, int(parts[1]), state=cs), t, float(parts[2]), st)
            out.append(mk())
        return out
    if kind.startswith('cal'):       # 'cal-<mem|fus|geo>[-n0]': session-calibrated teacher (insession_r10_calib), offsets re-fitted at every step on the delivered windows
        from track2.insession_r10_calib import calibrated
        _, fk, *rest = kind.split('-'); n0 = float(rest[0]) if rest else 0.0
        def mk(Z):
            st = {'b': None}
            def R(t):
                P, st['b'] = calibrated(Z[:t + 1], fk, n0, st['b'], iters=30 if st['b'] is None else 8); return P
            return R
        return [mk(Z) for Z in tri3_logits(P, order, tset)]
    from track2.insession_r10_align import final_post
    z = final_post(P, order, tset); assert kind == 'final'
    return [(lambda t, F=z[f'F{j}'][:, 3].astype(np.float64): F[:t + 1] / F[:t + 1].sum(1, keepdims=True)) for j in range(len([k for k in z.files if k.startswith('F')]))]

def jkey(P, order, tset, name): return json.dumps([P, order, tset, name])

def _job(j):
    P, order, tset, name = j; kw = dict(VAR[name]); t0 = time.time()
    xfeat = kw.pop('xfeat', 'causal' if kw.get('xspec') else None); retro = kw.pop('retro', None); ss = inputs(P, order, tset, xfeat, retro)
    rows = np.concatenate([s['rows'] for s in ss]); y = np.concatenate([s['y'] for s in ss]); pos = np.concatenate([np.arange(len(s['rows'])) for s in ss]); dg = {}
    bs = SETTINGS['B-like' if tset.endswith('B') else 'A']['bal_step']
    if name == 'base': out = np.concatenate([base_out(s['p'], bs) for s in ss])
    else:
        res = [engine(s, **dict(dict(bal_step=bs), **kw)) for s in ss]; out = np.concatenate([r[0] for r in res])
        for k in ('teach_acc', 'xteach_acc'):
            v = [np.mean(r[1][k][-20:]) for r in res if len(r[1][k])]
            if v: dg[k] = float(np.mean(v))
        dg['w'] = float(np.mean([r[1]['w'][-1] for r in res]))
    ok = out.argmax(1) == y
    return jkey(*j), dict(cells=cells(rows, out), bins=[[int(ok[(pos >= a) & (pos < b)].sum()), int(((pos >= a) & (pos < b)).sum())] for a, b in BINS], diag=dg, sec=round(time.time() - t0, 1))

def load():
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try: d = json.loads(line); done[d['key']] = d['res']
            except Exception: pass
    return done

def run(names, tset='a', orders=ALL_ORDERS, procs=None, people=PEOPLE):
    done = load(); todo = [(P, o, tset, n) for n in names for o in orders for P in people if jkey(P, o, tset, n) not in done]; t0 = time.time()
    if todo:
        todo.sort(key=lambda j: j[0] not in ('P04', 'P10'))
        with Pool(procs or int(os.environ.get('R10_PROCS', 5))) as pool, open(STORE, 'a') as f:
            for i, (k, res) in enumerate(pool.imap_unordered(_job, todo)):
                f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
        print(f'[r10] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def table(done, name, tset='a', orders=ORDERS):
    """-> {kind: dict(mean, sd over draws, per person (draw mean), bins)}, 'worst'"""
    out = {}
    for kind, os_ in orders.items():
        per = np.array([[np.mean(list(done[jkey(P, o, tset, name)]['cells'].values())) for P in PEOPLE] for o in os_])        # draws x people
        b = np.sum([[done[jkey(P, o, tset, name)]['bins'] for P in PEOPLE] for o in os_], (0, 1)); dg = [done[jkey(P, o, tset, name)]['diag'] for P in PEOPLE for o in os_]
        out[kind] = dict(mean=float(per.mean()), sd=float(per.mean(1).std()) if len(os_) > 1 else None, per=per.mean(0), draws=per.mean(1), bins=100 * b[:, 0] / b[:, 1],
                         teach=100 * np.mean([d['teach_acc'] for d in dg]) if dg and 'teach_acc' in dg[0] else None, xteach=100 * np.mean([d['xteach_acc'] for d in dg]) if dg and 'xteach_acc' in dg[0] else None)
    out['worst'] = min(out[k]['mean'] for k in orders); return out

def show(done, names, ref='v22', tset='a', bins=True, per=False, orders=ORDERS):
    R = table(done, ref, tset, orders); res = {}
    print('%-58s %s | worst || gain vs %s: %s | worst-case || people up (random) | sd over random draws' % ('', ' | '.join(k[:6] for k in ORDERS), ref, ' | '.join(k[:6] for k in ORDERS)))
    for nme in names:
        r = table(done, nme, tset, orders); res[nme] = r; g = {k: r[k]['mean'] - R[k]['mean'] for k in ORDERS}; dp = r['random permutation']['per'] - R['random permutation']['per']
        gd = r['random permutation']['draws'] - R['random permutation']['draws']
        print('%-58s %s | %5.2f || %s | %+5.2f || %2d/10 | %.2f%s' % (nme[:58], ' | '.join('%5.2f' % r[k]['mean'] for k in ORDERS), r['worst'], ' | '.join('%+5.2f' % g[k] for k in ORDERS), r['worst'] - R['worst'], (dp > 0.05).sum(), gd.std(),
              ('  teach %.1f' % r['random permutation']['teach'] if r['random permutation']['teach'] else '') + ('  xteach %.1f' % r['random permutation']['xteach'] if r['random permutation']['xteach'] else '')), flush=True)
        if bins: print('%58s by position (random): %s   (chrono): %s' % ('', ' '.join('%4.1f' % v for v in r['random permutation']['bins']), ' '.join('%4.1f' % v for v in r['chronological']['bins'])))
        if per: print('%58s per person (random): %s' % ('', ' '.join('%+5.1f' % v for v in dp)))
    return res

def nested(done, names, ref='v22', tset='a', orders=ORDERS):
    """leave-one-person-out selection among `names` (and the reference) by the worst order on the other nine people."""
    cand = [ref] + [n for n in names if n != ref]; M = np.array([[table(done, n, tset, orders)[k]['per'] for k in ORDERS] for n in cand])       # cfg x order x person
    vals = np.zeros((4, 10)); picks = []
    for i in range(10):
        j = int(np.delete(M, i, 2).mean(2).min(1).argmax()); picks.append(cand[j]); vals[:, i] = M[j, :, i]
    g = vals.mean(1) - M[0].mean(1); return dict(gain=dict(zip(ORDERS, g.round(2).tolist())), worst=round(float(vals.mean(1).min() - M[0].mean(1).min()), 2), picks={n: picks.count(n) for n in sorted(set(picks))})

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        d8 = {}
        for line in open(BED + '/results-r8.jsonl'):
            try: d = json.loads(line); d8[d['key']] = d['res']
            except Exception: pass
        worst = {'v22': 0.0, 'base': 0.0}
        for P in PEOPLE:
            for o in ('chrono', 'random:1', 'runs:2', 'task'):
                for nme, n8 in (('v22', 'v22 (plain teacher)'), ('base', 'base')):
                    k, res = _job((P, o, 'a', nme)); ref = d8[json.dumps([P, 'A', n8, o, 'a'])]['cells']; worst[nme] = max(worst[nme], max(abs(res['cells'][c] - ref[c]) for c in ref))
            print(P, 'max |engine - real package| cell difference so far:', worst, flush=True)
    elif cmd == 'run15':        # the final group with 15 random draws
        tset = os.environ.get('R10_TSET', 'a'); names = GROUPS['final2']; allo = [o for v in ORDERS15.values() for o in v]; done = run(names + ['v22', 'base'], tset, allo); show(done, ['base'] + names, tset=tset, per=True, orders=ORDERS15)
        print('nested (leave-one-person-out selection by worst order):', nested(done, [n for n in names if 'ORACLE' not in n], tset=tset, orders=ORDERS15))
    elif cmd == 'run':
        tset = os.environ.get('R10_TSET', 'a'); names = [n for g in sys.argv[2:] for n in GROUPS[g]]; done = run(names + ['v22'], tset); show(done, names, tset=tset, per='PER' in os.environ)
        print('nested (leave-one-person-out selection by worst order):', nested(done, [n for n in names if 'ORACLE' not in n and n != 'base'], tset=tset))
