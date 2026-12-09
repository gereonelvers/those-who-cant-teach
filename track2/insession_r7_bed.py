"""Round 7 bed: RECOGNISED people, package level, CPU, everything recomputed in the delivered order.

Splits (track2.deep_common.KNOWN_SPLITS): S1k2 = fit without P04 / P10 sessions 2-3, test those four sessions; S1k3 = fit without their session 3,
test those two.  Per split:
  fit      track2.proteus_package.fit on the split's training rows with the real gated "B" configuration of track2/reproduce.py (ten views, per-person
           heads, CAR router with calibrated prior `router_calibrate`, k0 5, min_step 0.03, bal_step 0.05, w_max 0.5, g0 0.95, g_pow 3, C_head 0.01,
           C_router 0.001), no deep branches, no pcond2; with the aug / state statistics for the in-session heads.
  teacher  tri3 trained on the split's training rows (Modal volume pnpl-track2-pop:/runs/tri3-<split>-s0/SPLIT_<split>.pt, seeds 0-2), pop_plain.export.
  gate     the bed has only the ROUTER part of the recognition gate: _known = router gate / w_max (StreamModel.step).  The real package uses
           max(router gate, deep person gate) x agreement of the two person estimates (_step_pcond2); the deep part does not exist here.
  stream   StreamModel.step on cached stateless view vectors (== decision; `check`), reset_state per session, any delivery order.
Router diagnostics per delivered window: arg-max person of the accumulated evidence, the gate (_known), first delivered window with gate > 0.5.
  python -m track2.insession_r7_bed fit | check | table"""
import json, os, sys, time, io, contextlib, shutil
import numpy as np
from multiprocessing import Pool
from track2.insession_r6_bed import ROOT, BED, VIEWS, V19_INS, data, cell_scores
SPLITS = {'S1k2': [('P04', '2'), ('P04', '3'), ('P10', '2'), ('P10', '3')], 'S1k3': [('P04', '3'), ('P10', '3')]}
B = dict(views=VIEWS, router_view='le_car', k0=5, min_step=0.03, bal_step=0.05, w_max=0.5, g0=0.95, g_pow=3, C_head=0.01, C_router=0.001, router_calibrate=True)
ROB = {**V19_INS, 'robust': True, 'state_k': 10}
DESIGNS = {'base': None, 'v19': V19_INS, 'robust': ROB, 'robust+detector': {**ROB, 'auto': True, 'z0': 2.0, 'z1': 4.0, 'auto_bal_step': 0.05}}
ORDERS = {'chronological': ['chrono'], 'grouped by task': ['task'], 'random permutation': [f'random:{s}' for s in range(1, 6)], 'runs shuffled': [f'runs:{s}' for s in range(1, 6)]}
STORE = BED + '/results-known.jsonl'

def test_rows(split):
    X, meta, ch, sf = data(); m = np.zeros(len(meta['y']), bool)
    for s, e in SPLITS[split]: m |= (meta['subject'] == s) & (meta['session'].astype(str) == e)
    return np.flatnonzero(m)

def fit_split(split):
    fp = f'{BED}/fit-B-{split}.npz'
    if os.path.exists(fp): return dict(np.load(fp, allow_pickle=False))
    from track2 import proteus_package as pk
    X, meta, ch, sf = data(); te = np.zeros(len(meta['y']), bool); te[test_rows(split)] = True; t0 = time.time(); logs = []
    W = pk.fit(X, meta, np.flatnonzero(~te), sf, ch, {**B, 'insession': ROB}, log=logs.append)
    tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **W); os.replace(tmp, fp); print(f'[r7] fit {split}: {time.time() - t0:.0f}s; ' + ' | '.join(l for l in logs if 'router prior' in l), flush=True); return W

def pop_split(split):
    dst = f'{BED}/pop-{split}.pt'
    if not os.path.exists(dst):
        from track2 import pop_plain
        info = pop_plain.export(f'{BED}/tri3-known/{split}', dst); assert info['fold'] == f'SPLIT:{split}' and info['seeds'] == [0, 1, 2], info
    return dst

def feats_split(split):
    fp = f'{BED}/feats-B-{split}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_submission as sub
        W = fit_split(split); X, meta, ch, sf = data(); r = test_rows(split)
        isq = {v: sub.spd_fn(W[f'{v}_ts_ref'], lambda x: 1. / np.sqrt(x)) for v in VIEWS if sub.parse_view(v)[0] == 'tsg'}; Xp = np.asarray(X[r], np.float64); F = {v: [] for v in VIEWS}
        for s in range(0, len(Xp), 64):
            f = sub.block_features(Xp[s:s + 64], sf, tuple(VIEWS), isq, 1)
            for v in VIEWS: F[v].append(np.asarray(f[v]))
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **{v: np.concatenate(F[v]) for v in VIEWS}); os.replace(tmp, fp)
    return np.load(fp)

def make_known(split, ins, extra=None, cls=None):
    from track2.proteus_submission import StreamModel, PopBranch
    X, meta, ch, sf = data(); W = fit_split(split); ov = dict(insession=ins, max_threads=1, budget_off=True, **(extra or {}))
    with contextlib.redirect_stdout(io.StringIO()):
        m = (cls or StreamModel)(W, dict(sfreq=sf, n_chans=len(ch), n_times=X.shape[-1], n_classes=3, device='cpu'), ov)
    if ins is not None: m.pop = PopBranch(pop_split(split), 'cpu')
    m.reset_state(); return m

def session_orders(split, order):
    """[(person, session, rows in delivered order)]"""
    X, meta, ch, sf = data(); kind, _, seed = order.partition(':'); out = []
    for j, (P, s) in enumerate(SPLITS[split]):
        rr = np.flatnonzero((meta['subject'] == P) & (meta['session'].astype(str) == s)); run = np.asarray(meta['run'][rr]).astype(int); st = meta['start'][rr]; task = meta['task'][rr]
        chrono = rr[np.lexsort((st, run))]
        if kind == 'chrono': o = chrono
        elif kind == 'task': o = rr[np.lexsort((st, run, task))]
        elif kind == 'random': o = np.random.default_rng(7919 * int(seed) + 31 * j + 7).permutation(chrono)
        else:
            rc = np.asarray(meta['run'][chrono]).astype(int); u = list(dict.fromkeys(rc.tolist())); pm = np.random.default_rng(104729 * int(seed) + 31 * j + 7).permutation(len(u)); o = np.concatenate([chrono[rc == u[i]] for i in pm])
        out.append((P, s, o))
    return out

def stream_known(split, ins, order, extra=None, model=None):
    """-> rows, probabilities, router diagnostics per window: (arg-max person correct, gate)"""
    X, meta, ch, sf = data(); F = feats_split(split); r = test_rows(split); pos = {g: i for i, g in enumerate(r)}; Fv = {v: F[v] for v in VIEWS}
    m = model or make_known(split, ins, extra); people = list(m.cfg['people']); rows, out, diag = [], [], []
    for P, s, o in session_orders(split, order):
        m.reset_state(); pi = people.index(P)
        for g in o:
            out.append(m.step({v: Fv[v][pos[g]] for v in VIEWS}, np.asarray(X[g], np.float64))); rows.append(g); diag.append((float(int(np.argmax(m.E)) == pi), float(m._known)))
    return np.array(rows), np.array(out), np.array(diag)

def summarise(split, rows, prob, diag):
    X, meta, ch, sf = data(); cells = cell_scores(rows, prob); res = dict(cells=cells); sess = np.array([f"{a}|{b}" for a, b in zip(meta['subject'][rows], meta['session'][rows])])
    res['router'] = {}
    for s in dict.fromkeys(sess.tolist()):
        d = diag[sess == s]; opened = np.flatnonzero(d[:, 1] > 0.5); res['router'][s] = dict(correct=float(d[:, 0].mean()), gate=float(d[:, 1].mean()), opens=int(opened[0]) if len(opened) else -1)
    return res

def _job(j):
    rows, prob, diag = stream_known(j['split'], DESIGNS[j['design']], j['order']); return json.dumps([j['split'], j['design'], j['order']]), summarise(j['split'], rows, prob, diag)

def run(jobs, store=STORE, fn=_job, procs=6):
    done = {}
    if os.path.exists(store):
        for line in open(store):
            try: d = json.loads(line); done[d['key']] = d['res']
            except Exception: pass
    todo = [j for j in jobs if json.dumps([j['split'], j['design'], j['order']] + ([j['variant']] if 'variant' in j else [])) not in done]
    if todo:
        with Pool(procs) as pool, open(store, 'a') as f:
            for k, res in pool.imap_unordered(fn, todo): f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
    return done

def agg(done, split, design, kind, variant=None):
    """mean over draws: cell mean, P04, P10; router stats (mean over sessions)."""
    v = []
    for o in ORDERS[kind]:
        r = done[json.dumps([split, design, o] + ([variant] if variant is not None else []))]; c = r['cells']; ro = r['router']
        v.append([np.mean(list(c.values())), np.mean([x for a, x in c.items() if a.startswith('P04')]), np.mean([x for a, x in c.items() if a.startswith('P10')]),
                  np.mean([x['correct'] for x in ro.values()]), np.mean([x['gate'] for x in ro.values()]), np.mean([x['opens'] if x['opens'] >= 0 else 999 for x in ro.values()]),
                  np.mean([x['gate'] for a, x in ro.items() if a.startswith('P04')]), np.mean([x['gate'] for a, x in ro.items() if a.startswith('P10')])])
    v = np.array(v); return dict(mean=v.mean(0).round(2).tolist(), lo=float(v[:, 0].min()), hi=float(v[:, 0].max()))

if __name__ == '__main__':
    cmd = sys.argv[1]; X, meta, ch, sf = data()
    if cmd == 'fit':
        for s in SPLITS: fit_split(s); pop_split(s); feats_split(s); print('[r7] ready', s, len(test_rows(s)), 'test windows', flush=True)
    elif cmd == 'check':
        split = 'S1k3'; P, s, o = session_orders(split, 'chrono')[1]; o = o[:40]; F = feats_split(split); r = test_rows(split); pos = {g: i for i, g in enumerate(r)}
        for name, ins in DESIGNS.items():
            m = make_known(split, ins); a = np.array([m.decision(np.asarray(X[g:g + 1], np.float64))[0] for g in o]); m = make_known(split, ins)
            b = np.array([m.step({v: F[v][pos[g]] for v in VIEWS}, np.asarray(X[g], np.float64)) for g in o]); print(f'{split} {name:16s} max |step - decision| = {np.abs(a - b).max():.1e}', flush=True)
    else:
        done = run([dict(split=s, design=d, order=o) for s in SPLITS for d in DESIGNS for os_ in ORDERS.values() for o in os_]); out = {}
        for s in SPLITS:
            print(f'\n{s}: cell mean (P04, P10) per order; random orders: mean of 5 draws [min-max]'); out[s] = {}
            for d in DESIGNS:
                a = {k: agg(done, s, d, k) for k in ORDERS}; out[s][d] = a
                print('  %-16s' % d + ' | '.join('%s %5.2f' % (k[:6], a[k]['mean'][0]) + ('' if len(ORDERS[k]) == 1 else ' [%.1f-%.1f]' % (a[k]['lo'], a[k]['hi'])) + ' (%.1f, %.1f)' % (a[k]['mean'][1], a[k]['mean'][2]) for k in ORDERS), flush=True)
            a = out[s]['base']
            print('  router (base): ' + ' | '.join('%s correct %.2f, gate %.2f (P04 %.2f, P10 %.2f), opens at window %.0f' % (k[:6], a[k]['mean'][3], a[k]['mean'][4], a[k]['mean'][6], a[k]['mean'][7], a[k]['mean'][5]) for k in ORDERS))
        fp = ROOT + '/reports/track2/insession-search-r7.json'; full = json.load(open(fp)) if os.path.exists(fp) else {}
        full['1-2: known-people bed; per design and order: mean = [cell mean, P04, P10, router arg-max correct, mean gate, first window with gate > 0.5, gate P04, gate P10]'] = out; json.dump(full, open(fp, 'w'), indent=1)
