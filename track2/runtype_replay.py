"""Run-type study, downstream: a teacher judged by the exact replay of the real fold packages (track2/pop_t2_replay.py: the teacher's
posterior and its three feature views are recomputed for the same windows in the same delivered order and substituted in the round-11
replay; fixed learner = the v26 design, or 'v28' = the composition of the uploaded gated-v28 for strangers through track2/insession_r16_engine), with every score also split by RUN TYPE (acquisition / online windows) and with the teacher's
accuracy by run type next to it.

One job = (teacher, readout, design, part, fold, mode, seed) as in pop_t2_replay -> dict
  score                  official metric (balanced accuracy per person x session x interface cell, mean over cells), all windows
  score_acq, score_onl   the same on the acquisition / online windows only
  t_acq, t_onl           teacher accuracy (posterior divided by its session mean, not causal) on acquisition / online windows, official metric
  t_bal                  the same on all windows
Stores: local .cache/track2/runtype/results.jsonl; cloud /vol/runs/runtype-out/<tag>.jsonl (track2/runtype_modal.py).
  python -m track2.runtype_replay run <teacher>[:<readout>] ... [design=v26]     local replay (RT_PROCS processes), table
  python -m track2.runtype_replay show <teacher>[:<readout>] ...                 table from the stores (local + pulled cloud files)"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2 import pop_t2_replay as R
from track2.insession_r11_lib import ALL, FOLDS, ORDERS, PEOPLE, ROOT, have, meta, score
RT = ROOT + '/.cache/track2/runtype'; STORE = RT + '/results.jsonl'; os.makedirs(RT, exist_ok=True)
REF = ('recorded', 'net', 'all'); FAIL = ('P01', 'P03', 'P04', 'P10')
FIELDS = ('score', 'score_acq', 'score_onl', 't_bal', 't_acq', 't_onl')

def job(j):
    name, readout, design, part, fold, mode, seed = j
    ss = R.substituted(fold, mode, seed, name, readout, views=part in ('all', 'views'), post=part in ('all', 'post'))
    if design == 'v28':        # the v28 composition (v26 + output balance with a quarter cumulative mean + population metric + two-view rank-20 heads):
        from track2.insession_r16_engine import engine as e16          # the exact replay behind reports/track2/error-budget-v28.json, teacher substituted
        s28, kw = inputs28(fold, mode, seed); outs = []
        for s, t in zip(s28, ss):
            assert (np.asarray(s['rows']) == np.asarray(t['rows'])).all()
            s = dict(s, G=dict(s['G'], **{v: t['G'][v] for v in R.XV}), teachers=dict(s['teachers'], t3=t['teachers']['t3'])); o = e16(s, **kw); outs.append(o[0] if isinstance(o, tuple) else o)
    else:
        from track2.insession_r11_engine import engine
        outs = [engine(s, **dict(R.DESIGNS[design]))[0] for s in ss]
    rows = np.concatenate([s['rows'] for s in ss]); out = np.concatenate(outs); onl = np.char.startswith(np.asarray(meta()['task'][rows]).astype(str), 'Online')
    Tb = np.concatenate([(lambda T: (T / T.sum(1, keepdims=True)) / (T / T.sum(1, keepdims=True)).mean(0))(np.asarray(s['teachers']['t3'], float)) for s in ss])
    return json.dumps(list(j)), dict(score=score(rows, out)[0], score_acq=score(rows[~onl], out[~onl])[0], score_onl=score(rows[onl], out[onl])[0],
                                     t_bal=score(rows, Tb)[0], t_acq=score(rows[~onl], Tb[~onl])[0], t_onl=score(rows[onl], Tb[onl])[0])

G28 = RT + '/g28'
def build28(folds=FOLDS):
    """the extra Gram matrices of the v28 composition for a fold's test windows (population metric, two-view rank-20 heads), copied from the
    caches behind track2/insession_r16_lib._inputs(.., 'm2') into one small file per fold, so that the replay runs without those caches."""
    from track2.insession_r15_run import _grams
    os.makedirs(G28, exist_ok=True)
    for f in folds:
        z, pos = _grams(f); rows = np.array(sorted(pos, key=pos.get)); np.savez(f'{G28}/{f}.npz', rows=rows, **{k: np.asarray(z[k]) for k in ('Om20', 'Dm20', 'Om41', 'Dm41', 'Em')})

_Z28 = {}
def inputs28(fold, mode, seed):
    """engine inputs of one recorded pass for the v28 composition: as track2/insession_r16_lib._inputs(fold, mode, seed, 'm2') for stranger folds
    (`python -m track2.runtype_replay check28` compares the two)."""
    from track2.insession_r11_engine import V22
    from track2.insession_r11_lib import sessions
    if fold not in _Z28: z = np.load(f'{G28}/{fold}.npz'); _Z28[fold] = ({k: z[k] for k in z.files}, {g: i for i, g in enumerate(z['rows'])})
    z, pos = _Z28[fold]; ss = []
    for s in sessions(fold, mode, seed, light=True):
        loc = np.array([pos[g] for g in s['rows']]); ix = np.ix_(loc, loc); ss.append(dict(s, G=dict(s['G'], Ok=z['Om20'][ix], Dk=z['Dm20'][ix]), Galt={'O': z['Om41'][ix], 'D': z['Dm41'][ix], 'E': z['Em'][ix]}))
    kw = dict(partial=('pc', 4), pviews=R.XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3, ocw=0.25, spec={**V22, 'O': (0.1, 0.375), 'D': (0.3, 0.15), 'Ok': (0.1, 0.375), 'Dk': (0.3, 0.15)}, keep=('O', 'D', 'Ok', 'Dk'))
    return ss, kw

def key(name, readout, design, part, fold, mode, seed): return json.dumps([name, readout, design, part, fold, mode, seed])

def load_store(extra=()):
    done = {}
    paths = [STORE] + [f'{RT}/cloud/{f}' for f in (os.listdir(RT + '/cloud') if os.path.isdir(RT + '/cloud') else []) if f.endswith('.jsonl')] + list(extra)
    for p in paths:
        if os.path.exists(p):
            for line in open(p):
                try: d = json.loads(line); done[d['key']] = d['res']
                except Exception: pass
    return done

def todo(cands, design, done, folds=FOLDS, orders=ALL):
    return [(n, r, design, pt, f, m, s) for (n, r, pt) in cands for (m, s) in orders for f in folds if key(n, r, design, pt, f, m, s) not in done and have(f, m, s)]

_LIM = []
def _watchdog(sec):
    """worker start: ONE BLAS thread per process (with 30 workers on 32 cores the workers otherwise spend their time in each other's BLAS
    threads: a 189 x 189 inverse took minutes and two cloud evaluations never finished), and an optional stack-printing watchdog."""
    try:
        from threadpoolctl import threadpool_limits
        _LIM.append(threadpool_limits(1))
    except Exception as e: print('threadpoolctl unavailable:', e, flush=True)
    if sec:
        import faulthandler
        faulthandler.dump_traceback_later(sec, repeat=True)

def replay(cands, design='v26', orders=ALL, store=STORE, procs=None, done=None, watchdog=0):
    """watchdog > 0: every worker prints its stack every `watchdog` seconds (a worker that hangs shows where)."""
    done = load_store() if done is None else done; td = todo(cands, design, done, orders=orders); t0 = time.time()
    if td:
        with Pool(procs or int(os.environ.get('RT_PROCS', 3)), initializer=_watchdog, initargs=(watchdog,)) as pool, open(store, 'a') as fh:
            for k, res in pool.imap_unordered(job, td, chunksize=2): fh.write(json.dumps(dict(key=k, res=res)) + '\n'); fh.flush(); done[k] = res
        print(f'[runtype] replay {len(td)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def table(done, cand, design='v26', field='score', orders=ORDERS):
    n, r, pt = cand; out = {}
    for kind, os_ in orders.items():
        per = np.array([[done[key(n, r, design, pt, f, m, s)][field] for f in FOLDS] for (m, s) in os_ if key(n, r, design, pt, FOLDS[0], m, s) in done])
        out[kind] = dict(mean=float(per.mean()), per=per.mean(0), draws=per.mean(1))
    return out

def row(done, cand, design='v26', ref=REF, ref_design=None, orders=ORDERS):
    """-> per order: gain (all / acquisition / online windows), per person, teacher accuracy by run type; None if incomplete.
    The reference is the recorded teacher under the same learner (v28 for design 'v28', else v26)."""
    ref_design = ref_design or ('v28' if design == 'v28' else 'v26')
    try: T = {f: table(done, cand, design, f, orders) for f in FIELDS}; T0 = {f: table(done, ref, ref_design, f, orders) for f in FIELDS}
    except (KeyError, ValueError): return None
    out = {}
    for k in orders:
        g = {f: T[f][k]['per'] - T0[f][k]['per'] for f in FIELDS}; gd = T['score'][k]['draws'] - T0['score'][k]['draws']
        out[k] = dict(mean=round(T['score'][k]['mean'], 2), gain=round(float(g['score'].mean()), 2), gain_acquisition_windows=round(float(g['score_acq'].mean()), 2), gain_online_windows=round(float(g['score_onl'].mean()), 2),
                      people_up=int((g['score'] > 0.05).sum()), sem_people=round(float(g['score'].std(ddof=1) / np.sqrt(len(FOLDS))), 2), sd_of_gain_over_draws=round(float(gd.std(ddof=1)), 2) if len(gd) > 1 else None,
                      per_person_gain=[round(float(v), 1) for v in g['score']], per_person_gain_online_windows=[round(float(v), 1) for v in g['score_onl']],
                      failing_four_gain=round(float(np.mean([g['score'][PEOPLE.index(p)] for p in FAIL])), 2), other_six_gain=round(float(np.mean([g['score'][i] for i, p in enumerate(PEOPLE) if p not in FAIL])), 2),
                      teacher_accuracy=dict(all=round(T['t_bal'][k]['mean'], 1), acquisition=round(T['t_acq'][k]['mean'], 1), online=round(T['t_onl'][k]['mean'], 1),
                                            online_failing_four=round(float(np.mean([T['t_onl'][k]['per'][PEOPLE.index(p)] for p in FAIL])), 1), per_person_online=[round(float(v), 1) for v in T['t_onl'][k]['per']],
                                            per_person_acquisition=[round(float(v), 1) for v in T['t_acq'][k]['per']]))
    return out

def show(done, cands, design='v26', per=True):
    ks = list(ORDERS); kr = 'random permutation'
    print('%-40s gain vs recorded teacher (same learner): %s | online windows: same | failing four / other six (random) | teacher acc acq / online / online of the failing four (random)' % (f'design {design}', ' | '.join(k[:6] for k in ks)))
    for c in cands:
        r = row(done, c, design)
        if r is None: print('%-40s incomplete' % (c[0] + ':' + c[1])[:40]); continue
        ta = r[kr]['teacher_accuracy']
        print('%-40s %s | %s | %+5.2f / %+5.2f | %.1f / %.1f / %.1f' % ((c[0] + ('' if c[1] == 'net' else ':' + c[1]) + ('' if c[2] == 'all' else ' [' + c[2] + ']'))[:40], ' '.join('%+5.2f' % r[k]['gain'] for k in ks), ' '.join('%+5.2f' % r[k]['gain_online_windows'] for k in ks),
              r[kr]['failing_four_gain'], r[kr]['other_six_gain'], ta['acquisition'], ta['online'], ta['online_failing_four']), flush=True)
        if per: print('%40s per person (random): %s | online windows %s | teacher online %s' % ('', ' '.join('%+5.1f' % v for v in r[kr]['per_person_gain']), ' '.join('%+5.1f' % v for v in r[kr]['per_person_gain_online_windows']), ' '.join('%3.0f' % v for v in ta['per_person_online'])))

def nested(done, cands, design='v26', crit='random permutation'):
    """leave-one-person-out choice among the candidates and the reference by the gain under `crit` on the other nine people."""
    cc = [(REF, 'v28' if design == 'v28' else 'v26')] + [(c, design) for c in cands if row(done, c, design) is not None]; ks = list(ORDERS)
    M = np.array([[table(done, c, d)[k]['per'] for k in ks] for c, d in cc]); vals = np.zeros((len(ks), len(FOLDS))); picks = []
    for i in range(len(FOLDS)):
        gn = np.delete(M, i, 2).mean(2) - np.delete(M[0], i, 1).mean(1); j = int((gn.min(1) if crit == 'worst' else gn[:, ks.index(crit)]).argmax()); picks.append(cc[j][0][0] + ':' + cc[j][0][1]); vals[:, i] = M[j, :, i]
    return dict(gain=dict(zip(ks, (vals.mean(1) - M[0].mean(1)).round(2).tolist())), picks={n: picks.count(n) for n in sorted(set(picks))}, candidates=len(cc) - 1)

def parse(args):
    design = 'v26'; cands = []
    for a in args:
        if a.startswith('design='): design = a[7:]
        else: n, _, r = a.partition(':'); cands.append((n, r or 'net', 'all'))
    return cands, design

if __name__ == '__main__':
    cands, design = parse(sys.argv[2:])
    if sys.argv[1] == 'build28': build28(); sys.exit()
    if sys.argv[1] == 'check28':
        from track2.insession_r16_lib import _inputs
        from track2.insession_r16_engine import engine as e16
        worst = 0.0
        for f, m, sd in (('LOSO-P04', 'shuffle', 3), ('LOSO-P07', 'chrono', 0), ('LOSO-P10', 'runshuffle', 1)):
            a, ka = _inputs(f, m, sd, 'm2'); b, kb = inputs28(f, m, sd); assert json.dumps(ka, sort_keys=True, default=str) == json.dumps(kb, sort_keys=True, default=str), (ka, kb)
            for x, y in zip(a, b):
                ox, oy = e16(x, **ka), e16(y, **kb); worst = max(worst, float(np.abs((ox[0] if isinstance(ox, tuple) else ox) - (oy[0] if isinstance(oy, tuple) else oy)).max()))
        print('inputs28 against insession_r16_lib._inputs(.., "m2"): same options, largest output difference %.1e' % worst); sys.exit()
    if sys.argv[1] == 'run':
        done = replay([REF], 'v28' if design == 'v28' else 'v26'); done = replay(cands, design, done=done); show(done, cands, design)
    else: show(load_store(), cands, design)
