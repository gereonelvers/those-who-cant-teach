"""Round 10 on the FULL-DEEP-BASE harness (simulator folds S3-P01..P10: each person as a stranger, session 1; cached gated-v15-cal blend p_AB with every
deep branch, fitted without the person).  The heads' own inputs are recomputed in the delivered order (state-local balancing, detector, Gram order,
running z-score of the teacher features, calibration offsets); cached upstream in chronological order and only permuted: p_AB, the raw recognition
gate, tri3's logits / features (alignment order; shown to be immaterial, insession_r10_align).  Student views and state: the round-10 bed's
stateless vectors (classical fit without the person; insession_r10_lib.static).  Teacher: the same fold models as the bed (seeds 0-2).
Score: fold score minus gated-v15-cal (track2.insession_lib.ref_per), mean over the ten folds; orders 0 chronological | 200 grouped by task |
1-5 random permutation | 101-105 runs shuffled.
  python -m track2.insession_r10_harness check | run <group> [...]"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_lib import S3, base, streams, fold_score, ref_per, C as CH, R as RH
from track2.insession_r5_lib import order5
from track2.insession_r10_lib import C10, PEOPLE, BINS, static, rows_of, tri3_logits, data
from track2.insession_r10_engine import engine
from track2 import insession_r10_run as rr
HORD = {'chronological': [0], 'grouped by task': [200], 'random permutation': [1, 2, 3, 4, 5], 'runs shuffled': [101, 102, 103, 104, 105]}
STORE = C10 + '/results-harness.jsonl'
_H = {}

def hinputs(k, seed, xfeat=None, retro=None):
    P = k[3:]
    if k not in _H:
        st = static(P); sn = __import__('track2.insession_r10_lib', fromlist=['static_n']).static_n(P); d = base(k); pos = {g: i for i, g in enumerate(st['rows'])}; loc = np.array([pos[g] for g in d['ite']]); zg = np.load(CH + '/gate-deep2.npz')
        z = np.load(RH + f'/.cache/track2/pop-feats/tri3-{P}.npz'); zp = {int(r): i for i, r in enumerate(z['idx'])}; zr = np.array([zp[int(r)] for r in d['ite']])
        X, meta, ch, sf = data(); r1 = [o for o, _ in __import__('track2.insession_r10_lib', fromlist=['stream_index']).stream_index(P, 'chrono')][0]; lg = tri3_logits(P, 'chrono')[0]; lp = {g: i for i, g in enumerate(r1)}
        _H[k] = dict(GN=sn['G_N'][np.ix_(loc, loc)], nscale=float(sn['scale']), G={v: st['G_' + v][np.ix_(loc, loc)] for v in 'ODAES'}, nS=int(st['nS']), nD=int(st['nD']), p=d['p_AB'].astype(np.float64), y=d['y'], gate=np.maximum(zg['g_' + k], zg['s_' + k]) * zg['a_' + k],
                     t3=z['p_fused'].astype(np.float64).mean(0)[zr], F={v: np.concatenate(list(z[v]), 1)[zr].astype(np.float64) for v in ('osc', 'sh', 'slow')}, Z=lg[[lp[g] for g in d['ite']]], bal_step=float(d['bal_step']))
    h = _H[k]; o = order5(k, seed); t3 = h['t3'][o]; t3 = t3 / t3.sum(1, keepdims=True)
    inp = dict(GN=h['GN'][np.ix_(o, o)], nscale=h['nscale'], G={v: g[np.ix_(o, o)] for v, g in h['G'].items()}, nS=h['nS'], nD=h['nD'], p=h['p'][o], t3=t3, y=h['y'][o], gate=h['gate'][o], tpos=o.astype(float), run=np.asarray(data()[1]['run'][base(k)['ite']][o]).astype(int))
    if xfeat:
        for v in ('osc', 'sh', 'slow'):
            Zx = h['F'][v][o]; Zx = rr.causal_cz(Zx) if (v != 'sh' and xfeat != 'raw') else Zx; inp['G'][v] = Zx @ Zx.T
    if retro in ('runfree', 'sessfree'):      # NON-causal diagnostics: teacher bias removed with the offsets of the whole session / of each whole run (true run ids)
        from track2.insession_r10_calib import calibrated
        X, meta, ch, sf = data(); Z = h['Z'][o]; run = meta['run'][base(k)['ite']][o]; Pf = np.empty((len(o), 3))
        if retro == 'sessfree': Pf = calibrated(Z, 'fus')[0]
        else:
            for u in np.unique(run): Pf[run == u] = calibrated(Z[run == u], 'fus')[0]
        inp['R'] = lambda t, Pf=Pf: Pf[:t + 1]
    elif retro and retro.startswith(('runem', 'clem')):     # causal group-wise offsets: 'runem-<n0>' true run ids (ORACLE), 'clem-<k>-<n0>' label-free state clusters
        from track2.insession_r10_calib import group_em, state_clusters
        Z = h['Z'][o]; parts = retro.split('-'); run = np.asarray(data()[1]['run'][base(k)['ite']][o]); st = {}; cs = {}; GSs = inp['G']['S']
        if parts[0] == 'runem': inp['R'] = lambda t: group_em(Z, run, t, float(parts[1]), st)
        else: inp['R'] = lambda t: group_em(Z, state_clusters(GSs, t, int(parts[1]), state=cs), t, float(parts[2]), st)
    elif retro:
        from track2.insession_r10_calib import calibrated
        _, fk, *rest = retro.split('-'); n0 = float(rest[0]) if rest else 0.0; Z = h['Z'][o]; stt = {'b': None}
        def Rf(t):
            Pq, stt['b'] = calibrated(Z[:t + 1], fk, n0, stt['b'], iters=30 if stt['b'] is None else 8); return Pq
        inp['R'] = Rf
    return inp, o, h['bal_step']

def jkey(k, seed, name): return json.dumps([k, seed, name])
def _job(j):
    k, seed, name = j; kw = dict(rr.VAR[name]); xfeat = kw.pop('xfeat', 'causal' if kw.get('xspec') else None); retro = kw.pop('retro', None); inp, o, bs = hinputs(k, seed, xfeat, retro)
    d = base(k); out = np.empty((len(o), 3))
    if name == 'base': from track2.insession_r10_lib import base_out; out[o] = base_out(inp['p'], bs)
    else: out[o] = engine(inp, bal_step=bs, **kw)[0]
    ok = (out.argmax(1) == d['y'])[o]; pos = np.arange(len(o))
    return jkey(*j), dict(score=fold_score(k, out), bins=[[int(ok[(pos >= a) & (pos < b)].sum()), int(((pos >= a) & (pos < b)).sum())] for a, b in BINS])

def load():
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try: dd = json.loads(line); done[dd['key']] = dd['res']
            except Exception: pass
    return done

HORD15 = {**HORD, 'random permutation': list(range(1, 16))}
def run(names, procs=None, hord=HORD):
    names = [n for n in names if rr.VAR[n].get('retro') != 'final']; done = load(); todo = [(k, s, n) for n in names for ss in hord.values() for s in ss for k in S3 if jkey(k, s, n) not in done]; t0 = time.time()
    if todo:
        with Pool(procs or int(os.environ.get('R10_PROCS', 5))) as pool, open(STORE, 'a') as f:
            for kk, res in pool.imap_unordered(_job, todo): f.write(json.dumps(dict(key=kk, res=res)) + '\n'); f.flush(); done[kk] = res
        print(f'[r10 harness] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def table(done, name, hord=HORD):
    ref = ref_per(); out = {}
    for kind, ss in hord.items():
        per = np.array([[done[jkey(k, s, name)]['score'] - ref[k] for k in S3] for s in ss]); b = np.sum([[done[jkey(k, s, name)]['bins'] for k in S3] for s in ss], (0, 1))
        out[kind] = dict(mean=float(per.mean()), per=per.mean(0), draws=per.mean(1), bins=100 * b[:, 0] / b[:, 1])
    out['worst'] = min(out[k]['mean'] for k in HORD); return out

def show(done, names, ref='v22', per=True, hord=HORD):
    R0 = table(done, ref, hord); res = {}
    print('%-58s gain over gated-v15-cal: %s | worst || gain vs %s: %s | worst-case || people up (random) | sd over random draws' % ('FULL-DEEP HARNESS', ' | '.join(k[:6] for k in HORD), ref, ' | '.join(k[:6] for k in HORD)))
    for nme in names:
        r = table(done, nme, hord); res[nme] = r; dp = r['random permutation']['per'] - R0['random permutation']['per']; gd = r['random permutation']['draws'] - R0['random permutation']['draws']
        print('%-58s %s | %+5.2f || %s | %+5.2f || %2d/10 | %.2f' % (nme[:58], ' | '.join('%+5.2f' % r[k]['mean'] for k in HORD), r['worst'], ' | '.join('%+5.2f' % (r[k]['mean'] - R0[k]['mean']) for k in HORD), r['worst'] - R0['worst'], (dp > 0.05).sum(), gd.std()), flush=True)
        if per: print('%58s per person (random): %s   by position (random): %s' % ('', ' '.join('%+5.1f' % v for v in dp), ' '.join('%4.1f' % v for v in r['random permutation']['bins'])))
    return res

def nested(done, names, ref='v22', hord=HORD):
    cand = [ref] + [n for n in names if n != ref]; M = np.array([[table(done, n, hord)[k]['per'] for k in HORD] for n in cand]); vals = np.zeros((4, 10)); picks = []
    for i in range(10):
        j = int(np.delete(M, i, 2).mean(2).min(1).argmax()); picks.append(cand[j]); vals[:, i] = M[j, :, i]
    return dict(gain=dict(zip(HORD, (vals.mean(1) - M[0].mean(1)).round(2).tolist())), worst=round(float(vals.mean(1).min() - M[0].mean(1).min()), 2), picks={n: picks.count(n) for n in sorted(set(picks))})

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        from track2.insession_stream4 import RobustHeadsAuto, SPEC_V19
        for k in ('S3-P08', 'S3-P03', 'S3-P09'):
            for seed in (0, 1):
                inp, o, bs = hinputs(k, seed); out = engine(inp, bal_step=bs)[0]; F = {}
                for v in 'ODAES':
                    ev, U = np.linalg.eigh(inp['G'][v]); F[v] = U * np.sqrt(np.maximum(ev, 0))       # surrogate vectors with the same Gram matrix
                sc = {'S': np.sqrt(F['S'].shape[1] / inp['nS']), 'D': np.sqrt(F['D'].shape[1] / inp['nD'])}       # the reference divides the detector distances by the vector length
                h = RobustHeadsAuto(SPEC_V19, bal_step=bs); ref = np.array([h.step({v: F[v][i] * sc.get(v, 1.0) for v in 'ODAE'}, F['S'][i] * sc['S'], inp['p'][i], inp['t3'][i], inp['gate'][i]) for i in range(len(o))])
                print(k, 'order', seed, 'max |engine - insession_stream4.RobustHeadsAuto| = %.1e' % np.abs(out - ref).max(), '(gate max %.2f)' % inp['gate'].max(), flush=True)
    elif cmd == 'run15':
        names = rr.GROUPS['final2']; done = run(names + ['v22', 'base'], hord=HORD15); show(done, ['base'] + names, hord=HORD15)
        print('nested (leave-one-person-out selection by worst order):', nested(done, [n for n in names if 'ORACLE' not in n], hord=HORD15))
    elif cmd == 'run':
        names = [n for g in sys.argv[2:] for n in rr.GROUPS[g] if rr.VAR[n].get('retro') != 'final']; done = run(names + ['v22']); show(done, names)
        print('nested (leave-one-person-out selection by worst order):', nested(done, [n for n in names if 'ORACLE' not in n and n != 'base']))
