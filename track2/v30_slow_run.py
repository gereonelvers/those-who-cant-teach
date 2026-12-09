"""Line v30-slow, stage 1: what the slow stream is worth in the exact replay (RECOMMENDED_V29, ten strangers, four orders; engine and fast
recombination of track2/v30_base_lib.py).  Posteriors per pass: the recorded streams (round-11 recordings) and the parts made in stage 0
(.cache/track2/v30-slow/s0: the network's window-mean part 'DC', its part without the mean 'AC', the retrained window-mean model 'LDA').

Where the slow stream sits in v29 and what is varied there:
  F  FUSED TEACHER  t3 = (osc + sh + 0.5 slow) / 2.5: the heads' targets and the schedule's teacher term.  'F:<a>*<q>[+<b>*<q2>]' = the fused
     teacher (osc + sh + a q + b q2) / (2 + a + b), q in slow | DC | AC | LDA | M<i> (model i of track2/v30_slow_s2.py) | slowX<X> (idealised, see below); full engine, the heads are re-taught
  H  ITS OWN IN-SESSION HEAD (teacher-feature head on the stream's 3,840 read-out inputs, ridge 0.3, exponent 0.15; the engine's group X24):
     'H:<exponent>';  'E:<exponent>' = the head on the package's slow-potential view (exponent 0.15)
  B  A MULTIPLIER OF THE BASE (not in v29 today):  'B:<q>:<w>[:e60|:l60]'  log p' = log p + w_t log q_t, q balanced as the engine balances a teacher;
     e60: w fades out between windows 30 and 60;  l60: w fades in between windows 30 and 60
  'F:...|B:...' both.   B with ':g' : the multiplier's weight x (1 - g_t), g = the heads' recognition gate (nothing for a recognised stream)
  W  THE 41 WINDOW MEANS AS AN IN-SESSION HEAD VIEW  'W:<c|x>:<ridge>:<exponent>[:p][:n]': a kernel-ridge head on the whitened window means of the
     stream's earlier windows; c = a co-taught head like the covariance heads, x = a teacher-feature-type head (taught by teacher x consensus);
     p = with the state partialling of the teacher-feature views; n = frontal channels left out
  T  'T:1' = the V29 TEACHER in place of the recorded one (posterior and the three feature views; strangers only); rows 'T:1|...' are compared with 'T:1'
  A  'A:<a>*<q>' = q ADDED to the fused teacher as it is: (2.5 t3 + a q) / (2.5 + a)   (for the recorded teacher the same as 'F:0.5*slow+<a>*<q>')
  O  'O:1' = the heads taught with the TRUE LABELS of the earlier windows (bound; without the schedule's teacher term, which would be the current
     window's label); rows 'O:1|...' are compared with 'O:1'
  WM / WMn = the window-mean model fitted for the fold here (track2/v30_slow_lib.wm_fit; n = without the frontal channels): also for the
     recognised splits S1k2 / S1k3 (fitted on every released window outside the split's test sessions and, for S1k2, outside P04's and P10's
     later sessions)
Idealised slow stream 'slowX<X>' (uses labels): on a fixed random share of the windows the slow stream ALONE answers wrongly (through the output
balance of the pass), the balanced scores of its answer and of the true class are exchanged, the share calibrated so that the stream alone gains
X points under a random permutation (the "random repair" of track2/v30_base_lib.py applied to the slow stream's posterior).
  python -m track2.v30_slow_run calib | run [set]      -> .cache/track2/v30-slow/res<set>/<fold>/<mode>-<seed>.npz"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.v30_slow_lib import C30S, data, groups, model, wm_fit, wm_features, wm_post, train_prior
from track2.v30_base_lib import *
from track2.insession_r11_lib import KNOWN
S0 = C30S + '/s0'; CALS = C30S + '/calib.json'; LEV = (2, 4, 6)
QN = {'DC': 'net | window mean only (DC bin)', 'AC': 'net | without the window mean', 'LDA': 'lda | window mean only', 'LDAx': 'lda-dc | eye derivations projected out (raw)'}
_UQ = np.random.default_rng(31).random(4000)


def _init():
    try:
        from threadpoolctl import threadpool_limits
        _init.lim = threadpool_limits(1)
    except Exception as e: print('threadpoolctl unavailable:', e, flush=True)


def variants(vset='1'):
    if vset == '1':
        v = ['ref']
        v += [f'F:{a}*slow' for a in (0.0, 0.25, 1.0, 2.0)] + [f'F:{a}*DC' for a in (0.5, 1.0, 2.0)] + ['F:0.5*slow+0.5*DC', 'F:0.5*slow+1.0*DC', 'F:1.0*LDA', 'F:0.5*AC'] + [f'F:0.5*slowX{x}' for x in LEV]
        v += [f'H:{a}' for a in (0.0, 0.3, 0.45)] + ['E:0.0', 'E:0.3']
        for q, ws in (('slow', (0.05, 0.1, 0.15, 0.3)), ('DC', (0.1, 0.15, 0.3, 0.5, 1.0)), ('LDA', (0.15, 0.3, 0.5, 1.0)), ('LDAx', (0.3, 0.5)), ('AC', (0.15, 0.3))):
            for w in ws: v += [f'B:{q}:{w}'] + ([f'B:{q}:{w}:e60', f'B:{q}:{w}:l60'] if q in ('slow', 'DC', 'LDA') else [])
        v += [f'B:slowX{x}:{w}' for x in LEV for w in (0.15, 0.3, 0.5)]
        return v
    return json.load(open(f'{C30S}/set{vset}.json'))


def repair(q, c, share):
    """random repair of a posterior q (n, 3) of one session: see the module text"""
    o = alone(q[None], c)[0]; am = o.argmax(1); y = c['y']; i = np.flatnonzero((am != y) & (_UQ[c['rows']] < share)); q2 = q.copy()
    q2[i, y[i]] = q[i, y[i]] * o[i, am[i]] / o[i, y[i]]; q2[i, am[i]] = q[i, am[i]] * o[i, y[i]] / o[i, am[i]]; return q2 / q2.sum(1, keepdims=True)


_WM = {}


def wm_models(fold, cs):
    """the fold's window-mean models (all channels, without frontal): fitted on the released windows the fold may use"""
    if fold not in _WM:
        from track2.insession_r11_lib import meta
        M = meta(); X, ch = data(); test = np.concatenate([c['rows'] for c in cs]); tp = set(M['subject'][test]); bad = np.zeros(len(M['y']), bool)
        if fold.startswith('LOSO'): bad = np.isin(M['subject'], list(tp))
        else:
            tk = {f"{a}|{b}" for a, b in zip(M['subject'][test], M['session'][test])}; key = np.array([f"{a}|{b}" for a, b in zip(M['subject'], M['session'])]); bad = np.isin(key, list(tk))
            if fold == 'S1k2': bad |= np.isin(M['subject'], ['P04', 'P10']) & (M['session'] != '1')
        tr = np.flatnonzero(~bad); fr = groups(ch)['frontal (Fp, AF, F)']; pr = train_prior(tr); _WM[fold] = dict(WM=wm_fit(tr, pr), WMn=wm_fit(tr, pr, drop=fr), prior=pr, n_train=len(tr))
    return _WM[fold]


def posteriors(fold, mode, seed, cs, ss, cal):
    """per session {name: (n, 3)}: osc, sh, slow (recorded), DC, AC, LDA, LDAx (stage 0), M<i> (stage 2), WM, WMn (fitted here), <src>X<X> (idealised);
    '_F', '_Fn' = the whitened window means (with / without frontal channels) for the head view"""
    z = np.load(f'{S0}/{fold}.npz') if os.path.exists(f'{S0}/{fold}.npz') else None; out = []; z2 = np.load(f'{C30S}/s2/{fold}.npz') if os.path.exists(f'{C30S}/s2/{fold}.npz') else None; WMM = wm_models(fold, cs); X, _ = data()
    for k, c in enumerate(cs):
        T = ss[k]['teachers']; nr = lambda a: np.maximum(np.asarray(a, np.float64), 1e-9) / np.maximum(np.asarray(a, np.float64), 1e-9).sum(1, keepdims=True)
        Q = dict(osc=nr(T['osc']), sh=nr(T['sh']), slow=nr(T['slow']), t3=nr(T['t3']))
        if z is not None:
            assert (z[f'{mode}-{seed}|{k}|rows'] == c['rows']).all()
            for a, b in QN.items(): Q[a] = nr(z[f'{mode}-{seed}|{k}|q|{b}'])
        if z2 is not None:                       # window-mean models of the CPU search (track2/v30_slow_s2.py): 'M<i>' = variant i of its list
            assert (z2[f'{mode}-{seed}|{k}|rows'] == c['rows']).all(); q2 = z2[f'{mode}-{seed}|{k}|q']
            for i in range(len(q2)): Q[f'M{i}'] = nr(q2[i])
        for nm in ('WM', 'WMn'):
            F = wm_features(X[c['rows']], WMM['prior'], 2.0, WMM[nm]['drop']); Q['_F' + nm[2:]] = F; Q[nm] = nr(wm_post(WMM[nm], F))
        if cal:
            for src in ('slow', 'DC', 'WM'):
                if src in Q and src in cal:
                    for x in LEV: Q[f'{src}X{x}'] = repair(Q[src], c, cal[src][str(x)])
        out.append(Q)
    return out


def fused(Q, spec):
    """'<a>*<q>+<b>*<q2>' -> (osc + sh + a q + b q2) / (2 + a + b);  '0.5*slowX4' = the idealised stream at the shipped weight"""
    s = Q['osc'] + Q['sh'] + sum(float(t.split('*')[0]) * Q[t.split('*')[1]] for t in spec.split('+')); return s / s.sum(1, keepdims=True)


def base_mul(spec, Q, c):
    f = spec.split(':'); q = teacher_bal(Q[f[1]], c); w = float(f[2]); n = len(q); pos = np.arange(n)
    wt = w * (np.clip((60.0 - pos) / 30.0, 0, 1) if 'e60' in f[3:] else np.clip((pos - 30.0) / 30.0, 0, 1) if 'l60' in f[3:] else np.ones(n)) * ((1.0 - c['g']) if 'g' in f[3:] else 1.0); return np.exp(np.log(c['p']) + wt[:, None] * np.log(np.maximum(q, 1e-6)))


def _run_job(j):
    fold, mode, seed, vset = j; dst = f'{C30S}/res{vset}/{fold}/{mode}-{seed}.npz'
    if os.path.exists(dst): return j, 0.0
    from track2.stack_v29_lib import engine, prep
    from track2.insession_r11_engine import V22
    t0 = time.time(); cs = load_comp(fold, mode, seed); ss, kw = prep(fold, mode, seed, emb=E1); kw = kw29(kw); cal = json.load(open(CALS)) if os.path.exists(CALS) else None; QS = posteriors(fold, mode, seed, cs, ss, cal); V = variants(vset); outs = []; ssT = None
    for k, c in enumerate(cs):
        Q = QS[k]; s = ss[k]; assert (np.asarray(s['rows']) == c['rows']).all(); O = np.empty((len(V), len(c['y']), 3)); fastq = []
        for i, v in enumerate(V):
            parts = dict(x.split(':', 1) for x in v.split('|')) if v != 'ref' else {}; kw2 = kw; s2 = s; eng = False
            if 'T' in parts:                         # the v29 teacher (re-coloured trunk, acquisition read-out, twelve seeds), strangers only: track2/stack_v29_lib.prep
                if ssT is None: ssT = prep(fold, mode, seed, emb=E1, teacher='rt-recol12:ro-acq')[0]
                s2 = ssT[k]; eng = True
            if 'F' in parts: s2 = dict(s2, teachers=dict(s2['teachers'], t3=fused(Q, parts['F']))); eng = True
            if 'A' in parts:                         # a further stream ADDED to whatever the fused teacher is: (2.5 t3 + a q) / (2.5 + a)
                a_, q_ = parts['A'].split('*'); t3 = 2.5 * np.asarray(s2['teachers']['t3'], np.float64) + float(a_) * Q[q_]; s2 = dict(s2, teachers=dict(s2['teachers'], t3=t3 / t3.sum(1, keepdims=True))); eng = True
            if 'H' in parts: kw2 = dict(kw2, groups=[{'osc': (0.3, 0.3), 'sh': (0.3, 0.15), 'slow': (0.3, float(parts['H']))}]); eng = True
            if 'E' in parts: kw2 = dict(kw2, spec={**kw2['spec'], 'E': (kw2['spec']['E'][0], float(parts['E']))}); eng = True
            if 'W' in parts:
                w_ = parts['W'].split(':'); Fh = Q['_Fn' if 'n' in w_[3:] else '_F']; s2 = dict(s2, G=dict(s2['G'], wm=Fh @ Fh.T)); eng = True
                if w_[0] == 'c': kw2 = dict(kw2, spec={**kw2['spec'], 'wm': (float(w_[1]), float(w_[2]))})
                else: kw2 = dict(kw2, groups=[{**(kw2.get('groups') or [{'osc': (0.3, 0.3), 'sh': (0.3, 0.15), 'slow': (0.3, 0.15)}])[0], 'wm': (float(w_[1]), float(w_[2]))}])
                if 'p' in w_[3:]: kw2 = dict(kw2, pviews=tuple(kw2['pviews']) + ('wm',))
            if 'O' in parts: kw2 = dict(kw2, teachers=['oracle'], sched=dict(kw2['sched'], teach=[0.0] * 7)); eng = True
            p2 = base_mul('B:' + parts['B'], Q, c) if 'B' in parts else c['p']
            if eng or c['g'].max() > 0: O[i] = engine(dict(s2, p=p2), **kw2)[0] if v != 'ref' else c['out']
            else: fastq.append((i, p2))
        if fastq: O[[i for i, _ in fastq]] = fast(np.stack([p for _, p in fastq]), c)
        outs.append(O)
    sc, bn, tot, pred = score_pass(cs, outs); os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = f'{dst}.{os.getpid()}.npz'
    np.savez(tmp, names=np.array(V), score=sc, bins=bn, tot=tot, pred=pred); os.replace(tmp, dst); return j, time.time() - t0


def _calib_job(j):
    from track2.insession_r11_lib import sessions
    fold, seed, G = j; cs = load_comp(fold, 'shuffle', seed); ss = sessions(fold, 'shuffle', seed, light=True); QS = posteriors(fold, 'shuffle', seed, cs, ss, None)
    return fold, {src: score_pass(cs, [alone(np.stack([repair(QS[k][src], c, g) for g in G]), c) for k, c in enumerate(cs)])[0] for src in ('slow', 'DC', 'WM')}


if __name__ == '__main__':
    cmd = sys.argv[1]; procs = int(os.environ.get('V30_PROCS', 4))
    if cmd == 'calib':
        G = np.linspace(0, 0.3, 31); R = {src: {f: [] for f in FOLDS} for src in ('slow', 'DC', 'WM')}
        with Pool(procs, initializer=_init) as p:
            for f, d in p.imap_unordered(_calib_job, [(f, s, G) for s in range(10) for f in FOLDS], chunksize=2):
                for src in R: R[src][f].append(d[src])
        cal = {}
        for src in R:
            gain = np.mean([np.mean(R[src][f], 0) for f in FOLDS], 0); base = float(gain[0]); gain = gain - gain[0]; cal[src] = {str(x): float(np.interp(x, gain, G)) for x in LEV}; cal[src]['alone'] = base
        json.dump(cal, open(CALS, 'w'), indent=1); print(cal, flush=True)
    elif cmd == 'run':
        vset = sys.argv[2] if len(sys.argv) > 2 else '1'; FL = KNOWN if vset.startswith('K') else FOLDS; todo = [(f, m, s, vset) for (m, s) in ALL for f in FL if not os.path.exists(f'{C30S}/res{vset}/{f}/{m}-{s}.npz')]; t0 = time.time(); print(len(variants(vset)), 'variants,', len(todo), 'passes', flush=True)
        with Pool(procs, initializer=_init) as p:
            for i, (j, dt) in enumerate(p.imap_unordered(_run_job, todo, chunksize=1)):
                if i % 10 == 0: print(f'[run] {i + 1}/{len(todo)} {j[:3]} {dt:.0f}s (elapsed {time.time() - t0:.0f}s)', flush=True)
