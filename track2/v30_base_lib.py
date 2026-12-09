"""Line v30-base, stage 1 (14 Nov): what is the final score worth if the cross-person BASE (the package's blend before the in-session heads,
`p` of the recordings) were better for new people?  Exact replay of the recorded real fold packages with the RECOMMENDED_V29 composition
(track2/stack_v29_lib.engine: v28 heads + run-identity vector 'SR' of encoder q-spd1-t05 + product schedule b), ten strangers, four orders.

How the base enters the engine.  For a stream whose recognition gate g stays 0 the base's posterior p appears ONLY in the final product
    log pm_t = pkg(t) log p_t + head(t) / r_t * sum_c Wd[t, c] L[t, c] + teach(t) log T_t ;  out_t = output balance(pm)
(what the heads teach each other never sees p), so one engine pass with comp=True gives everything a changed base needs: `fast()` below
recombines it exactly (checked against the engine: `v30_base_run check`).  Where g > 0 on any window (the heads' teacher is then T x p^g) the
session goes through the full engine for every variant.

Variants of the base (p' replaces p; y = true label, t = position in the delivered stream):
  IDEALISED (use the labels; bounds)
    tilt:<X>[:e60]   log p' = log p + a_X onehot(y)                 the same evidence for the true class on every window: the base's marginal
                                                                    errors are repaired first, its confident errors stay
    swap:<X>[:e60]   on a FIXED random share q_X of the windows the base answers wrongly (drawn per window of the release, the same in every
                     pass and nested over X) the probabilities of its answer and of the true class are exchanged: errors repaired at random,
                     everything else untouched
    fix:<X>[:e60]    the same on the base's BALANCED answer: on a fixed random share of the windows the base alone (through the output balance of
                     the same pass) answers wrongly, the balanced scores o of its answer k and of the true class y are exchanged
                     (p'[y] = p[y] o[k] / o[y], p'[k] = p[k] o[y] / o[k]): the repaired window looks exactly like the base's own answer, for the right
                     class.  THE PRIMARY IDEALISATION ("accuracy raised, error structure kept otherwise")
    ind:<X>[:e60]    an INDEPENDENT further branch: a synthetic expert that names the true class on two thirds of the windows (fixed per window of
                     the release, independent of every model) and one of the other two otherwise;  log p' = log p + b_X onehot(expert's class)
    perfect:e<T>     the true class at 0.98 on windows 0..T-1 (the ceiling of anything a prior can do for the first T windows)
    a_X, q_X and b_X are calibrated so that the base ALONE (its posterior through the output balance, no heads) gains X points under a random
    permutation (ten-person mean).  ':e60' = only on windows 0-59 of the delivered stream.
  STAND-INS (label-free; population posteriors that exist today, track2/insession_r25_pool.py)
    mul:<cand>:<w>[:e60][:raw]   log p' = log p + w_t log q_t,  q = the candidate's posterior balanced like the engine balances a teacher (state
                     neighbours, detector blend; ':raw' = as it is);  ':e60': w_t = w clip((60 - t) / 30, 0, 1)
    blend:<k>:<d>    log p' = log p + d log b_k   (b_k = the recorded deep term S / F / I / R of the blend: its weight changed by d)
    ext:<num>:<den>:<w>   log p' = log p + w (sum log q_num - sum log q_den):  the leave-one-person-out outputs of the GENERAL branches of 15 October
                     (reports/track2/deep-probs-*.json, seeds 0-7, recording-order alignment, per window of the release) put into the blend:
                     S / F = ShallowNet / FBCNet from scratch, Sc1 Sc2 Fc1 Fc2 = the same EXTERNALLY CO-TRAINED (C1: external slices; C2: + Scherer
                     windows on the PROTEUS outputs, the teacher's manner), S8 = eight other scratch seeds (noise control).  'Sc2:S' REPLACES the
                     scratch ShallowNet term by the co-trained one, 'Sc2+Fc2:S+F' both, 'Sc2:-' adds it.  An emulation: the package's own terms are
                     the person-conditioned networks, and under a shuffled order the general branches' alignment would differ
Scores: official metric (balanced accuracy per person x session x interface cell, mean over the cells of the fold)."""
import os
import numpy as np
from track2.stack_v29_lib import KNOTS, SCHED_B, ROOT
from track2.insession_r11_lib import FOLDS, ORDERS, ALL, PEOPLE, meta
from track2.insession_r16_lib import balance, cell_scores
C30 = ROOT + '/.cache/track2/v30-base'; COMP = C30 + '/comp'; RES = C30 + '/res'
E1 = 'q-spd1-t05'
BINS6 = [(0, 12), (12, 30), (30, 60), (60, 100), (100, 150), (150, 10 ** 6)]; BIN_NAMES = ['0-12', '12-30', '30-60', '60-100', '100-150', '150+']
LEVELS = (2, 4, 6, 8)
_U = np.random.default_rng(30).random((5, 4000))          # per window of the release: independent draws (swap, swapB / fixB, fix, expert right, expert's wrong class)


def kw29(kw): return dict(kw, rid='SR', sched=SCHED_B)


def _nrm(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def build_comp(fold, mode, seed):
    """one recorded pass through the v29 engine with comp=True -> what `fast` needs, per session."""
    fp = f'{COMP}/{fold}/{mode}-{seed}.npz'
    if os.path.exists(fp): return fp
    from track2.stack_v29_lib import engine, prep
    M = meta(); ss, kw = prep(fold, mode, seed, emb=E1); out = {'n_sessions': np.array(len(ss))}
    for j, s in enumerate(ss):
        o, cp = engine(s, comp=True, **kw29(kw)); rows = np.asarray(s['rows']); T = s['teachers']
        out.update({f's{j}_rows': rows, f's{j}_y': np.asarray(s['y']), f's{j}_p': np.asarray(s['p'], np.float64), f's{j}_out': o, f's{j}_LLS': np.einsum('tc,tck->tk', cp['Wd'], cp['L']),
                    f's{j}_lT': cp['lT'], f's{j}_r': cp['r'], f's{j}_g': cp['g'], f's{j}_w': cp['w'], f's{j}_z': cp['z'], f's{j}_nb': cp['nb'],
                    f's{j}_cell': np.array([f"{M['subject'][r]}|{M['session'][r]}|{M['context'][r]}" for r in rows]),
                    f's{j}_run': np.asarray(s['run']), f's{j}_t3': np.asarray(T['t3'], np.float64), **{f's{j}_b{k}': np.asarray(T['b' + k], np.float64) for k in 'SFIR'}})
    os.makedirs(os.path.dirname(fp), exist_ok=True); tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    return fp


def load_comp(fold, mode, seed):
    z = np.load(build_comp(fold, mode, seed)); keys = ('rows', 'y', 'p', 'out', 'LLS', 'lT', 'r', 'g', 'w', 'z', 'nb', 'cell', 'run', 't3', 'bS', 'bF', 'bI', 'bR')
    return [{k: z[f's{j}_{k}'] for k in keys} for j in range(int(z['n_sessions']))]


def fast(pv, c):
    """pv (M, n, 3) variants of the base posterior of one session whose gate is 0 throughout -> the v29 outputs (M, n, 3), exactly."""
    n = pv.shape[1]; t = np.arange(n, dtype=float); fh, fp, fT = (np.interp(t, KNOTS, SCHED_B[k]) for k in ('head', 'pkg', 'teach'))
    hs = np.where(c['r'] > 0, np.maximum(fh, 0.0) / np.maximum(c['r'], 1e-300), 0.0)
    lp = fp[None, :, None] * np.log(pv) + (hs[:, None] * c['LLS'] + fT[:, None] * c['lT'])[None]
    return balance(_nrm(lp), c['nb'].astype(int), c['w'])


def alone(qv, c, ocw=0.25):
    """posteriors (M, n, 3) ALONE through the engine's output balance (no heads, no schedule): the level of a population model in the stream."""
    return balance(qv / qv.sum(-1, keepdims=True), c['nb'].astype(int), c['w'], ocw=ocw)


def teacher_bal(q, c):
    """a posterior balanced as the engine balances a teacher at arrival (state neighbours, detector blend with the time-local mean; no cumulative share)."""
    return balance((q / q.sum(-1, keepdims=True))[None], c['nb'].astype(int), c['w'], ocw=0.0)[0]


_EXT = {}
EXTF = dict(S=('shallow-ea', 'shallow-ea-s5'), F=('fbcnet-ea', 'fbcnet-ea-s5'), Sc1=('pretrain-shallow-co1', 'pretrain-shallow-co1-s5'), Sc2=('pretrain-shallow-co2', 'pretrain-shallow-co2-s5'),
            Fc1=('pretrain-fbcnet-co1', 'pretrain-fbcnet-co1-s5'), Fc2=('pretrain-fbcnet-co2', 'pretrain-fbcnet-co2-s5'), S8=('shallow-ea-s8',))


def ext(name):
    """(2655, 3) leave-one-person-out posterior of a general branch of 15 October, seeds pooled 3 : 5 as in v7 (checkpoint 120)"""
    if name not in _EXT:
        import json
        P = [np.array(json.load(open(f'{ROOT}/reports/track2/deep-probs-{f}.json'))['P']['120'], np.float64) for f in EXTF[name]]
        _EXT[name] = np.maximum(P[0] if len(P) == 1 else (3 * P[0] + 5 * P[1]) / 8, 1e-6)
    return _EXT[name]


def variant(name, c, P=None, cal=None):
    """-> p' (n, 3) for one session.  c = comp entry, P = pool entry of the session (stand-ins), cal = calibration dict (idealised)."""
    p = c['p']; n = len(p); y = c['y']; pos = np.arange(n); f = name.split(':'); kind = f[0]; e60 = 'e60' in f[2:]
    if name == 'ref': return p
    if kind == 'tilt':
        a = cal['tilt'][f[1]]; m = (pos < 60) if e60 else np.ones(n, bool); lp = np.log(p); lp[np.arange(n)[m], y[m]] += a; return np.exp(lp)
    if kind in ('swap', 'swapB'):
        q = cal['swap'][f[1]]; u = _U[int(kind == 'swapB')][c['rows']]; am = p.argmax(1); m = (am != y) & (u < q) & ((pos < 60) if e60 else True); p2 = p.copy(); i = np.flatnonzero(m)
        p2[i, am[i]], p2[i, y[i]] = p[i, y[i]], p[i, am[i]]; return p2
    if kind in ('fix', 'fixB'):
        q = cal['fix'][f[1]]; u = _U[2 if kind == 'fix' else 1][c['rows']]
        if '_o' not in c: c['_o'] = alone(p[None], c)[0]
        o = c['_o']; am = o.argmax(1); i = np.flatnonzero((am != y) & (u < q) & ((pos < 60) if e60 else True)); p2 = p.copy()
        p2[i, y[i]] = p[i, y[i]] * o[i, am[i]] / o[i, y[i]]; p2[i, am[i]] = p[i, am[i]] * o[i, y[i]] / o[i, am[i]]; return p2
    if kind == 'ind':
        b = cal['ind'][f[1]]; right = _U[3][c['rows']] < 2.0 / 3.0; cls = np.where(right, y, (y + 1 + (_U[4][c['rows']] < 0.5)) % 3); m = (pos < 60) if e60 else np.ones(n, bool)
        lp = np.log(p); lp[np.arange(n)[m], cls[m]] += b; return np.exp(lp)
    if kind == 'perfect':
        T = int(f[1][1:]); p2 = p.copy(); m = pos < T; p2[m] = 0.01; p2[np.arange(n)[m], y[m]] = 0.98; return p2
    if kind == 'mul':
        w = float(f[2]); q = np.maximum(np.asarray(P[f[1].replace('~', ':')], np.float64), 1e-9); q = q if 'raw' in f[3:] else teacher_bal(q, c)
        wt = w * np.clip((60.0 - pos) / 30.0, 0, 1) if e60 else np.full(n, w); return np.exp(np.log(p) + wt[:, None] * np.log(np.maximum(q, 1e-6)))
    if kind == 'ext':
        l = sum(np.log(ext(k)[c['rows']]) for k in f[1].split('+')) - (sum(np.log(ext(k)[c['rows']]) for k in f[2].split('+')) if f[2] != '-' else 0.0); return np.exp(np.log(p) + float(f[3]) * l)
    if kind == 'blend':
        return np.exp(np.log(p) + float(f[2]) * np.log(np.maximum(c['b' + f[1]], 1e-9)))
    raise ValueError(name)


def score_pass(cs, outs):
    """cs = comp entries of one fold pass, outs = list over sessions of (M, n, 3) -> official scores (M,), correct counts by position (M, 6), window counts (6,), predictions (M, N)"""
    pred = np.concatenate([o.argmax(-1) for o in outs], 1); y = np.concatenate([c['y'] for c in cs]); cell = np.concatenate([c['cell'] for c in cs]); pos = np.concatenate([np.arange(len(c['y'])) for c in cs])
    ok = pred == y[None]; return cell_scores(pred, y, cell), np.stack([ok[:, (pos >= a) & (pos < b)].sum(1) for a, b in BINS6], 1), np.array([((pos >= a) & (pos < b)).sum() for a, b in BINS6]), pred.astype(np.int8)
