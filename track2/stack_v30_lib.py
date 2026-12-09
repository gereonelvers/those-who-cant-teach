"""v30 stack test (15 Nov): small pieces on top of the gated-v29k head composition, exact replay of the recorded real fold packages.

REFERENCE = RECOMMENDED_V29 (v28 heads + run-identity vector 'SR' of encoder q-spd1-t05 + product schedule b) with the v29 teacher (re-coloured
trunk, acquisition read-out, twelve seeds), assembled as track2/v30_seeds_lib.py arm B12: stack_v29_lib.prep(emb, teacher='rt-recol12:ro-acq').
Recognised splits S1k2 / S1k3: the same heads; the teacher is the split's own v29 teacher (artifacts/track2/pop-recol-folds/SPLIT_<split>.pt, the
file the real fold packages carry), run here over every recorded pass in the delivered order with the package's PopBranch (`stack_v30_run tpass`;
checked on a stranger fold against the cached passes).  The recognition gate of the replay is v28's (router + deep classifier + sf_recognise); the
either-or band-power recogniser of v29k is NOT in the replay (it opens earlier for P04).  The run-identity vectors of the split people come from the
fold encoders trained without the person.

engine = insession_r18_engine + the textual additions of stack_v29_lib + three more (the files are not edited):
  xshv    {x-head view: s}: that teacher-feature head enters the product with 1 - s g instead of 1 - xsh g  (g = the recognition gate)
  sched['tmul']   (n,) per-window factor on the schedule's teacher exponent

ENGINE ARMS (what changes inside the teaching path; one engine pass each, stored with comp=True):
  E0   the reference
  R    + REVE-FEATURE HEAD: one more head in the teacher-feature group on the Gram matrix of the person-conditioned REVE-LoRA read-out inputs
       (round-11 recordings, 'Gf_R_raw'), ridge 0.3, exponent 0.15, not partialled, product weight x (1 - g): unrecognised streams only
  Ru   the same without the gate (as the other teacher-feature heads: 1 - 0.5 g); recognised splits only
  T    + TIME-COHERENT RAMP: head ramp 45 instead of 90 while the order detector's z >= 5 and the stream is unrecognised (round 18)
  RT   both
  R07, R30   the REVE head at exponent 0.075 / 0.3 (dose-response; `stack_v30_run sens`)
  O, OR   BOUND: heads taught with the true labels of the earlier windows (schedule's teacher term off), without / with the REVE head
  E0old   the reference with the fold packages' old teacher (recognised splits only: what the teacher is worth there)
PRODUCT VARIANTS (final product only; recombined exactly from the stored engine pass, see session_outs; `stack_v30_run check` compares with the engine):
  wm<w>   WINDOW-MEAN BASE MULTIPLIER: p' = p x q_bal ** (w / 100 x (1 - g)), q = the window-mean model without frontal channels of the fold
          (track2/v30_slow_run.wm_models), balanced as the engine balances a teacher (track2/v30_slow_stream.WindowMean.balanced)
  t       SCHEDULE REDUCED TO ITS TEACHER TERM: head ramp min(1, t / 90), package exponent 1, teacher exponents of SCHED_B
  k<f>    teacher exponents x f on every window
  w:<stat>:<q>:<f>   teacher exponents x f only while the stream LOOKS WEAK: the engine's running label-free statistic <stat> of the earlier windows
          is below its pooled quantile <q> (thresholds: `stack_v30_run thr`, from the ten strangers' permutation passes, no labels)
          stat: tconf = mean top probability of the balanced teacher targets | cconf = the same of the co-taught heads' consensus |
                agr_cT = share of earlier windows where consensus and teacher agree | agr_cx = consensus and the teacher-feature heads agree
  cy      CUE-CYCLE FILTER on the final posteriors while z >= 5 and g < 0.5 (stack_v29_lib.cycle; round 18)
A variant is named '<arm>/<part>+<part>...', e.g. 'R/wm15+t+cy'; '<arm>/ref' = the arm as it is.
Scores: official metric (balanced accuracy per person x session x interface cell, mean over the cells of the fold)."""
import inspect, json, os
import numpy as np
from track2 import insession_r18_engine as _e18
from track2 import stack_v29_lib as L
from track2.stack_v29_lib import KNOTS, SCHED_B, CYCLE, ZG, TC, ROOT
from track2.insession_r11_lib import FOLDS, KNOWN, ORDERS, ALL, PEOPLE, DUMP, meta
from track2.insession_r16_lib import balance
C30 = ROOT + '/.cache/track2/stack-v30'; os.makedirs(C30, exist_ok=True)
E1 = 'q-spd1-t05'; XV = ('osc', 'sh', 'slow'); TEACHER = 'rt-recol12:ro-acq'
SCHED_T = dict(head=[0.0, 12 / 90.0, 30 / 90.0, 60 / 90.0, 1.0, 1.0, 1.0], pkg=[1.0] * 7, teach=list(SCHED_B['teach']))
XG = {'osc': (0.3, 0.3), 'sh': (0.3, 0.15), 'slow': (0.3, 0.15)}
REVE = dict(groups=[dict(XG, fR=(0.3, 0.15))], xshv={'fR': 1.0})
ORA = dict(teachers=['oracle'], sched=dict(SCHED_B, teach=[0.0] * 7))
ARMS = {'E0': dict(kw={}), 'R': dict(kw=REVE), 'T': dict(kw=dict(TC)), 'RT': dict(kw=dict(REVE, **TC)),
        'O': dict(kw=ORA, bound=True), 'OR': dict(kw=dict(ORA, **REVE), bound=True),
        'Ru': dict(kw=dict(groups=REVE['groups']), known=True), 'E0old': dict(kw={}, known=True, teacher='old'),
        'R07': dict(kw=dict(groups=[dict(XG, fR=(0.3, 0.075))], xshv={'fR': 1.0})), 'R30': dict(kw=dict(groups=[dict(XG, fR=(0.3, 0.3))], xshv={'fR': 1.0}))}
SENS = [f'{a}/{v}' for a in ('E0', 'R07', 'R', 'R30') for v in ('ref', 'wm15')] + ['E0/wm10', 'E0/wm20', 'E0/wm25', 'R/wm10', 'R/wm20', 'R/wm25']      # dose-response of the REVE head's exponent and of the multiplier's weight
MAIN = ['E0', 'R', 'T', 'RT']
SN = ['agr_cx', 'agr_cT', 'agr_xT', 'tconf', 'tmargin', 'cconf', 'xconf', 'erO', 'erX', 'cur_tconf', 'cur_agree', 'cur_cconf', 'cur_xconf']
WSTAT = ('tconf', 'cconf', 'agr_cT', 'agr_cx'); WQ = ('q33', 'q50'); WK = (2.0, 3.0); KF = (1.5, 2.0, 3.0); WM = 0.15
REF = (0.0, 'B', ('k', 1.0))


def _extra(c, t, lp, LLS, r, g, w, zc, p_t, T_t):
    """stack_v29_lib._extra with a per-window factor on the schedule's teacher exponent."""
    sc = c['sched']
    if sc is not None and (sc.get('det') is None or zc >= sc['det']):
        fh, fp, fT = (float(np.interp(t, KNOTS, sc[k])) for k in ('head', 'pkg', 'teach'))
        if sc.get('tmul') is not None: fT = fT * float(sc['tmul'][t])
        lps = fp * np.log(p_t) + ((max(fh, 0.0) / r) if r > 0 else 0.0) * LLS + fT * np.log(np.maximum(T_t, 1e-12)); lp = (1.0 - g) * lps + g * lp
    tm = c['tmix']
    if tm is not None:
        d = tm.get('det'); f = 1.0 if d is None else (1.0 - w) if d == 'soft' else float(zc < d)
        u = tm['w'] * float(np.clip((tm['t_end'] - t) / max(tm['t_end'] - tm['t_hold'], 1e-9), 0, 1)) * (1.0 - g) * f
        if u > 0: lp = lp + u * np.log(np.maximum(T_t, tm.get('floor', 1e-3)))
    return lp


_PATCHES30 = [
    ("lamsel=None), **kw))\n", "lamsel=None, xshv={}), **kw))\n"),
    ("sum(ax * rx * (1.0 - c['xsh'] * g) * hx for (x, ax, hx, lx) in XH)", "sum(ax * rx * (1.0 - c['xshv'].get(x, c['xsh']) * g) * hx for (x, ax, hx, lx) in XH)"),
    ("CP['Wd'][t, len(V) + i_] = ax * rx * (1.0 - c['xsh'] * g)", "CP['Wd'][t, len(V) + i_] = ax * rx * (1.0 - c['xshv'].get(x, c['xsh']) * g)"),
]


def _build():
    src = inspect.getsource(_e18)
    for a, b in list(L._PATCHES) + _PATCHES30:
        assert src.count(a) == 1, f'pattern not found exactly once: {a[:70]!r} ({src.count(a)})'
        src = src.replace(a, b)
    ns = {'_Guard': L._Guard, '_extra': _extra, '_lamsel': L._lamsel, '__name__': 'track2.stack_v30_engine_patched'}
    exec(compile(src, 'insession_r18_engine(patched by stack_v30_lib)', 'exec'), ns); return ns['engine']


engine = _build()


def prep30(fold, mode, seed, teacher='new'):
    """-> (sessions, engine options of the v29k reference) of one recorded pass; G['fR'] = the REVE read-out inputs' Gram matrix."""
    if fold in FOLDS: ss, kw = L.prep(fold, mode, seed, emb=E1, teacher=TEACHER if teacher == 'new' else None)
    else:
        ss, kw = L.prep(fold, mode, seed, emb=E1)
        if teacher == 'new':
            z = np.load(f'{C30}/tpass/{fold}/{mode}-{seed}.npz'); out = []
            for j, s in enumerate(ss):
                assert (z[f's{j}_rows'] == np.asarray(s['rows'])).all(); s = dict(s, G=dict(s['G']), teachers=dict(s['teachers']))
                for v in XV: s['G'][v] = z[f's{j}_G_{v}']
                T = z[f's{j}_t3'].astype(np.float64); s['teachers']['t3'] = T / T.sum(1, keepdims=True); pp = z[f's{j}_pop']; s['teachers'].update(osc=pp[:, 0], sh=pp[:, 1], slow=pp[:, 2]); out.append(s)
            ss = out
    zd = np.load(f'{DUMP}/{fold}/{mode}-{seed}.npz'); out = []
    for j, s in enumerate(ss):
        assert (zd[f's{j}_rows'] == np.asarray(s['rows'])).all(); out.append(dict(s, G=dict(s['G'], fR=zd[f's{j}_Gf_R_raw'].astype(np.float64))))
    return out, dict(kw, rid='SR', sched=SCHED_B)


def arm_kw(arm, kw): return dict(kw, **ARMS[arm]['kw'])


KEYS = ('rows', 'y', 'p', 'out', 'LLS', 'lT', 'r', 'g', 'w', 'z', 'nb', 'stats', 'cell')


def build_comp(arm, fold, mode, seed):
    fp = f'{C30}/comp/{arm}/{fold}/{mode}-{seed}.npz'
    if os.path.exists(fp): return fp
    M = meta(); ss, kw = prep30(fold, mode, seed, ARMS[arm].get('teacher', 'new')); kw = arm_kw(arm, kw); out = {'n_sessions': np.array(len(ss))}
    for j, s in enumerate(ss):
        o, cp = engine(s, comp=True, **kw); rows = np.asarray(s['rows'])
        out.update({f's{j}_rows': rows, f's{j}_y': np.asarray(s['y']), f's{j}_p': np.asarray(s['p'], np.float64), f's{j}_out': o, f's{j}_LLS': np.einsum('tc,tck->tk', cp['Wd'], cp['L']), f's{j}_lT': cp['lT'], f's{j}_r': cp['r'],
                    f's{j}_g': cp['g'], f's{j}_w': cp['w'], f's{j}_z': cp['z'], f's{j}_nb': cp['nb'], f's{j}_stats': cp['stats'].astype(np.float32),
                    f's{j}_cell': np.array([f"{M['subject'][r]}|{M['session'][r]}|{M['context'][r]}" for r in rows])})
    os.makedirs(os.path.dirname(fp), exist_ok=True); tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp); return fp


def load_comp(arm, fold, mode, seed):
    z = np.load(build_comp(arm, fold, mode, seed)); return [{k: z[f's{j}_{k}'] for k in KEYS} for j in range(int(z['n_sessions']))]


def _nrm(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


_THR = {}


def thr():
    if not _THR: _THR.update(json.load(open(C30 + '/thr.json')))
    return _THR


def tmul(c, tsel):
    n = len(c['y'])
    if tsel[0] == 'k': return np.full(n, float(tsel[1]))
    _, stat, q, k = tsel; s = c['stats'][:, SN.index(stat)].astype(np.float64); return np.where((np.arange(n) >= 12) & (s < thr()[stat][q]), float(k), 1.0)


_WM = {}


def wm_q(fold, cs):
    """the fold's window-mean model (no frontal channels, fitted on the rows the fold may use) on the sessions of one pass -> list of (n, 3)"""
    from track2 import v30_slow_run as R
    from track2.v30_slow_lib import data, wm_features, wm_post
    X, _ = data(); W = R.wm_models(fold, cs); out = []
    for c in cs:
        q = np.maximum(np.asarray(wm_post(W['WMn'], wm_features(X[c['rows']], W['prior'], 2.0, W['WMn']['drop'])), np.float64), 1e-9); out.append(q / q.sum(1, keepdims=True))
    return out


def wm_base(c, Q, wm):
    if not wm: return c['p']
    qb = balance((Q / Q.sum(1, keepdims=True))[None], c['nb'].astype(int), c['w'], ocw=0.0)[0]
    return np.exp(np.log(c['p']) + (wm * (1.0 - c['g']))[:, None] * np.log(np.maximum(qb, 1e-6)))


def name_of(arm, wm=0.0, form='B', tsel=('k', 1.0), cy=False):
    p = ([f'wm{int(round(100 * wm)):02d}'] if wm else []) + (['t'] if form == 't' else []) + ([] if tsel == ('k', 1.0) else [f'k{tsel[1]:g}'] if tsel[0] == 'k' else [f'w:{tsel[1]}:{tsel[2]}:{tsel[3]:g}']) + (['cy'] if cy else [])
    return arm + '/' + ('+'.join(p) or 'ref')


def parse(name):
    arm, _, rest = name.partition('/'); wm = 0.0; form = 'B'; tsel = ('k', 1.0); cy = False
    for p in ([] if rest in ('', 'ref') else rest.split('+')):
        if p.startswith('wm'): wm = int(p[2:]) / 100.0
        elif p == 't': form = 't'
        elif p.startswith('w:'): _, st, q, k = p.split(':'); tsel = ('w', st, q, float(k))
        elif p.startswith('k'): tsel = ('k', float(p[1:]))
        elif p == 'cy': cy = True
        else: raise ValueError(name)
    return arm, (wm, form, tsel), cy


TSELS = [('k', 1.0)] + [('k', k) for k in KF] + [('w', st, q, k) for st in WSTAT for q in WQ for k in WK]


def factorial():
    """every product variant on every main arm (strangers) + the two bound arms"""
    return [name_of(a, wm, f, ts, cy) for a in MAIN for wm in (0.0, WM) for f in ('B', 't') for ts in TSELS for cy in (False, True)] + ['O/ref', 'OR/ref']


def known_list():
    """recognised splits: the same factorial on the main arms + the REVE head without the gate + the old teacher"""
    return [n for n in factorial() if n.split('/')[0] in MAIN] + ['Ru/ref', 'E0old/ref']


def session_outs(s, kw, c, Q, combos):
    """one session of one arm: {(wm, form, tsel): final posteriors (n, 3)}, recombined EXACTLY from a stored engine pass:
        log pm_t = (1 - g_t) [pkg(t) log p_t + head(t) / r_t LLS_t + teach(t) tmul_t lT_t] + g_t [log p_t + LLS_t]      then the output balance
    (LLS = the heads' weighted log outputs, lT = the log teacher target, g = the recognition gate).  The product variants never reach the teaching
    path.  The base multiplier does where g > 0 (the teacher of a recognised window is T x p^g): there the engine runs once with p' (s, kw = the
    arm's engine inputs) and the product variants are recombined from that pass, their label-free statistics included."""
    n = len(c['y']); t = np.arange(n, dtype=float); gpos = float(c['g'].max()) > 0; res = {}; g = c['g'][:, None]
    for wm in dict.fromkeys(cb[0] for cb in combos):
        sub = [cb for cb in combos if cb[0] == wm]; pv = wm_base(c, Q, wm); c2 = c
        if wm and gpos:
            o, cp = engine(dict(s, p=pv), comp=True, **kw); c2 = dict(c, LLS=np.einsum('tc,tck->tk', cp['Wd'], cp['L']), lT=cp['lT'], r=cp['r'], stats=cp['stats'])
            assert np.array_equal(cp['nb'], c['nb']) and np.array_equal(cp['w'], c['w']) and np.array_equal(cp['g'], c['g'])
        lps = []
        for (_, form, tsel) in sub:
            sc = SCHED_B if form == 'B' else SCHED_T; fh, fp, fT = (np.interp(t, KNOTS, sc[k]) for k in ('head', 'pkg', 'teach')); hs = np.where(c2['r'] > 0, np.maximum(fh, 0.0) / np.maximum(c2['r'], 1e-300), 0.0)
            lp = fp[:, None] * np.log(pv) + hs[:, None] * c2['LLS'] + (fT * tmul(c2, tsel))[:, None] * c2['lT']; lps.append((1.0 - g) * lp + g * (np.log(pv) + c2['LLS']) if gpos else lp)
        res.update(zip(sub, balance(_nrm(np.stack(lps)), c['nb'].astype(int), c['w'], ocw=kw['ocw'])))
    return res


def cellscore(pred, y, cell):
    """pred (M, N) -> cells, (M, n_cells) balanced accuracy in percent"""
    cells = np.unique(cell); S = np.zeros((len(pred), len(cells)))
    for i, k in enumerate(cells):
        m = cell == k; yy = y[m]; pp = pred[:, m]; S[:, i] = 100.0 * np.mean([(pp[:, yy == c_] == c_).mean(1) for c_ in np.unique(yy)], 0)
    return cells, S


def run_pass(fold, mode, seed, names, bound_only=False):
    """every named variant on one recorded pass -> dict(names, pred (M, N) int8, cells, score (M, n_cells), zmax per arm)"""
    by = {}
    for nm in names: a, cb, cy = parse(nm); by.setdefault(a, []).append((nm, cb, cy))
    P = {}; ref = None; info = {}
    for arm, lst in by.items():
        cs = load_comp(arm, fold, mode, seed); ref = ref or cs; combos = list(dict.fromkeys(cb for _, cb, _ in lst)); need_wm = any(cb[0] for cb in combos)
        Q = wm_q(fold, cs) if need_wm else [None] * len(cs); slow = any(float(c['g'].max()) > 0 for c in cs) and need_wm; ss = kw = None
        if slow: ss, kw = prep30(fold, mode, seed, ARMS[arm].get('teacher', 'new')); kw = arm_kw(arm, kw)
        else: kw = dict(ocw=0.25)
        outs = [session_outs(ss[j] if ss else None, kw, c, Q[j], combos) for j, c in enumerate(cs)]
        for nm, cb, cy in lst:
            o = [L.cycle(outs[j][cb], fold, mode, seed, j, c['z'], c['g']) if (cy and ((c['z'] >= ZG) & (c['g'] < 0.5)).any()) else outs[j][cb] for j, c in enumerate(cs)]
            P[nm] = np.concatenate([x.argmax(1) for x in o]).astype(np.int8)
        info[arm] = dict(zmax=float(max(c['z'].max() for c in cs)), gmax=float(max(c['g'].max() for c in cs)))
    y = np.concatenate([c['y'] for c in ref]); cell = np.concatenate([c['cell'] for c in ref]); pred = np.stack([P[nm] for nm in names]); cells, S = cellscore(pred, y, cell)
    return dict(names=np.array(names), pred=pred, cells=cells, score=S.astype(np.float32), y=y.astype(np.int8), pos=np.concatenate([np.arange(len(c['y'])) for c in ref]).astype(np.int16), info=np.array(json.dumps(info)))
