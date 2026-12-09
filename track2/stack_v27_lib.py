"""v27 stack (13 Nov, follow-up to the stack inventory): ONE engine and the recorded inputs for the joint test of the four small pieces on top of
the v26 heads.

  piece 1  ocw 0.25             a quarter of the cumulative mean in the final output's balance (round 11b)
  piece 2  sf_recognise         recognition by the deep person classifier (thr 0.97, nmin 20, route + known; reports/track2/known-failure-analysis.md).
                                It changes the package blend and the gate the heads receive, so it enters through the recorded INPUTS (sf_inputs).
  piece 3  recognised-stream stack: product teacher (tri3 x package^g), known_shrink 0.5, teacher-feature heads at half weight for recognised streams
  piece 4  population metric, rank 32, for the covariance heads O / D / E (round 13)

engine   = track2/insession_r11b_engine.engine (has ocw) with textual additions applied to a copy of its source at import (the file is not edited;
           every pattern must occur exactly once).  With the new options at their defaults it is the round-11b engine (`stack_v27_run check`).
  kteach     teacher of a recognised stream from the balanced tri3 posterior T and the balanced package posterior P:
             'mix' (1 - g) T + g P (v26) | 'prod' T x P^g renormalised | 'geo' T^(1-g) P^g | 'tri3' T
  shrink_od  O / D head exponents x (1 - shrink_od g)  (0.75 = v26);   shrink_ae: the same for A / E (1.0 = v26: off for a recognised stream)
  xsh        (round 11) the teacher-feature heads enter the product with 1 - xsh g  (1 = v26).  Their weight in what they hand to the
             back-teaching stays 1 - g, and for g > 0 the covariance heads keep their v24 fit in proportion g (back_g), as in v26.
  inp['Galt'] {view: (n, n)}  alternative Gram matrices for the HEAD FITS of those views (the population metric); the order detector keeps the
             recorded D kernel and every balancing neighbourhood the recorded state kernel.

sf_inputs(split, mode, seed)   the blend and the gate of every session of a recognised split under piece 2, exactly as track2/known2_bed does it:
             classical term recomputed with track2/known2_classical.Classical on cached raw features (equal to the recorded one with the rule
             off), recorded deep terms added; gate = the rule's `known`.  Cached under .cache/track2/stack-v27/.
metric_grams(fold, rows)       {'Gb': plain bed kernels (control), 'Gw': under the rank-32 metric} for O / D / E, as round 13 computed them
             (strangers: insession_r12_run.white on the fold's bed features, metric fitted on the other nine people; recognised splits:
             insession_r13_known.split_grams, metric fitted on the split's training rows)."""
import inspect, os
import numpy as np
from track2 import insession_r11b_engine as _eb
from track2.insession_r11_lib import ROOT, FOLDS, KNOWN, sessions
C27 = ROOT + '/.cache/track2/stack-v27'; os.makedirs(C27, exist_ok=True)
SF = dict(thr=0.97, nmin=20, route=True, known=True)
RANK, WC = 32, 10.0
_PATCHES = [
    ("sh = {v: (0.75 if v in ('O', 'D') else 1.0) for v in V}; off = {v: sh[v] >= 1.0 for v in V}",
     "sh = {v: (c['shrink_od'] if v in ('O', 'D') else c['shrink_ae']) for v in V}; off = {v: v not in ('O', 'D') for v in V}"),
    ("Tt = (1 - g) * Tt + g * Pb; S_['T'][t] = Tt",
     "Tt = _kmix(Tt, Pb, g, c['kteach']); S_['T'][t] = Tt"),
    ("Tr = (1 - Gt[:t, None]) * Tr + Gt[:t, None] * PB[:t]; Tp = w * Tp + (1 - w) * Tr",
     "Tr = _kmix(Tr, PB[:t], Gt[:t, None], c['kteach']); Tp = w * Tp + (1 - w) * Tr"),
    ("def engine(inp, **kw):\n    c = dict(DEF, **kw);",
     "def engine(inp, **kw):\n    GA = inp.get('Galt') or {}; c = dict(DEF, **dict(dict(shrink_od=0.75, shrink_ae=1.0, kteach='mix'), **kw));"),
    ("                Gv = G[v]\n", "                Gv = GA.get(v, G[v])\n"),
]


def _kmix(T, P, g, kind):
    if kind == 'mix': return (1 - g) * T + g * P
    if kind == 'tri3': return T
    lt = np.log(np.maximum(T, 1e-6)) * ((1 - g) if kind == 'geo' else 1.0) + g * np.log(np.maximum(P, 1e-6))
    e = np.exp(lt - lt.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def _build():
    src = inspect.getsource(_eb)
    for a, b in _PATCHES:
        assert src.count(a) == 1, f'pattern not found exactly once in insession_r11b_engine: {a[:60]!r} ({src.count(a)})'
        src = src.replace(a, b)
    ns = {'_kmix': _kmix, '__name__': 'track2.stack_v27_engine_patched'}
    exec(compile(src, 'insession_r11b_engine(patched by stack_v27_lib)', 'exec'), ns)
    return ns['engine']


engine = _build()
XV = ('osc', 'sh', 'slow')
REC = dict(partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3)      # the v26 heads
P1 = dict(ocw=0.25); P3 = dict(kteach='prod', shrink_od=0.5, xsh=0.5)
_S = {}


def sf_inputs(split, mode, seed, sfrec=SF):
    """-> list (one per session of the recording) of dict(p, gate, trig, base_err): inputs of the heads under the recognition rule."""
    tag = 't%gn%d' % (100 * sfrec['thr'], sfrec['nmin']); fp = f'{C27}/sf-{tag}-{split}-{mode}-{seed}.npz'
    if not os.path.exists(fp):
        from track2.known2_classical import Classical
        from track2.known2_feats import load, weights
        from track2.known2_lib import stream
        if split not in _S: _S[split] = (Classical(weights(split)), load(split))
        C, F = _S[split]; st = stream(split, {'S1k2': 'i-v26pe', 'S1k3': 'i-v26'}[split], mode)['passes'][seed]; assert st['seed'] == seed
        off = 0; out = {}
        for j, s in enumerate(sessions(split, mode, seed, light=True)):
            rows = np.asarray(s['rows']); n = len(rows); assert (np.asarray(st['rows'][off:off + n]) == rows).all()
            sft, gsf = np.asarray(st['sf_top'][off:off + n]), np.asarray(st['g_sf'][off:off + n]); off += n
            base, ex0 = C.stream(F, rows, sf_top=sft, g_sf=gsf, ret_extra=True); cls, ex = C.stream(F, rows, sf_top=sft, g_sf=gsf, ret_extra=True, sfrec=sfrec)
            out[f'p{j}'] = s['p'] - base + cls; out[f'gate{j}'] = np.where(ex['trig'], ex['known'], s['gate']); out[f'trig{j}'] = ex['trig']
            out[f'err{j}'] = np.array([np.abs(ex0['known'] - s['gate']).max(), np.abs(gsf - s['g_sf']).max()])
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    z = np.load(fp); return [dict(p=z[f'p{j}'], gate=z[f'gate{j}'], trig=z[f'trig{j}'], err=z[f'err{j}']) for j in range(len([k for k in z.files if k.startswith('p')]))]


def sf_fires(s, sfrec=SF):
    """does the rule's condition hold anywhere in a recorded stream (it depends on the deep classifier's gate only)?"""
    g = np.asarray(s['g_sf'], float); rm = np.cumsum(g) / np.arange(1, len(g) + 1); return bool(((rm > sfrec['thr']) & (np.arange(len(g)) >= sfrec['nmin'])).any())


_M = {}
def metric_grams(fold, rows):
    if fold.startswith('LOSO-'):
        P = fold[5:]
        if P not in _M:
            from track2.insession_r12_run import white, _W
            from track2.insession_r13_lib import _loc
            white(P, WC); z = _W[P]
            _M[P] = (_loc, {v: z[f'{v}_ZZ'] for v in 'ODE'}, {v: z[f'{v}_ZZ'] - (z[f'{v}_ZRU'][:, -RANK:] / (z[f'{v}_ev'][-RANK:] + WC * z[f'{v}_tau'])) @ z[f'{v}_ZRU'][:, -RANK:].T for v in 'ODE'})
        loc_, Gb, Gw = _M[P]; loc = loc_(P, rows)
    else:
        if fold not in _M:
            from track2.insession_r13_known import split_grams
            z = split_grams(fold); _M[fold] = ({g: i for i, g in enumerate(z['rows'])}, {v: z[f'Gb_{v}'] for v in 'ODE'}, {v: z[f'Gw_{v}'] for v in 'ODE'})
        pos, Gb, Gw = _M[fold]; loc = np.array([pos[g] for g in rows])
    ix = np.ix_(loc, loc); return dict(Gb={v: Gb[v][ix] for v in 'ODE'}, Gw={v: Gw[v][ix] for v in 'ODE'})


def prep(fold, mode, seed, sf=False, galt=None):
    """recorded sessions of one pass with the inputs of the chosen pieces: sf (piece 2), galt None | 'Gb' | 'Gw' (piece 4 / its control)."""
    ss = [dict(s) for s in sessions(fold, mode, seed, light=True)]
    if sf:
        if fold in KNOWN:
            for s, a in zip(ss, sf_inputs(fold, mode, seed)): s['p'] = np.maximum(a['p'], 1e-9); s['gate'] = a['gate']; s['teachers'] = dict(s['teachers'], pkg=s['p'])
        else:
            assert not any(sf_fires(s) for s in ss), ('the recognition rule fires on a stranger stream', fold, mode, seed)
    if galt:
        for s in ss: s['Galt'] = metric_grams(fold, s['rows'])[galt]
    return ss
