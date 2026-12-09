"""Round 16 library: the FINAL PRODUCT of the in-session heads as data.

dump(fold, mode, seed, cfg)   one recorded pass of a real fold package (round-11 recordings) through track2/insession_r16_engine with comp=True:
    per session the log outputs of every component that enters the product, the design weights, the package blend, the neighbours and detector
    weight of the output balance, label-free reliability statistics -> .cache/track2/r16/dump-<cfg>/<fold>/<mode>-<seed>.npz
    cfg 'm'  = v27m: v26 heads + ocw 0.25 + population metric rank 32 (Gram matrices of track2/stack_v27_lib.metric_grams); recognised splits with
               the sf_recognise inputs.     cfg 'm2' = v27m + the two-view rank-20 heads of round 15 (Gram matrices of insession_r15_feats).
combine(s, Wc, pw)            the product re-weighted:  log pm_t = pw_t * log p_pkg_t + sum_c Wc[t, c] * L[t, c];  then the UNCHANGED output balance
    (state neighbours, detector blend with the time-local mean, ocw).  Vectorised over M weightings: Wc (M, n, C), pw (M, n).  With the design weights
    it reproduces the engine's output (`insession_r16_run check`).  Only the product changes: what the heads teach each other is untouched.
Scores: official metric (balanced accuracy per person x session x interface cell, mean over the cells of the fold)."""
import json, os
import numpy as np
from track2.insession_r11_lib import ROOT, FOLDS, KNOWN, ORDERS, ALL, BINS, PEOPLE, meta
C16 = ROOT + '/.cache/track2/r16'; os.makedirs(C16, exist_ok=True)
XV = ('osc', 'sh', 'slow'); K0 = 3.0; OCW = 0.25; BAL_STEP = 0.05
V27 = dict(partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3, ocw=OCW)
_G15 = {}

def _inputs(fold, mode, seed, cfg):
    from track2.stack_v27_lib import prep
    if cfg == 'm': return prep(fold, mode, seed, sf=fold in KNOWN, galt='Gw'), dict(V27)
    from track2.insession_r15_run import _grams
    from track2.insession_r11_engine import V22
    z, pos = _grams(fold); ss = []
    for s in prep(fold, mode, seed, sf=fold in KNOWN):
        loc = np.array([pos[g] for g in s['rows']]); ix = np.ix_(loc, loc)
        ss.append(dict(s, G=dict(s['G'], Ok=z['Om20'][ix], Dk=z['Dm20'][ix]), Galt={'O': z['Om41'][ix], 'D': z['Dm41'][ix], 'E': z['Em'][ix]}))
    return ss, dict(V27, spec={**V22, 'O': (0.1, 0.375), 'D': (0.3, 0.15), 'Ok': (0.1, 0.375), 'Dk': (0.3, 0.15)}, keep=('O', 'D', 'Ok', 'Dk'))

def dump(fold, mode, seed, cfg='m'):
    fp = f'{C16}/dump-{cfg}/{fold}/{mode}-{seed}.npz'
    if not os.path.exists(fp):
        from track2.insession_r16_engine import engine
        M = meta(); ss, kw = _inputs(fold, mode, seed, cfg); out = {}
        for j, s in enumerate(ss):
            o, cp = engine(s, comp=True, **kw); rows = np.asarray(s['rows'])
            cell = np.array([f"{M['subject'][r]}|{M['session'][r]}|{M['context'][r]}" for r in rows])
            for k in ('L', 'Wd', 'lpk', 'lT', 'lPb', 'r', 'g', 'w', 'nb', 'stats'): out[f's{j}_{k}'] = cp[k].astype(np.float32) if k in ('L', 'stats') else cp[k]
            out[f's{j}_rows'] = rows; out[f's{j}_y'] = s['y']; out[f's{j}_cell'] = cell; out[f's{j}_out'] = o; out[f's{j}_run'] = s['run']
        out['names'] = np.array(cp['names']); out['snames'] = np.array(cp['snames']); out['n_sessions'] = np.array(len(ss))
        os.makedirs(os.path.dirname(fp), exist_ok=True); tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    return fp

_P = {}
def load(fold, mode, seed, cfg='m'):
    key = (fold, mode, seed, cfg)
    if key not in _P:
        z = np.load(dump(fold, mode, seed, cfg)); names = [str(x) for x in z['names']]; sn = [str(x) for x in z['snames']]
        _P[key] = [dict(names=names, snames=sn, **{k: z[f's{j}_{k}'] for k in ('L', 'Wd', 'lpk', 'lT', 'lPb', 'r', 'g', 'w', 'nb', 'stats', 'rows', 'y', 'cell', 'out', 'run')}) for j in range(int(z['n_sessions']))]
        for s in _P[key]: s['L'] = s['L'].astype(np.float64); s['stats'] = s['stats'].astype(np.float64)
    return _P[key]

def balance(PM, nb, w, ocw=OCW, bal_step=BAL_STEP):
    """the engine's output balance for M product sequences PM (M, n, 3) of one stream."""
    M, n, _ = PM.shape; out = np.empty_like(PM); a = np.full((M, 3), 1 / 3); cs = np.zeros((M, 3))
    for t in range(n):
        P = PM[:, t]; ix = nb[t][nb[t] >= 0]; q = (K0 / 3 + P + (PM[:, ix].sum(1) if len(ix) else 0.0)) / (K0 + 1 + len(ix))
        if ocw > 0: q = (1 - ocw) * q + ocw * (K0 / 3 + P + cs) / (K0 + 1 + t)
        a = a + max(1.0 / (3.0 + t + 1), bal_step) * (P - a); q = w[t] * a + (1 - w[t]) * q; r = P / np.maximum(q, 1e-6); out[:, t] = r / r.sum(1, keepdims=True); cs = cs + P
    return out

def combine(s, Wc=None, pw=None, extra=None):
    """Wc (M, n, C) or (n, C) weights of the components (None = design), pw (M, n) or (n,) exponent of the package blend (None = 1),
    extra (M, n, 3) further log terms -> balanced outputs (M, n, 3)."""
    Wc = s['Wd'] if Wc is None else Wc; Wc = Wc[None] if Wc.ndim == 2 else Wc; M = len(Wc); n = len(s['y'])
    pw = np.ones((M, n)) if pw is None else np.broadcast_to(pw if np.ndim(pw) == 2 else np.asarray(pw)[None], (M, n))
    lp = pw[:, :, None] * s['lpk'][None] + np.einsum('mtc,tck->mtk', Wc, s['L'])
    if extra is not None: lp = lp + extra
    e = np.exp(lp - lp.max(-1, keepdims=True)); return balance(e / e.sum(-1, keepdims=True), s['nb'].astype(int), s['w'])

def cell_scores(pred, y, cell):
    """pred (M, N) arg-max classes of the windows of one fold pass -> (M,) official score."""
    out = []
    for c in np.unique(cell):
        m = cell == c; out.append(np.mean([(pred[:, m & (y == k)] == k).mean(1) for k in range(3) if (m & (y == k)).any()], 0))
    return 100 * np.mean(out, 0)
