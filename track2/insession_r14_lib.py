"""Round 14 library: RECOGNISED streams on the exact replay (recorded real split packages of round 11: S1k2 = one released session of P04 / P10,
test sessions 2 and 3; S1k3 = two released sessions, test session 3), with the inputs the heads receive under the v27 package:
  * sf_recognise (thr 0.97, nmin 20, route + known): blend and gate from track2/stack_v27_lib.sf_inputs (classical term recomputed with the rule by
    track2/known2_classical on cached raw features, recorded deep terms added; P04 session 2 becomes a recognised stream);
  * teachers (raw posteriors per window, in the delivered order):
      t3      tri3 fused                         pkg     the package blend (classical + four person-conditioned deep terms)
      clsP    classical term of the blend (person head mixed in by the router / the rule)      deepP   the four person-conditioned deep terms
      clsG    classical term with the person head switched off (population heads only; recomputed with known2_classical, agreement gate forced shut)
      deepG   the deep networks' SHARED heads only (softmax of every seed's shared logits, mean over seeds; recorded)
      pkgG    clsG + deepG: the package with its person-specific part removed
rsessions(split, mode, seed) -> list of engine inputs, one per session, each with 'sid' = '<person>|<session>'."""
import json, os
import numpy as np
from track2.insession_r11_lib import ROOT, DUMP, FOLDS, KNOWN, ORDERS, ALL, BINS, sessions, meta, have
C14 = ROOT + '/.cache/track2/r14'; os.makedirs(C14, exist_ok=True)
_K = {}; _CF = {}

def _softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def cls_generic(split, mode, seed):
    """classical term of every session with the person head off (list of (n, 3)); cached."""
    fp = f'{C14}/clsG-{split}-{mode}-{seed}.npz'
    if not os.path.exists(fp):
        from track2.known2_classical import Classical
        from track2.known2_feats import load, weights
        if split not in _CF: _CF[split] = (Classical(weights(split)), load(split))
        C, F = _CF[split]; out = {}
        for j, s in enumerate(sessions(split, mode, seed, light=True)):
            n = len(s['rows']); out[f'c{j}'] = C.stream(F, np.asarray(s['rows']), sf_top=np.full(n, -1), g_sf=np.zeros(n))
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    z = np.load(fp); return [z[f'c{j}'] for j in range(len(z.files))]

def rsessions(split, mode, seed, sf=True):
    key = (split, mode, seed, sf)
    if key in _K: return _K[key]
    from track2.stack_v27_lib import sf_inputs
    M = meta(); z = np.load(f'{DUMP}/{split}/{mode}-{seed}.npz'); cfg = json.loads(str(z['cfg'])); wd = dict(S=cfg['deep_w'], F=cfg['fbc_w'], I=cfg['inc_w'], R=cfg['reve_w'])
    ss = [dict(s) for s in sessions(split, mode, seed, light=True)]; sfi = sf_inputs(split, mode, seed) if sf else [None] * len(ss); cg = cls_generic(split, mode, seed); out = []
    for s, a, c0 in zip(ss, sfi, cg):
        if a is not None: s['p'] = np.maximum(a['p'], 1e-9); s['gate'] = a['gate']
        T = dict(s['teachers']); deepP = sum(wd[k] * T['b' + k] for k in 'SFIR'); deepG = sum(wd[k] * _softmax(s['L'][k]).mean(1) for k in 'SFIR')
        T.update(pkg=s['p'], clsP=np.maximum(s['p'] - deepP, 1e-9), deepP=deepP, deepG=deepG, clsG=np.maximum(c0, 1e-9), pkgG=np.maximum(c0, 1e-9) + deepG)
        s['teachers'] = T; r0 = s['rows'][0]; s['sid'] = f"{M['subject'][r0]}|{M['session'][r0]}"; s['ctx'] = M['context'][s['rows']]; out.append(s)
    _K[key] = out
    if len(_K) > 40: _K.pop(next(iter(_K)))
    return out

def session_score(s, P):
    """official metric within one session: mean over its interface cells of the balanced accuracy (%)."""
    from sklearn.metrics import balanced_accuracy_score as bas
    return float(np.mean([100 * bas(s['y'][s['ctx'] == c], P[s['ctx'] == c].argmax(1)) for c in np.unique(s['ctx'])]))
