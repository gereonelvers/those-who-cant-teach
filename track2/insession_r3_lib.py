"""Round 3 infrastructure: in-session heads with a selectable TEACHER (soft-label source), cached on disk.

head(cfg) -> {fold: H (n,3)}: cfg = round-2 head cfg (vw, lam, gamma, beta_h, min_n, step ...) plus
  teacher: 'pkg' (package P_AB) | 'tri3' (population model; 'power' variant on SCH) | 'tri3s0|3|6|9' (single 3-seed teacher, S3 folds)
           | 'gated' ((1-g) tri3 + g package, g = max(router gate, deep person gate) * agreement  -- the shipped rule)
           | {'stage': [[cfg_j, alpha_j], ...], 'ramp': T}  = the causal mixed output of earlier heads (second-stage teacher)
  folds:   'S3' restricts the computation to the ten stranger folds (others stay uniform = no effect).
Extra student views (added to track2.insession_v2.Grams without editing it):
  'p:osc' 'p:sh' 'p:slow' 'p:oscsh' : tri3's own penultimate features (S3 folds), plain linear kernel, 3 seeds concatenated
  'f:pop-osc' ...                    : the same, z-scored with past-window statistics
  'w:<mode>:<pow>:<view>'            : cached tsg-type view with per-feature weights learned from the fold's TRAINING people
                                       (mode eta = within-session class effect size; S3 folds).
mix(k, heads, alphas, gates) = deployed_balance(p_AB * prod_j H_j^(alpha_j * gate_j)).  Nothing here reads y (except oracle 'labels': 'true')."""
import numpy as np, json, hashlib, os
from track2.insession_lib import *
from track2 import insession_v2 as v2
HC = C + '/heads3'; os.makedirs(HC, exist_ok=True)
nrm = lambda P: P / P.sum(1, keepdims=True)

# ---------------------------------------------------------------- extra student views
_pop = {}
def popfeat(k, name):
    if (k, name) not in _pop:
        z = np.load(R + f'/.cache/track2/pop-feats/tri3-{k[3:]}.npz'); pos = {r: i for i, r in enumerate(z['idx'])}
        sel = np.array([pos[r] for r in base(k)['ite']])
        parts = {'osc': ('osc',), 'sh': ('sh',), 'slow': ('slow',), 'oscsh': ('osc', 'sh'), 'all': ('osc', 'sh', 'slow')}[name]
        _pop[(k, name)] = np.concatenate([z[p].astype(np.float64)[s][sel] for p in parts for s in range(z[p].shape[0])], 1)
    return _pop[(k, name)]

_w = {}
def eta_weights(k, view='tsg'):
    """per-feature within-session class effect size, averaged over the TRAINING sessions of fold k (labels of training people only)."""
    if (k, view) not in _w:
        fp = f'{C}/etaw-{view}-{k}.npy'
        if not os.path.exists(fp):
            from track2.insession_bank import bank
            b = bank(k); X = b[view].astype(np.float64); y = b['y']; et = []
            for g in np.unique(b['seg']):
                m = b['seg'] == g; x = X[m]; yy = y[m]; mu = x.mean(0); tot = ((x - mu) ** 2).sum(0) + 1e-9
                et.append(sum((yy == c).sum() * (x[yy == c].mean(0) - mu) ** 2 for c in range(3)) / tot)
            np.save(fp, np.mean(et, 0))
        _w[(k, view)] = np.load(fp)
    return _w[(k, view)]

_orig_missing, _orig_feat = v2.Grams.__missing__, v2.Grams.feat
def _missing(self, name):
    if name.startswith('p:'):
        F = popfeat(self.k, name[2:])[self.idx]; self[name] = F @ F.T; return self[name]
    if name.startswith('w:'):
        _, mode, pw, view = name.split(':', 3); iu = np.triu_indices(41); dg = np.tile(iu[0] == iu[1], 7)
        base_view, part = (view[:-1], view[-1]) if view in ('tsgO', 'tsgD') else (view, '')
        F = views(self.k)[base_view][self.idx]; w = eta_weights(self.k, base_view) ** float(pw)
        if part: sel = ~dg if part == 'O' else dg; F, w = F[:, sel], w[sel]
        w = w / w.mean(); self[name] = (F * w) @ F.T; return self[name]
    return _orig_missing(self, name)
def _feat(self, name):
    if name.startswith('pop-'):
        if not hasattr(self, '_f'): self._f = {}
        if name not in self._f: self._f[name] = popfeat(self.k, name[4:])[self.idx]
        return self._f[name]
    return _orig_feat(self, name)
v2.Grams.__missing__, v2.Grams.feat = _missing, _feat

# ---------------------------------------------------------------- teachers
_gate = {}
def gate(k, mode='lin'):
    """shipped recognition gate max(router, deep person gate) * agreement; modes reshape it (label-free, per window):
    'sq' gate^2, 'thr' clip((gate-.3)/.4,0,1), 'hard' gate>.5, 'cum' = causal running mean of the gate over the stream so far (then 'thr')."""
    if not _gate:
        z = np.load(C + '/gate-deep2.npz')
        for f in FOLDS: _gate[f] = np.maximum(z['g_' + f], z['s_' + f]) * z['a_' + f]
    g = _gate[k]
    if mode == 'lin': return g
    if mode == 'sq': return g ** 2
    if mode == 'thr': return np.clip((g - 0.3) / 0.4, 0, 1)
    if mode == 'hard': return (g > 0.5).astype(float)
    if mode == 'cum':
        out = np.empty_like(g)
        for idx in streams(k): out[idx] = np.cumsum(g[idx]) / np.arange(1, len(idx) + 1)
        return np.clip((out - 0.3) / 0.4, 0, 1)
    raise KeyError(mode)

_ramp = {}
def ramp(T=90.0):
    if T not in _ramp: _ramp[T] = {k: np.concatenate([np.minimum(1.0, np.arange(len(i)) / T) for i in streams(k)]) for k in FOLDS}
    return _ramp[T]

_T = {}
def teacher(k, name):
    key = (k, json.dumps(name, sort_keys=True))
    if key in _T: return _T[key]
    d = base(k); seg, step, ite = d['seg'], float(d['bal_step']), d['ite']
    if isinstance(name, dict):
        hs = [(head(c), a) for c, a in name['stage']]; r = ramp(name.get('ramp', 90.0))
        if name.get('base', 'pkg') == 'pkg':      # the causal mixed output (package x heads), as deployed
            out = mix(k, [h for h, _ in hs], [a for _, a in hs], [r] * len(hs))
        else:                                     # teacher x heads, package left out
            lp = np.log(teacher(k, name['base'])) + sum(a * r[k][:, None] * np.log(np.maximum(h[k], 1e-9)) for h, a in hs)
            out = nrm(np.exp(lp - lp.max(1, keepdims=True)))
    elif name == 'pkg': out = d['P_AB']
    else:
        from track2.insession_teacher_full import T
        t3 = T(k, 'power' if k == 'SCH' else 'fused')[ite]
        if name.startswith('tri3s') and k.startswith('S3-'):
            from track2.v7_reference import P as PR
            t3 = PR(f'pop-tri3-s{name[5:]}', '120')[ite]
        out = nrm(balance(t3, seg, step))
        if name.startswith('gated'):
            g = gate(k, name.split(':')[1] if ':' in name else 'lin')[:, None]; out = (1 - g) * out + g * nrm(balance(d['p_AB'], seg, step))
    _T[key] = out
    return out

# ---------------------------------------------------------------- heads
def head(cfg):
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]; fp = f'{HC}/{key}.npz'
    if os.path.exists(fp):
        z = np.load(fp); return {k: z[k] for k in FOLDS}
    hc = {a: b for a, b in cfg.items() if a not in ('teacher', 'folds')}; out = {}
    for k in FOLDS:
        d = base(k); H = np.full((len(d['y']), 3), 1 / 3)
        if cfg.get('folds') != 'S3' or k.startswith('S3-'):
            P = teacher(k, cfg.get('teacher', 'pkg'))
            for idx, G, O in v2.data(k):
                H[idx] = v2.stream_head(G, O, P[idx], hc, y=d['y'][idx] if hc.get('labels') == 'true' else None)[:, :3]
        out[k] = H
    tmp = f'{fp}.{os.getpid()}.tmp.npz'; np.savez(tmp, **out); os.replace(tmp, fp)      # atomic: parallel workers may compute the same head
    return out

def mix(k, heads, alphas, gates=None):
    d = base(k); lp = np.log(d['p_AB'])
    for j, (H, a) in enumerate(zip(heads, alphas)):
        g = 1.0 if gates is None or gates[j] is None else gates[j][k][:, None]
        lp = lp + a * g * np.log(np.maximum(H[k], 1e-9))
    p = np.exp(lp - lp.max(1, keepdims=True))
    return balance(p / p.sum(1, keepdims=True), d['seg'], float(d['bal_step']))

def score(heads, alphas, gates=None, folds=FOLDS):
    return {k: fold_score(k, mix(k, heads, alphas, gates)) for k in folds}

_ref = {}
def line(tag, per, s3_only=False):
    if not _ref: _ref.update(ref_per())
    dl = [per[k] - _ref[k] for k in S3]; easy = np.mean([dl[i] for i in (0, 1, 5, 6, 7, 8)])
    extra = '' if s3_only or 'SCH' not in per else ' SCH %+5.2f PK %+5.2f' % (per['SCH'] - _ref['SCH'], (per['S1k2'] - _ref['S1k2'] + per['S1k3'] - _ref['S1k3']) / 2)
    print('%-62s easy %+5.2f all %+5.2f%s | up %2d |' % (tag, easy, np.mean(dl), extra, sum(v > 0 for v in dl)), ' '.join('%+.0f' % v for v in dl), flush=True)
    return float(np.mean(dl))

def gated_ramp(T=90.0, shrink=0.5, mode='lin'):
    """shipped exponent rule: ramp * (1 - shrink * gate)."""
    r = ramp(T); return {k: r[k] * (1 - shrink * gate(k, mode)) for k in FOLDS}

if __name__ == '__main__':
    B = dict(gamma=4.0, beta_h=3.0, min_n=12, step=1, bl=0)
    O = lambda t, lam=0.1: head(dict(B, vw={'tsgO': 1}, lam=lam, teacher=t)); D = lambda t, lam=0.3: head(dict(B, vw={'tsgD': 1}, lam=lam, teacher=t))
    r = ramp()
    line('teacher pkg, 0.75/0.15  (round 2; expect +3.85)', score([O('pkg'), D('pkg')], [0.75, 0.15], [r, r]))
    line('teacher tri3, 0.75/0.15 (expect +4.93)', score([O('tri3'), D('tri3')], [0.75, 0.15], [r, r]))
    line('teacher tri3, 1.0/0.3   (expect +5.83)', score([O('tri3'), D('tri3')], [1.0, 0.3], [r, r]))
    for s in (0, 3, 6, 9): line(f'teacher tri3 seeds {s}, 0.75/0.15 (expect +4.84..+5.10)', score([O(f'tri3s{s}'), D(f'tri3s{s}')], [0.75, 0.15], [r, r]), s3_only=True)
    gr = gated_ramp()
    line('GATED teacher, 1.0/0.3 x (1 - .5 gate) (expect +5.31 / +5.35 / SCH +0.58 / PK +1.20)', score([O('gated'), D('gated')], [1.0, 0.3], [gr, gr]))
