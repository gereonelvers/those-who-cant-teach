"""Round 4 engine: causal in-session learners on any feature view, with ORACLE (true labels of earlier windows) or
label-free (teacher) targets, and two ways of combining heads with the package:
  'fixed' : out = balance(p_pkg * prod_j H_j^(a_j r_t))                                     (rounds 1-3)
  'stack' : out = balance(softmax(w_0 log p_pkg + sum_j w_j log H_j)),  w >= 0 fitted at every refit on the past windows'
            LEAVE-ONE-OUT head predictions against the same targets (cross-entropy, ridge rho toward the prior exponents).
Head j = kernel ridge on view v_j (Gram double-centred on the past / mean diagonal, optional spectral power pw), ridge lam_j,
H_j = softmax(beta * score).  Window t only ever uses windows < t of its stream.   S3 folds.
feat(k, name): feature registry (see FEATS doc below).  Everything that touches y is behind targets='true' (ORACLE)."""
import numpy as np, os, json, hashlib
from scipy.optimize import minimize
from track2.insession_r3_lib import *          # insession_lib, v2, teacher(), ramp(), gate(), eta_weights(), popfeat()
from track2.insession_fam import xview, FAMS
BINS = ((0, 12), (12, 30), (30, 60), (60, 90), (90, 130), (130, 999))
FD = R + '/data/track2/official/feats_uv'
_IU = np.triu_indices(41); _DG = np.tile(_IU[0] == _IU[1], 7)

def _offdiag(dim, nb):
    c = int(round((np.sqrt(8. * dim / nb + 1.) - 1.) / 2.)); iu = np.triu_indices(c); return ~np.tile(iu[0] == iu[1], nb)

# ------------------------------------------------------------------ features
_F = {}
def _raw(k, name):
    if name == 'oc':
        from track2.insession_ocular import oc; return oc(k).astype(np.float64)
    from track2.insession_views import fview; return fview(k, name[3:]).astype(np.float64)

def feat(k, name):
    """tsg tsgO tsgD le erp (cached views) | lec | x:<fam>-<geom>[|O|D] (round-2 tangent-space families) | p:osc p:sh p:slow (tri3 features)
    | oc fv:coh fv:cor fv:lv (raw-derived; scaled by the pooled within-stream std of the OTHER nine S3 folds)
    | u:<file> (data/track2/official/feats_uv/<file>.npy standardised like the cached views: causal re-centring, training-row std)
    | w:<pow>:<view> (view with per-feature weights eta^pow learned on the fold's training people)."""
    key = (k, name)
    if key in _F: return _F[key]
    if name in ('tsg', 'le', 'erp'): X = views(k)[name]
    elif name == 'tsgO': X = views(k)['tsg'][:, ~_DG]
    elif name == 'tsgD': X = views(k)['tsg'][:, _DG]
    elif name == 'lec': X = base(k)['F'].astype(np.float64)
    elif name.startswith('x:'):
        parts = name[2:].split('|'); fam, geom = parts[0].split('-', 1); X = xview(fam, geom, k, build=False).astype(np.float64)
        if len(parts) > 1:
            od = _offdiag(X.shape[1], len(FAMS[fam]['bands'])); X = X[:, od] if parts[1] == 'O' else X[:, ~od]
    elif name.startswith('p:'): X = popfeat(k, name[2:])
    elif name == 'oc' or name.startswith('fv:'):
        X = _raw(k, name); oth = [f for f in S3 if f != k]; v = 0.0; m = 0
        for f in oth:
            Z = _raw(f, name); v = v + ((Z - Z.mean(0)) ** 2).sum(0); m += len(Z)
        X = X / (np.sqrt(v / m) + 1e-9)
    elif name.startswith('u:'):
        from track2.insession_bank import meta, causal_center
        fp = f'{C}/uv-{name[2:]}-{k}.npy'
        if not os.path.exists(fp):
            m = meta(); Fa = np.load(f'{FD}/{name[2:]}.npy').astype(np.float64); tr = np.flatnonzero(m['person'] != k[3:])
            seg = np.array([f'{a}|{b}' for a, b in zip(m['person'][tr], m['session'][tr])]); prior = Fa[tr].mean(0)
            sd = causal_center(Fa[tr], seg, prior).std(0); sd = np.where(sd > 0, sd, 1.)
            np.save(fp, (causal_center(Fa[base(k)['ite']], base(k)['seg'], prior) / sd).astype(np.float32))
        X = np.load(fp).astype(np.float64)
    elif name.startswith('w:'):
        _, pw, view = name.split(':', 2); bv = 'tsg' if view.startswith('tsg') else view; w = eta_weights(k, bv) ** float(pw)
        if view == 'tsgO': w = w[~_DG]
        if view == 'tsgD': w = w[_DG]
        X = feat(k, view) * np.sqrt(w / w.mean())
    else: raise KeyError(name)
    _F[key] = np.ascontiguousarray(X, dtype=np.float64)
    return _F[key]

_G = {}
def gram(k, name):
    if (k, name) not in _G: X = feat(k, name); _G[(k, name)] = X @ X.T
    return _G[(k, name)]

# ------------------------------------------------------------------ engine
def _cen(G, t0, te):
    Gp = G[:t0, :t0]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm
    kq = G[te, :t0] - m0 - G[te, :t0].mean(1, keepdims=True) + mm; sc = np.trace(Kc) / t0
    return Kc / sc, kq / sc

def _sink(q, it=8):
    n = len(q)
    for _ in range(it): q = q / q.sum(0, keepdims=True) * (n / 3); q = q / q.sum(1, keepdims=True)
    return q

def _lsm(s, beta):
    z = beta * s; z = z - z.max(-1, keepdims=True); return z - np.log(np.exp(z).sum(-1, keepdims=True))

def fit_w(X, q, w0, rho, wmax=4.0, sw=None):
    """X (m, J, 3) log-probabilities, q (m, 3) targets; returns w >= 0 (a free class bias is fitted and discarded)."""
    J = X.shape[1]; sw = np.ones(len(X)) if sw is None else sw
    def f(p):
        w, b = p[:J], p[J:]; z = np.einsum('mjc,j->mc', X, w) + b; z = z - z.max(1, keepdims=True); lz = z - np.log(np.exp(z).sum(1, keepdims=True))
        D = (np.exp(lz) - q) * sw[:, None]
        return -(sw[:, None] * q * lz).sum() + rho * ((w - w0) ** 2).sum(), np.concatenate([np.einsum('mjc,mc->j', X, D) + 2 * rho * (w - w0), D.sum(0)])
    r = minimize(f, np.concatenate([w0, np.zeros(3)]), jac=True, method='L-BFGS-B', bounds=[(0.0, wmax)] * J + [(None, None)] * 3, options=dict(maxiter=60))
    return r.x[:J]

def engine(k, specs, targets='true', mode='fixed', beta=3.0, min_n=12, step=1, T=90.0, gamma=4.0, rho=10.0, w_pkg=1.0, fit_from=30, fit_every=3,
           base_exp=None, ret='out', pkg='p_AB'):
    """specs: list of dicts(view, lam, a[, pw]).  targets: 'true' (ORACLE one-hot of earlier windows) or an (n,3) array of soft labels.
    Returns the balanced output (n,3) [ret='out'], or (out, W per window, per-head causal log H) [ret='all']."""
    d = base(k); n = len(d['y']); lpk = np.log(d[pkg]); J = len(specs); idx = np.arange(n)
    oracle = isinstance(targets, str) and targets == 'true'
    Q = np.eye(3)[d['y']] if oracle else np.asarray(targets)
    LH = np.zeros((n, J, 3)) + np.log(1 / 3); a0 = np.array([s['a'] for s in specs], float); W = np.tile(np.concatenate([[w_pkg], a0]), (n, 1))
    r = np.minimum(1.0, idx / T) if T else np.ones(n); w = None
    for t0 in range(min_n, n, step):
        te = np.arange(t0, min(t0 + step, n))
        if oracle: q = Q[:t0] + 1e-3; qb = q / q.sum(0) * (t0 / 3)
        else: q = np.maximum(Q[:t0], 1e-6) ** gamma; q /= q.sum(1, keepdims=True); qb = _sink(q)
        Tq = qb - qb.mean(0); LOO = np.empty((t0, J, 3)) if mode == 'stack' else None
        for j, s in enumerate(specs):
            Kc, kq = _cen(gram(k, s['view']), t0, te)
            if s.get('pw', 1.0) != 1.0 or s.get('defl', 0):
                ev, U = np.linalg.eigh(Kc); keep = ev > 1e-8 * ev.max(); ev, U = ev[keep][::-1], U[:, keep][:, ::-1]; kd = min(s.get('defl', 0), len(ev) - 3); ev, U = ev[kd:], U[:, kd:]; pw = s.get('pw', 1.0)
                kq = (kq @ U) * ev ** (pw - 1.0) @ U.T; Kc = (U * ev ** pw) @ U.T; sc = np.trace(Kc) / t0; Kc, kq = Kc / sc, kq / sc
            Mi = np.linalg.inv(Kc + s['lam'] * np.eye(t0)); A = Mi @ Tq; LH[te, j] = _lsm(kq @ A, beta)
            if mode == 'stack' and t0 >= fit_from and (t0 - fit_from) % fit_every < step:
                h = 1.0 - s['lam'] * np.diag(Mi); res = s['lam'] * A                      # residual = T - Hm T = lam * Mi T
                LOO[:, j] = _lsm(Tq - res / np.maximum(1.0 - h, 1e-6)[:, None], beta)
        if mode == 'stack' and t0 >= fit_from and (t0 - fit_from) % fit_every < step:
            X = np.concatenate([np.log(nrm(d['P_AB'] if pkg == 'p_AB' else d[pkg]))[:t0, None], LOO], 1)
            qq = (Q[:t0] if oracle else q); cw = t0 / (3 * np.maximum(qq.sum(0), 1e-9)); sw = (qq * cw).sum(1)
            w = fit_w(X, qq, np.concatenate([[w_pkg], a0 * r[t0]]), rho, sw=sw)
        W[te] = w if w is not None else np.concatenate([[w_pkg], a0 * r[t0]])[None]
        if w is None or mode == 'fixed': W[te, 1:] = a0[None] * r[te, None]
    lp = W[:, :1] * lpk * (1.0 if base_exp is None else base_exp) + np.einsum('nj,njc->nc', W[:, 1:], LH)
    p = np.exp(lp - lp.max(1, keepdims=True)); out = balance(p / p.sum(1, keepdims=True), d['seg'], float(d['bal_step']))
    return (out, W, LH) if ret == 'all' else out

# ------------------------------------------------------------------ scoring
_ref = {}
def report(tag, outs, show_bins=False, quiet=False):
    """outs: {S3 fold: balanced output}. Prints allLOSO / easy delta, per person; optionally accuracy change per position bin (points)."""
    if not _ref: _ref.update(ref_per())
    dl = np.array([fold_score(k, outs[k]) - _ref[k] for k in S3]); res = dict(allLOSO=float(dl.mean()), easy=float(dl[[0, 1, 5, 6, 7, 8]].mean()), per=dl.round(1).tolist())
    b = []
    for lo, hi in BINS:
        b.append(float(np.mean([100 * ((outs[k][lo:hi].argmax(1) == base(k)['y'][lo:hi]).mean() - (base(k)['P_AB'][lo:hi].argmax(1) == base(k)['y'][lo:hi]).mean()) for k in S3])))
    res['bins'] = np.round(b, 1).tolist()
    if not quiet:
        print('%-66s all %+6.2f easy %+5.2f | %s%s' % (tag, res['allLOSO'], res['easy'], ' '.join('%+3.0f' % v for v in dl), ('  | bins ' + ' '.join('%+.0f' % v for v in b)) if show_bins else ''), flush=True)
    return res

def _job(a):
    k, specs, kw = a; return k, engine(k, specs, **kw)

def run(tag, specs, pool=None, show_bins=False, quiet=False, **kw):
    jobs = [(k, specs, kw) for k in S3]
    outs = dict(pool.map(_job, jobs) if pool is not None else map(_job, jobs))
    return report(tag, outs, show_bins, quiet), outs

if __name__ == '__main__':
    from multiprocessing import Pool
    OD = [dict(view='tsgO', lam=0.1, a=0.75), dict(view='tsgD', lam=0.3, a=0.15)]
    V19 = [dict(view='tsgO', lam=0.1, a=0.75), dict(view='tsgD', lam=0.3, a=0.3), dict(view='x:aug-g|O', lam=0.3, a=0.3), dict(view='erp', lam=1.0, a=0.15)]
    with Pool(5) as pool:
        print('position bins:', BINS, '(accuracy change in points, mean over the ten strangers)')
        run('ORACLE O^.75 x D^.15, ramp 90 (reference: +12.19)', OD, pool, True)
        run('ORACLE O^.5 x D^.5, no ramp (reference: +12.61)', [dict(OD[0], a=0.5), dict(OD[1], a=0.5)], pool, True, T=0)
        run('ORACLE v19 head set O.75 D.3 A.3 E.15, ramp 90', V19, pool, True)
        run('ORACLE v19 head set, no ramp', V19, pool, True, T=0)
        run('ORACLE v19 head set, no ramp, start at window 6', V19, pool, True, T=0, min_n=6)
        tb = {k: teacher(k, 'tri3') for k in S3}
        r_ = report('label-free check: O^1 x D^.3 taught by tri3 (expect +5.83)', dict(pool.map(_job, [(k, [dict(OD[0], a=1.0), dict(OD[1], a=0.3)], dict(targets=tb[k])) for k in S3])), True)
