"""Causal in-session heads on any mix of views (le, tsg, erp = cached classical views; oc = causal ocular-event view).
All label-free unless cfg['labels']=='true' (ORACLE ceiling, clearly marked by the caller).

Per stream, at refit points t0 (every `step` windows, past = windows < t0):
  kernels: per view, linear kernel of the past windows, centred on the past, unit mean diagonal
           ('oc' is z-scored per feature with past-window statistics first); views combined with weights `vw`.
  targets: q = balance(package posterior ^ gamma)  [Sinkhorn to equal class mass]   (or true one-hot for the oracle)
  optional anchored leave-one-out EM (beta>0): s = LOO kernel-ridge prediction of q-1/3; q <- balance(softmax(gamma log p + beta s))
  head:    kernel ridge (lam) on q; H(window) = softmax(beta_h * prediction) for windows t0..t0+step-1
"""
import numpy as np
from track2.insession_lib import *
from track2.insession_ocular import oc

_cache = {}
_IU = np.triu_indices(41); _DG = _IU[0] == _IU[1]

class Grams(dict):
    """lazy per-stream Gram matrices by view name:
    le | tsg | erp | lec (causally centred le_car from base F) | tsg[O|D][b<digits>]  (O = off-diagonal tangent entries
    = cross-channel covariance terms, D = diagonal = per-channel power terms; b = subset of the 7 bands 4-8,8-12,12-16,16-20,20-24,24-30,30-38 Hz)."""
    def __init__(self, k, idx):
        super().__init__(); self.k, self.idx = k, idx
    def feat(self, name):
        if not hasattr(self, '_f'): self._f = {}
        if name not in self._f:
            from track2.insession_views import fview
            base_name, _, bs = name.partition(':b')
            F = fview(self.k, base_name)[self.idx].astype(np.float64)
            if bs:
                nb = {'coh': 3, 'cor': 7, 'lv': 7}[base_name]; F = F.reshape(len(F), nb, -1)[:, [int(c) for c in bs]].reshape(len(F), -1)
            self._f[name] = F
        return self._f[name]
    def __missing__(self, name):
        k, idx = self.k, self.idx
        if name.startswith('x:'):
            # raw-derived tangent-space family (track2.insession_fam): 'x:<fam>-<geom>[|O|D][|b<digits>]', nb bands x 861 (or 3403) entries
            from track2.insession_fam import xview, FAMS
            parts = name[2:].split('|'); fam, geom = parts[0].split('-', 1)
            F = xview(fam, geom, k, build=False)[idx].astype(np.float64); nb = len(FAMS[fam]['bands']); T = F.reshape(len(idx), nb, -1)
            c = 82 if FAMS[fam].get('lag') else 41; iu = np.triu_indices(c); dg = iu[0] == iu[1]
            for o in parts[1:]:
                if o == 'O': T = T[:, :, ~dg]
                elif o == 'D': T = T[:, :, dg]
                elif o[0] == 'b': T = T[:, [int(ch) for ch in o[1:]]]
            F = T.reshape(len(idx), -1)
        elif name in VIEWS: F = views(k)[name][idx]
        elif name == 'lec': F = base(k)['F'][idx].astype(np.float64)
        elif name.startswith('tsg'):
            T = views(k)['tsg'][idx].reshape(len(idx), 7, 861); rest = name[3:]
            if rest[:1] in ('O', 'D'):
                T = T[:, :, ~_DG] if rest[0] == 'O' else T[:, :, _DG]; rest = rest[1:]
            if rest[:1] == 'b':
                T = T[:, [int(c) for c in rest[1:]]]
            elif rest[:1] == 'B':
                T = T[:, [int(rest[1:])]]
            F = T.reshape(len(idx), -1)
        else: raise KeyError(name)
        self[name] = F @ F.T
        return self[name]

def data(k):
    if k not in _cache:
        O = oc(k)
        _cache[k] = [(idx, Grams(k, idx), O[idx]) for idx in streams(k)]
    return _cache[k]

def sinkhorn(r, it=8):
    n = len(r)
    for _ in range(it):
        r = r / r.sum(0, keepdims=True) * (n / 3); r = r / r.sum(1, keepdims=True)
    return r

def bsinkhorn(r, bl, it=8):
    """balance inside consecutive blocks of bl windows (no run boundaries needed; last short block merged)."""
    n = len(r)
    if not bl or n < 2 * bl: return sinkhorn(r, it)
    edges = list(range(0, n, bl))
    if n - edges[-1] < 0.6 * bl: edges.pop()
    edges.append(n); out = r.copy()
    for a, b in zip(edges[:-1], edges[1:]): out[a:b] = sinkhorn(r[a:b], it)
    return out

def kern(view, G, O, t0, te, ocsel=None):
    """-> (Kc past x past, kq te x past), centred on the past, unit mean diagonal."""
    if view == 'oc' or view.startswith('f:'):
        # feature views (ocular, or raw-derived f:coh / f:cor / f:lv[:b<digits>]): z-scored per feature with PAST-window statistics
        if view == 'oc': Z = O if ocsel is None else O[:, ocsel]
        else: Z = G.feat(view[2:])
        mu = Z[:t0].mean(0); sd = Z[:t0].std(0) + 1e-6
        A = (Z[:t0] - mu) / sd; a = (Z[te] - mu) / sd
        Kc = A @ A.T; kq = a @ A.T
    elif '~' in view:
        # causal temporal high-pass: past windows minus a centred moving average (+-w, truncated at t0-1),
        # test window minus the trailing mean of its last w+1 windows; then centred like the others
        name, w = view.split('~'); w = int(w); g = G[name]
        M = np.eye(t0)
        for i in range(t0):
            a, b = max(0, i - w), min(t0, i + w + 1); M[i, a:b] -= 1.0 / (b - a)
        Kc = M @ g[:t0, :t0] @ M.T
        rows = []
        for i in te:
            m = np.zeros(i + 1); m[i] = 1.0; a = max(0, i - w); m[a:i + 1] -= 1.0 / (i + 1 - a)
            rows.append(m @ g[:i + 1, :t0] @ M.T)
        kq = np.array(rows)
        m0 = Kc.mean(0); mm = Kc.mean()
        kq = kq - m0 - kq.mean(1, keepdims=True) + mm
        Kc = Kc - m0 - m0[:, None] + mm
    else:
        g = G[view]; Gp = g[:t0, :t0]; m0 = Gp.mean(0); mm = Gp.mean()
        Kc = Gp - m0 - m0[:, None] + mm
        kq = g[te, :t0] - m0 - g[te, :t0].mean(1, keepdims=True) + mm
    sc = np.trace(Kc) / t0
    return Kc / sc, kq / sc

def stream_head(G, O, P, cfg, y=None, diag=None):
    n = len(P); H = np.full((n, 4 if cfg.get('r2') else 3), 1 / 3)
    if cfg.get('r2'): H[:, 3] = 0.0
    lam, gamma, beta = cfg.get('lam', 0.3), cfg.get('gamma', 4.0), cfg.get('beta', 0.0)
    step, min_n, iters, beta_h = cfg.get('step', 3), cfg.get('min_n', 24), cfg.get('iters', 15), cfg.get('beta_h', 3.0)
    vw = cfg.get('vw', {'tsg': 1.0}); lp = np.log(np.maximum(P, 1e-6))
    for t0 in range(min_n, n, step):
        te = np.arange(t0, min(t0 + step, n))
        ks = {v: kern(v, G, O, t0, te, cfg.get('ocsel')) for v in vw}
        wsum = sum(vw.values())
        Kc = sum(vw[v] * ks[v][0] for v in vw) / wsum; kq = sum(vw[v] * ks[v][1] for v in vw) / wsum
        if cfg.get('pw', 1.0) != 1.0:                      # spectral reshaping K -> U L^pw U' (flattens / sharpens the spectrum)
            pw = cfg['pw']; ev, U = np.linalg.eigh(Kc); keep = ev > 1e-8 * ev.max(); ev, U = ev[keep], U[:, keep]
            kq = (kq @ U) * ev ** (pw - 1.0) @ U.T; Kc = (U * ev ** pw) @ U.T
            sc_ = np.trace(Kc) / t0; Kc, kq = Kc / sc_, kq / sc_
        if cfg.get('labels') == 'true':
            q = np.eye(3)[y[:t0]] + 1e-3; q = q / q.sum(0) * (t0 / 3)
        else:
            q = np.exp(gamma * lp[:t0]); q /= q.sum(1, keepdims=True); q = bsinkhorn(q, cfg.get('bl', 0))
            if beta > 0:
                Hm = Kc @ np.linalg.inv(Kc + lam * np.eye(t0)); h = np.diag(Hm)[:, None]
                for _ in range(iters):
                    T = q - 1 / 3; s = (Hm @ T - h * T) / (1 - h)
                    lr = gamma * lp[:t0] + beta * s
                    q = np.exp(lr - lr.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); q = sinkhorn(q)
        if cfg.get('co'):                               # cross-view step: relabel the past with the LOO prediction of ANOTHER view's head
            cw = cfg['co']; kc2 = sum(cw[v] * kern(v, G, O, t0, te[:1])[0] for v in cw) / sum(cw.values())
            for _ in range(cfg.get('co_rounds', 1)):
                Hm = kc2 @ np.linalg.inv(kc2 + cfg.get('co_lam', lam) * np.eye(t0)); h = np.diag(Hm)[:, None]
                T = q - 1 / 3; s = (Hm @ T - h * T) / (1 - h)
                lr = cfg.get('co_gamma', gamma) * lp[:t0] + cfg.get('co_beta', 3.0) * s
                q = np.exp(lr - lr.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); q = bsinkhorn(q, cfg.get('bl', 0))
        A = np.linalg.solve(Kc + lam * np.eye(t0), q - q.mean(0))
        sc = kq @ A
        e = np.exp(beta_h * (sc - sc.max(1, keepdims=True))); H[te, :3] = e / e.sum(1, keepdims=True)
        if cfg.get('r2'):                                # label-free trust statistic: out-of-sample (LOO) R^2 of the head on its own soft targets
            Hm = Kc @ np.linalg.inv(Kc + lam * np.eye(t0)); h = np.diag(Hm)[:, None]; T = q - q.mean(0)
            s = (Hm @ T - h * T) / (1 - h); H[te, 3] = 1 - ((s - T) ** 2).sum() / (T ** 2).sum()
    return H

def fold_head(k, cfg):
    d = base(k); H = np.full((len(d['y']), 3), 1 / 3)
    for idx, G, O in data(k):
        H[idx] = stream_head(G, O, d['P_AB'][idx], cfg, y=d['y'][idx] if cfg.get('labels') == 'true' else None)
    return H

def evaluate(cfg, alphas=(0.25, 0.5, 1.0), folds=FOLDS):
    Hs = {k: fold_head(k, cfg) for k in folds}
    return {al: per_fold({k: mix(k, Hs[k], al) for k in folds}) for al in alphas}, Hs

def show(tag, r, ref):
    REF = proxies_from_per(ref)
    for al, per in r.items():
        print('%-58s a=%-4s easy %+5.2f all %+5.2f SCH %+5.2f PK %+5.2f |' % ((tag, al) + tuple(proxies_from_per(per) - REF)), ' '.join('%+.0f' % (per[k] - ref[k]) for k in S3), flush=True)

if __name__ == '__main__':
    ref = ref_per()
    print('ORACLE (true labels of earlier windows) ceilings per view mix:')
    for vw in ({'tsg': 1}, {'oc': 1}, {'le': 1}, {'erp': 1}, {'le': 1, 'tsg': 1, 'erp': 1}, {'tsg': 1, 'oc': 1}, {'le': 1, 'tsg': 1, 'erp': 1, 'oc': 1}):
        for lam in (0.3, 1.0):
            r, _ = evaluate(dict(labels='true', vw=vw, lam=lam), (0.5, 1.0)); show('TRUE ' + str(vw) + f' lam={lam}', r, ref)
    print('label-free soft-label heads:')
    for vw in ({'tsg': 1}, {'oc': 1}, {'tsg': 1, 'oc': 1}, {'tsg': 1, 'oc': 0.3}):
        for lam in (0.3, 1.0):
            for gamma in (2.0, 4.0):
                r, _ = evaluate(dict(vw=vw, lam=lam, gamma=gamma), (0.5, 1.0)); show('SOFT ' + str(vw) + f' lam={lam} g={gamma}', r, ref)
