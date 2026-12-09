"""Head registry with on-disk cache: get(kind, cfg) -> {fold: H (n,3)}.
kinds: 'krr' (track2.insession_v2.stream_head: soft-label / LOO-EM kernel ridge on view mixes),
       'gmm' (below: package-anchored, balanced, shared-covariance Gaussian mixture in a small PCA space of one view).
All causal and label-free (unless cfg['labels']=='true': ORACLE)."""
import numpy as np, json, hashlib, os
from track2.insession_lib import *
from track2 import insession_v2 as v2
HC = C + '/heads'; os.makedirs(HC, exist_ok=True)

def gmm_stream(G, O, P, cfg, y=None):
    """view 'oc' (features) or a classical view (Gram -> kernel PCA). Refit every `step` windows on the past:
    z-score (oc) -> PCA m dims on the past -> EM: r ∝ p_pkg^gamma N(z; mu_c, S) with Sinkhorn balance, shared shrunk covariance.
    H(test) = softmax(tau * log-likelihood), i.e. the mixture's evidence without the package prior."""
    n = len(P); H = np.full((n, 3), 1 / 3); lp = np.log(np.maximum(P, 1e-6))
    view, m, gamma = cfg.get('view', 'oc'), cfg.get('m', 5), cfg.get('gamma', 1.0)
    step, min_n, iters, shrink, tau = cfg.get('step', 3), cfg.get('min_n', 30), cfg.get('iters', 25), cfg.get('shrink', 0.1), cfg.get('tau', 1.0)
    for t0 in range(min_n, n, step):
        te = np.arange(t0, min(t0 + step, n))
        Kc, kq = v2.kern(view, G, O, t0, te)
        w, U = np.linalg.eigh(Kc); w = np.maximum(w[::-1][:m], 1e-9); U = U[:, ::-1][:, :m]
        Z = U * np.sqrt(t0)                               # past scores, unit variance per PC (whitened)
        if cfg.get('scale', 'white') == 'var':
            Z = Z * np.sqrt(w / w[0])
        Zt = kq @ U / w * np.sqrt(t0) * (np.sqrt(w / w[0]) if cfg.get('scale', 'white') == 'var' else 1.0)
        if cfg.get('labels') == 'true':
            r = np.eye(3)[y[:t0]] + 1e-3; r /= r.sum(1, keepdims=True); it = 1
        else:
            r = np.exp(cfg.get('T0', 2.0) * lp[:t0]); r /= r.sum(1, keepdims=True); r = v2.sinkhorn(r); it = iters
        for _ in range(it):
            mu = (r.T @ Z) / r.sum(0)[:, None]
            S = sum((Z - mu[c]).T @ ((Z - mu[c]) * r[:, c:c + 1]) for c in range(3)) / t0
            S = (1 - shrink) * S + shrink * np.eye(m) * np.trace(S) / m
            Si = np.linalg.inv(S)
            if cfg.get('labels') == 'true': break
            ll = np.stack([-0.5 * np.einsum('ij,jk,ik->i', Z - mu[c], Si, Z - mu[c]) for c in range(3)], 1)
            lr = ll + gamma * lp[:t0]
            r = np.exp(lr - lr.max(1, keepdims=True)); r /= r.sum(1, keepdims=True); r = v2.sinkhorn(r)
        llt = np.stack([-0.5 * np.einsum('ij,jk,ik->i', Zt - mu[c], Si, Zt - mu[c]) for c in range(3)], 1) * tau
        e = np.exp(llt - llt.max(1, keepdims=True)); H[te] = e / e.sum(1, keepdims=True)
    return H

def _compute(kind, cfg):
    out = {}
    src = None
    if cfg.get('src'):                                   # second pass: soft labels from an earlier causal mixed output instead of the package
        sc = cfg['src']; Hs = get(sc['kind'], sc['cfg'])
        g = [ramp()] if sc.get('ramp') else None
        src = {k: mixn(k, [Hs], [sc['alpha']], g) for k in FOLDS}
    for k in FOLDS:
        d = base(k); H = np.full((len(d['y']), 4 if cfg.get('r2') else 3), 1 / 3)
        P = d['P_AB'] if src is None else src[k]
        for idx, G, O in v2.data(k):
            yy = d['y'][idx] if cfg.get('labels') == 'true' else None
            H[idx] = (v2.stream_head if kind == 'krr' else gmm_stream)(G, O, P[idx], cfg, y=yy)
        out[k] = H
    return out

_ramp = {}
def ramp(t_full=90.0):
    if t_full not in _ramp:
        _ramp[t_full] = {k: np.concatenate([np.minimum(1.0, np.arange(len(i)) / t_full) for i in streams(k)]) for k in FOLDS}
    return _ramp[t_full]

def get(kind, cfg):
    key = hashlib.md5((kind + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:16]
    fp = f'{HC}/{key}.npz'
    if os.path.exists(fp):
        z = np.load(fp); return {k: z[k] for k in FOLDS}
    out = _compute(kind, cfg); np.savez(fp, **out)
    return out

def mixn(k, heads, alphas, gate=None):
    """balance(p_pkg * prod_j H_j^(alpha_j * gate_j)); gate_j: None or per-window array."""
    d = base(k); lp = np.log(d['p_AB'])
    for j, (H, a) in enumerate(zip(heads, alphas)):
        g = 1.0 if gate is None or gate[j] is None else gate[j][k][:, None]
        lp = lp + a * g * np.log(np.maximum(H[k][:, :3], 1e-9))
    p = np.exp(lp - lp.max(1, keepdims=True))
    return balance(p / p.sum(1, keepdims=True), d['seg'], float(d['bal_step']))

def score(heads, alphas, gate=None):
    return per_fold({k: mixn(k, heads, alphas, gate) for k in FOLDS})

def line(tag, per, ref):
    REF = proxies_from_per(ref)
    print('%-64s easy %+5.2f all %+5.2f SCH %+5.2f PK %+5.2f |' % ((tag,) + tuple(proxies_from_per(per) - REF)), ' '.join('%+.0f' % (per[k] - ref[k]) for k in S3), flush=True)

if __name__ == '__main__':
    ref = ref_per()
    tsg = get('krr', dict(vw={'tsg': 1}, lam=0.3, gamma=4.0))
    line('tsg soft KRR a=0.5', score([tsg], [0.5]), ref)
    print('ORACLE: GMM class means from TRUE labels (oc PCA space)')
    for m in (3, 5, 10):
        Ht = get('gmm', dict(view='oc', m=m, labels='true'))
        for a in (0.5, 1.0): line(f'TRUE gmm oc m={m} a={a}', score([Ht], [a]), ref)
    print('label-free anchored GMM, oc PCA space')
    for m in (3, 5, 8):
        for gamma in (0.5, 1.0, 2.0):
            Hg = get('gmm', dict(view='oc', m=m, gamma=gamma))
            line(f'gmm oc m={m} g={gamma} alone a=0.5', score([Hg], [0.5]), ref)
            line(f'   + tsg(0.5) gmm a=0.5', score([tsg, Hg], [0.5, 0.5]), ref)
