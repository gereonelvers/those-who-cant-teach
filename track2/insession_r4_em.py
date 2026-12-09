"""Round 4, Stage 2 engine (LABEL-FREE, causal, all folds): co-taught in-session heads with RETROSPECTIVE relabelling.

Shipped scheme (v18/v19, track2/insession_stream5_var.Heads; reproduced here with retro=False): the refined teacher of window s,
T2_j(s) = T(s) x prod_{i != j} H1_i(s)^(a_i r_s), is computed once, at time s, from predictions made with only s windows of data.
Retrospective scheme (retro=True): at every window t ALL past windows are relabelled with the heads' LEAVE-ONE-OUT predictions
at time t (each past window predicted from the other t-1 windows):
    round 1:  q1   = Sinkhorn(T_past^gamma)                         -> per view j: LOO_j (t x 3), same factorisation
    round r:  T^r_j(s) = T(s) x prod_{i != j} exp(c a_i r_t tw_i LOO^{r-1}_i(s))   ->  q^r_j = Sinkhorn((T^r_j)^gamma)  -> LOO^r_j ...
    output:   balance(p_pkg(t) x prod_j H^R_j(t)^(a_j r_t (1 - sh_j g_t)))
T = gated teacher ((1-g) tri3 + g package, g = clipped running mean of the shipped recognition gate), tw_i = 1 for O/D, (1-g) for strangers-only heads.
Optional final LOO-stacking of the exponents against the refined labels (stack=True)."""
import numpy as np, sys
from track2.insession_r4_lib import *
from track2.insession_r4_lib import _cen, _sink, _lsm

def _targets(P, gamma):
    q = np.maximum(P, 1e-6) ** gamma; q /= q.sum(1, keepdims=True); q = _sink(q); return q - q.mean(0)

def em_stream(G, lpk, Tt, g, specs, rounds=2, retro=True, c=1.0, gamma=4.0, beta=3.0, min_n=12, T=90.0, step=1, stack=False, rho=10.0, fit_from=36, co=True, Pbal=None):
    """one stream. G: list of Gram matrices (n x n) per spec; lpk: log p_pkg (n,3); Tt: teacher (n,3); g: gate (n,). Returns log of the un-balanced output."""
    n = len(lpk); J = len(specs); a = np.array([s['a'] for s in specs]); sh = np.array([s.get('sh', 0.75) for s in specs])
    out = lpk.copy(); H1c = np.zeros((n, J, 3)) + np.log(1 / 3); T2c = [Tt.copy() for _ in specs]      # causal (non-retro) refined teachers
    for t0 in range(min_n, n, step):
        te = np.arange(t0, min(t0 + step, n)); r = min(1.0, t0 / T) if T else 1.0; tw = np.where(sh < 1.0, 1.0, 1.0 - g[t0])
        K = []; q1 = _targets(Tt[:t0], gamma)
        for j, s in enumerate(specs):
            Kc, kq = _cen(G[j], t0, te)
            if s.get('defl', 0) or s.get('pw', 1.0) != 1.0:      # label-free kernel reshaping: drop the top `defl` principal directions of the past and / or flatten the spectrum
                ev, U = np.linalg.eigh(Kc); keep = ev > 1e-8 * ev.max(); ev, U = ev[keep][::-1], U[:, keep][:, ::-1]; kd = min(s.get('defl', 0), len(ev) - 3); ev, U = ev[kd:], U[:, kd:]; pw = s.get('pw', 1.0)
                kq = (kq @ U) * ev ** (pw - 1.0) @ U.T; Kc = (U * ev ** pw) @ U.T; sc = np.trace(Kc) / t0; Kc, kq = Kc / sc, kq / sc
            Mi = np.linalg.inv(Kc + s['lam'] * np.eye(t0)); K.append((kq, Mi, 1.0 - s['lam'] * np.diag(Mi)))
        def fit(j, Tq):
            kq, Mi, h = K[j]; A = Mi @ Tq; return _lsm(kq @ A, beta), _lsm(Tq - specs[j]['lam'] * A / np.maximum(1.0 - h, 1e-6)[:, None], beta)
        cur = [fit(j, q1) for j in range(J)]                                   # (test log H, LOO log H) per view
        for j in range(J): H1c[te, j] = cur[j][0]
        if not retro:
            for i_ in te:        # causal refined teacher of the new window(s), from the round-1 predictions made now
                L1 = a * min(1.0, i_ / T) * np.where(sh < 1.0, 1.0, 1.0 - g[i_]); tot = (L1[:, None] * H1c[i_]).sum(0)
                for j in range(J):
                    lp = np.log(Tt[i_]) + tot - L1[j] * H1c[i_, j]; e = np.exp(lp - lp.max()); T2c[j][i_] = e / e.sum()
            cur = [fit(j, _targets(T2c[j][:t0], gamma)) for j in range(J)]
            # note: the shipped Heads class uses T2 of windows < t0 only, as here
        else:
            for _ in range(rounds - 1):
                LOO = np.stack([cur[j][1] for j in range(J)], 1); wgt = c * a * r * tw; tot = np.einsum('j,sjc->sc', wgt, LOO); new = []
                for j in range(J):
                    lp = np.log(Tt[:t0]) + (tot - wgt[j] * LOO[:, j] if co else tot); P = np.exp(lp - lp.max(1, keepdims=True)); new.append(fit(j, _targets(P / P.sum(1, keepdims=True), gamma)))
                cur = new
        e = a * r * (1.0 - sh * g[te][:, None])                               # (len(te), J)
        if stack and retro and t0 >= fit_from:
            LOO = np.stack([cur[j][1] for j in range(J)], 1); tot = np.einsum('j,sjc->sc', c * a * r * tw, LOO)
            lp = np.log(Tt[:t0]) + tot; P = np.exp(lp - lp.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); q = np.maximum(P, 1e-6) ** gamma; q /= q.sum(1, keepdims=True)
            w = fit_w(np.concatenate([Pbal[:t0, None], LOO], 1), q, np.concatenate([[1.0], a * r]), rho)
            e = (w[1:] / max(w[0], 0.5))[None] * (1.0 - sh * g[te][:, None])
        out[te] = lpk[te] + np.einsum('tj,jtc->tc', e, np.stack([cur[j][0] for j in range(J)]))
    return out

def em_fold(k, specs, tname='gated:cum', **kw):
    d = base(k); Tt = teacher(k, tname) if isinstance(tname, str) else tname[k]; gm = gate(k, 'cum') if (isinstance(tname, str) and tname.startswith('gated')) or not isinstance(tname, str) else np.zeros(len(d['y']))
    if kw.pop('no_gate', False): gm = np.zeros(len(d['y']))
    lpk = np.log(d['p_AB']); lp = np.empty_like(lpk); Pb = np.log(nrm(d['P_AB']))
    for idx in streams(k):
        G = [gram(k, s['view'])[np.ix_(idx, idx)] for s in specs]; lp[idx] = em_stream(G, lpk[idx], Tt[idx], gm[idx], specs, Pbal=Pb[idx], **kw)
    p = np.exp(lp - lp.max(1, keepdims=True)); return balance(p / p.sum(1, keepdims=True), d['seg'], float(d['bal_step']))

def _job(a):
    k, specs, kw = a; return k, em_fold(k, specs, **kw)

def run_all(tag, specs, pool=None, folds=FOLDS, quiet=False, **kw):
    jobs = [(k, specs, kw) for k in folds]; outs = dict(pool.map(_job, jobs) if pool is not None else map(_job, jobs))
    ref = ref_per(); per = {k: fold_score(k, outs[k]) for k in folds}; dl = np.array([per[k] - ref[k] for k in S3]) if all(k in per for k in S3) else None
    res = dict(per={k: round(per[k] - ref[k], 2) for k in folds})
    if dl is not None: res.update(allLOSO=float(dl.mean()), easy=float(dl[[0, 1, 5, 6, 7, 8]].mean()))
    if 'SCH' in per: res.update(SCH=per['SCH'] - ref['SCH'], PK=(per['S1k2'] - ref['S1k2'] + per['S1k3'] - ref['S1k3']) / 2)
    if not quiet:
        print('%-64s easy %+5.2f all %+5.2f%s | %s' % (tag, res.get('easy', np.nan), res.get('allLOSO', np.nan), (' SCH %+5.2f PK %+5.2f' % (res['SCH'], res['PK'])) if 'SCH' in res else '', ' '.join('%+3.0f' % v for v in dl)), flush=True)
    return res, outs

V18 = [dict(view='tsgO', lam=0.1, a=1.0, sh=0.75), dict(view='tsgD', lam=0.3, a=0.3, sh=0.75)]
V19 = [dict(view='tsgO', lam=0.1, a=0.75, sh=0.75), dict(view='tsgD', lam=0.3, a=0.3, sh=0.75), dict(view='x:aug-g|O', lam=0.3, a=0.3, sh=1.0), dict(view='erp', lam=1.0, a=0.15, sh=1.0)]

if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(6) as pool:
        run_all('v18 causal co-teaching (shipped: expect +7.16/+6.51/+0.28/+0.62 r3)', V18, pool, retro=False)
        run_all('v19 causal co-teaching (shipped: +7.95 / +6.78 / -0.25 / +1.00)', V19, pool, retro=False)
        for rounds in (2, 3, 4):
            for c in (1.0, 0.5):
                run_all(f'v19 RETRO rounds {rounds}, c {c}', V19, pool, retro=True, rounds=rounds, c=c)
        run_all('v18 RETRO rounds 2', V18, pool, retro=True, rounds=2); run_all('v18 RETRO rounds 3', V18, pool, retro=True, rounds=3)
