"""Run-identity study: the round-11 engine (track2/insession_r11_engine.py, copied) with the places where the recording state or the run
identity enters opened up, so that a learned run-identity embedding (or the TRUE run, as a bound) can be plugged into each of them separately.
With the new options at their defaults it is the round-11 engine (checked: `python -m track2.runid_run check`).

New options (all default None = unchanged):
  nb        {key: mode} with keys 't' (teacher balance at arrival AND the retrospective re-balancing of the teacher targets), 'p' (package
            balance), 'm' (final output balance).  mode = the windows whose outputs form the local class mean a window is divided by:
              ('knn', view, K)      the K nearest earlier windows in `view` (the v24 rule is ('knn', 'S', 10))
              ('kern', view, h)     ALL earlier windows, weighted exp(-d2 / h)  (d2 = squared distance in `view`): kernel-weighted local mean
              ('run',) | ('task',) | ('ctx',)   ORACLE: the earlier windows of the true run / task / interface
              ('km', view, k)       the earlier windows of the same label-free cluster (kernel k-means on the delivered windows, k clusters)
              ('kmw', view, k, r)   the same with k-means in the whitened top-r principal coordinates of the delivered windows (`clusters_w`)
  centre    additionally ('kern', h, k0): local centring of the head views with kernel weights in `cview` (soft run assignment);
            ('kmw', k0, k, r): groups = `clusters_w` clusters in `cview`
  pcv       view whose principal components are partialled out of the head views (default: cview)
  det       view that replaces the state vector in the order detector (its squared distances divided by inp['n' + view])
  partial2  (r, alpha, views, view): a share alpha of the regression of further head `views` on the top r principal components of `view`
            is removed (alpha 1 = the partialling of the x views; a label-free, shrunk stand-in for run-wise centring of the covariance views)
The Gram matrix of the embedding is put into inp['G'] by the caller (track2/runid_run.py: view 'R'; mixed views 'SR...')."""
import numpy as np
K0 = 3.0
V22 = {'O': (0.1, 0.75), 'D': (0.3, 0.3), 'A': (0.3, 0.3), 'E': (1.0, 0.15)}
X24 = {'osc': (0.3, 0.3), 'sh': (0.3, 0.15), 'slow': (0.3, 0.15)}
DEF = dict(spec=V22, groups=[X24], cascade=False, teachers=['t3'], tw=None, xteach='swapT', retro=True, nogate=False, gamma=4.0, xgamma=4.0, beta=3.0, min_n=12, t_full=90.0,
           xramp=None, z0=2.0, z1=4.0, bal_step=0.05, K=10, pw=1.0, gate_lo=0.3, gate_width=0.4, xsh=1.0, nbview='S', xpk=0.0, cpk=0.0, centre=None, cviews=None, cview='S', partial=None, pviews=None, defl=0, tpart=None, tgated=True, tkeep=False, opart=None, ogated=True, back=0.0, back_x=False, spk=0.0, sxk=0.0, back_only=None, back_iters=1, back_g=False, nb=None, pcv=None, det=None, partial2=None)

def _targets(P, gamma):
    q = np.maximum(P, 1e-6) ** gamma; q /= q.sum(1, keepdims=True); n = len(q)
    for _ in range(8): q = q / q.sum(0, keepdims=True) * (n / 3); q = q / q.sum(1, keepdims=True)
    return q - q.mean(0)

def _lsm(s, beta):
    z = beta * s; z = z - z.max(-1, keepdims=True); return z - np.log(np.exp(z).sum(-1, keepdims=True))

def _nrm(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def clusters_w(G, t, k=9, r=8, iters=8, state=None):
    """label-free run proxy: k-means (k clusters, warm-started with the previous step's labels) on the delivered windows 0..t in the WHITENED top-r
    principal coordinates of their Gram matrix (recomputed at every step).  Fewer than 4 k windows: one cluster.  Returns labels (t + 1,)."""
    st = state if state is not None else {}; n = t + 1
    if n < 4 * k: st['lab'] = np.zeros(n, int); return st['lab']
    Gt = G[:n, :n]; m0 = Gt.mean(0); ev, U = np.linalg.eigh(Gt - m0 - m0[:, None] + Gt.mean()); P = U[:, -r:] * np.sqrt(n); lab = st.get('lab')
    if lab is None or len(lab) != n - 1 or lab.max() == 0:          # first clustering: farthest-point start (deterministic)
        cen = [P[0]]
        for _ in range(k - 1): cen.append(P[np.argmax(np.min([((P - c_) ** 2).sum(1) for c_ in cen], 0))])
        lab = np.argmin([((P - c_) ** 2).sum(1) for c_ in cen], 0)
    else:
        cen = np.array([P[:n - 1][lab == j].mean(0) if (lab == j).any() else P[n - 1] for j in range(k)]); lab = np.append(lab, np.argmin(((cen - P[n - 1]) ** 2).sum(1)))
    for _ in range(iters):
        cen = np.array([P[lab == j].mean(0) if (lab == j).any() else P[np.argmax(((P - P.mean(0)) ** 2).sum(1))] for j in range(k)]); new = np.argmin(((P[:, None] - cen[None]) ** 2).sum(-1), 1)
        if (new == lab).all(): break
        lab = new
    st['lab'] = lab; return lab

def engine(inp, **kw):
    c = dict(DEF, **kw); G, p = inp['G'], inp['p']; n = len(p); GS, GD = G['S'], G['D']; ssd, ddd = np.diag(GS).copy(), np.diag(GD).copy(); nS, nD = inp['nS'], inp['nD']
    spec, groups = c['spec'], [g_ for g_ in c['groups'] if g_]; V = list(spec); K = c['K']; beta, gamma, min_n = c['beta'], c['gamma'], c['min_n']
    views = V + [x for g_ in groups for x in g_]; lam = {**{v: spec[v][0] for v in V}, **{x: g_[x][0] for g_ in groups for x in g_}}
    TN = list(c['teachers']); tw = np.asarray(c['tw'] if c['tw'] is not None else np.ones(len(TN)), float); tw = tw / tw.sum()
    gate = None if c['nogate'] else inp.get('gate'); Sd, m, w = 0.0, 0, 0.0; gsum = 0.0; g = 0.0; qt = {}
    sh = {v: (0.75 if v in ('O', 'D') else 1.0) for v in V}; off = {v: sh[v] >= 1.0 for v in V}
    raw_p = np.zeros((n, 3)); PB = np.zeros((n, 3)); Gt = np.zeros(n); mixed = np.zeros((n, 3)); out = np.zeros((n, 3)); W = np.zeros(n)
    GN = G[c['nbview']]; snd = np.diag(GN).copy(); Dfull = snd[:, None] + snd[None] - 2.0 * GN
    oh = np.full((n, 3), 1e-3); oh[np.arange(n), inp['y']] = 1.0; oh /= oh.sum(1, keepdims=True)
    TS = {}
    for k in TN:
        if k != 'oracle':
            traw = np.asarray(inp['teachers'][k], float)
            TS[k] = dict(raw=traw / traw.sum(1, keepdims=True), T=np.zeros((n, 3)), O1={v: np.zeros((n, 3)) for v in V})
        else: TS[k] = dict(raw=None, T=oh, O1={v: np.zeros((n, 3)) for v in V})
    diag = dict(w=W, teach_acc={k: [] for k in TN}, xteach_acc=[]); kms = {}

    def bal(P, hist, nb, key, t):
        if isinstance(nb, tuple): q = (K0 / 3 + P + (nb[1] @ hist[:t] if t else 0.0)) / (K0 + 1 + nb[1].sum())          # weights over all earlier windows
        else: q = (K0 / 3 + P + (hist[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb))
        a = qt.get(key, np.full(3, 1 / 3)); a = a + max(1.0 / (3.0 + t + 1), c['bal_step']) * (P - a); qt[key] = a
        q = w * a + (1 - w) * q; r = P / np.maximum(q, 1e-6); return r / r.sum()

    NB = {k_: tuple(v_) for k_, v_ in (c['nb'] or {}).items()}; DC = {}; kmn = {}; WC = {}
    def d2(view):
        if view not in DC: g_ = G[view]; dg_ = np.diag(g_); DC[view] = np.maximum(dg_[:, None] + dg_[None] - 2.0 * g_, 0.0)
        return DC[view]
    def wmat(mode, t):
        """(t + 1, t + 1) weights among the delivered windows 0..t, zero diagonal (row t = the current window's weights on the earlier ones)."""
        kind = mode[0]
        if (mode, t) in WC: return WC[(mode, t)]
        WC.clear(); WC[(mode, t)] = W_ = _wmat(mode, t); return W_
    def _wmat(mode, t):
        kind = mode[0]
        if kind == 'knn':
            D_ = d2(mode[1])[:t + 1, :t + 1].copy(); np.fill_diagonal(D_, np.inf); k_ = min(mode[2], t); W_ = np.zeros((t + 1, t + 1))
            if t > k_: W_[np.arange(t + 1)[:, None], np.argpartition(D_, k_ - 1, axis=1)[:, :k_]] = 1.0
            else: W_[:] = 1.0; np.fill_diagonal(W_, 0.0)
            return W_
        if kind == 'kern': W_ = np.exp(-d2(mode[1])[:t + 1, :t + 1] / mode[2])
        elif kind == 'km':
            from track2.insession_r10_calib import state_clusters
            lab = state_clusters(G[mode[1]], t, mode[2], state=kmn.setdefault(mode, {})); W_ = (lab[:, None] == lab[None]).astype(float)
        elif kind == 'kmw': lab = clusters_w(G[mode[1]], t, mode[2], mode[3], state=kmn.setdefault(mode, {})); W_ = (lab[:, None] == lab[None]).astype(float)
        else: lab = inp[kind][:t + 1]; W_ = (lab[:, None] == lab[None]).astype(float)
        np.fill_diagonal(W_, 0.0); return W_
    def wrow(mode, t):
        """weights of the current window t on the earlier windows 0..t-1 (causal: only the earlier windows enter)."""
        kind = mode[0]
        if kind == 'knn':
            k_ = mode[2]; return np.arange(t) if t <= k_ else np.argpartition(d2(mode[1])[t, :t], k_ - 1)[:k_]
        if kind == 'kern': return ('w', np.exp(-d2(mode[1])[t, :t] / mode[2]))
        if kind in ('km', 'kmw'): return ('w', wmat(mode, t)[t, :t])
        lab = inp[kind]; return ('w', (lab[:t] == lab[t]).astype(float))

    for t in range(n):
        if t >= 3:
            D = ((ssd[:t] + ssd[t] - 2.0 * GS[:t, t]) / nS if not c['det'] else d2(c['det'])[t, :t] / inp['n' + c['det']]) + (ddd[:t] + ddd[t] - 2.0 * GD[:t, t]) / nD
            Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); m += 1; w = float(np.clip((Sd / np.sqrt(m / 12.0) - c['z0']) / (c['z1'] - c['z0']), 0, 1))
        W[t] = w; nb = np.arange(t) if t <= K else np.argpartition(snd[:t] - 2.0 * GN[:t, t], K - 1)[:K]
        nbk = {k_: (wrow(NB[k_], t) if k_ in NB else nb) for k_ in 'tpm'}
        Pb = bal(p[t], raw_p, nbk['p'], 'p', t)
        if gate is not None: gsum += gate[t]; g = float(np.clip((gsum / (t + 1) - c['gate_lo']) / c['gate_width'], 0, 1))
        PB[t] = Pb; Gt[t] = g; r = min(1.0, t / c['t_full']); rx = min(1.0, t / c['xramp']) if c['xramp'] else r; act = t >= min_n; lp = np.log(p[t]) * c['pw']
        if act:
            fits = {}; Cm = None
            if c['centre']:
                # LOCAL CENTRING of the head views, recomputed at every step.  Earlier windows (the fit set): each minus the mean over its group
                # among the earlier windows (itself included).  Current window: minus the mean over ITS group among the earlier windows (it is not
                # part of any mean, so its kernel values with its own group carry no self term).  Means shrunk to the overall mean by k0 pseudo-windows.
                kind = c['centre'][0]
                if kind == 'kern':                         # kernel weights in the centring view: soft run assignment
                    Dk = d2(c['cview']); A = np.exp(-Dk[:t, :t] / c['centre'][1]); at = np.exp(-Dk[t, :t] / c['centre'][1]); k0c = c['centre'][2]
                elif kind in ('run', 'task', 'ctx', 'km', 'kmw'):  # true run / task / interface context (ORACLE diagnostic), or 'km' / 'kmw': label-free clusters
                    if kind == 'km':
                        from track2.insession_r10_calib import state_clusters
                        lab = state_clusters(G[c['cview']], t, c['centre'][2], state=kms)
                    elif kind == 'kmw': lab = clusters_w(G[c['cview']], t, c['centre'][2], c['centre'][3], state=kms)
                    else: lab = inp[kind]
                    A = (lab[:t, None] == lab[None, :t]).astype(float); at = (lab[:t] == lab[t]).astype(float); k0c = c['centre'][1]
                else:                                      # 'knn': K nearest earlier windows in the state space (label-free)
                    Kc_, k0c = c['centre'][1], c['centre'][2]; GV = G[c['cview']]; dv = np.diag(GV)[:t]; Dm_ = dv[:, None] + dv[None] - 2.0 * GV[:t, :t]; np.fill_diagonal(Dm_, -np.inf)
                    kk = min(Kc_ + 1, t); ix = np.argpartition(Dm_, kk - 1, axis=1)[:, :kk]; A = np.zeros((t, t)); A[np.arange(t)[:, None], ix] = 1.0
                    dt_ = dv - 2.0 * GV[:t, t]; k2 = min(Kc_, t); at = np.zeros(t); at[np.argpartition(dt_, k2 - 1)[:k2]] = 1.0
                A = (A + k0c / t) / (A.sum(1, keepdims=True) + k0c); at = (at + k0c / t) / max(at.sum() + k0c, 1e-9) if at.sum() + k0c > 0 else np.full(t, 1.0 / t); Cm = np.eye(t) - A
            Hp = None
            if c['partial']:
                Gs_ = G[c['pcv'] or c['cview']]; Sp = Gs_[:t, :t]; s0, sm = Sp.mean(0), Sp.mean(); Sc_ = Sp - s0 - s0[:, None] + sm; ks = Gs_[:t, t] - s0 - Gs_[:t, t].mean() + sm
                if c['partial'][0] == 'pc':
                    ev, U = np.linalg.eigh(Sc_); r_ = min(c['partial'][1], t - 1); Ur = U[:, -r_:]; Hp = Ur @ Ur.T; hp = Ur @ ((Ur.T @ ks) / np.maximum(ev[-r_:], 1e-12))
                else:
                    Ri = np.linalg.inv(Sc_ + c['partial'][1] * np.trace(Sc_) / t * np.eye(t)); Hp = Sc_ @ Ri; hp = Ri @ ks
            Hp2 = None
            if c['partial2']:              # second, PARTIAL removal: a share alpha of the regression on the top r components of a view, for further head views
                r2_, al2, pv2, vw2 = c['partial2']; Gs_ = G[vw2]; Sp = Gs_[:t, :t]; s0, sm = Sp.mean(0), Sp.mean(); ev, U = np.linalg.eigh(Sp - s0 - s0[:, None] + sm); ks = Gs_[:t, t] - s0 - Gs_[:t, t].mean() + sm
                r_ = min(r2_, t - 1); Ur = U[:, -r_:]; Hp2 = Ur @ Ur.T; hp2 = Ur @ ((Ur.T @ ks) / np.maximum(ev[-r_:], 1e-12))
            for v in views:
                Gv = G[v]
                if Cm is not None and (c['cviews'] is None or v in c['cviews']):
                    Gtr = Gv[:t, :t]; gt_ = Gv[:t, t]; G2 = np.empty((t + 1, t + 1)); G2[:t, :t] = Cm @ Gtr @ Cm.T; cr = Cm @ (gt_ - Gtr @ at); G2[:t, t] = cr; G2[t, :t] = cr; G2[t, t] = Gv[t, t] - 2 * at @ gt_ + at @ Gtr @ at; Gv = G2
                Gp = Gv[:t, :t]; gk = Gv[:t, t]; m0, mm = Gp.mean(0), Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; kq = gk - m0 - gk.mean() + mm
                if Hp is not None and (c['pviews'] is None or v in c['pviews']):
                    # PARTIALLING-OUT of the state: the view's component that is predictable from the state vector (across the earlier windows) is removed
                    R_ = np.eye(t) - Hp; kq = R_ @ (kq - Kc @ hp); Kc = R_ @ Kc @ R_.T
                if Hp2 is not None and v in pv2:
                    R_ = np.eye(t) - al2 * Hp2; kq = R_ @ (kq - al2 * (Kc @ hp2)); Kc = R_ @ Kc @ R_.T
                if c['defl']:            # drop the top principal directions of the view among the earlier windows
                    ev, U = np.linalg.eigh(Kc); Ud = U[:, -c['defl']:]; kq = kq - Ud @ (Ud.T @ kq); Kc = Kc - (Ud * ev[-c['defl']:]) @ Ud.T
                sc = np.trace(Kc) / t
                if not sc > 1e-12: fits[v] = None; continue
                Mi = np.linalg.inv(Kc / sc + lam[v] * np.eye(t)); fits[v] = (kq / sc, Mi, np.maximum(np.diag(Mi), 1e-9))
            def fit(v, Q, want_loo=False):
                if fits[v] is None: u = np.full(3, np.log(1 / 3)); return u, (np.tile(u, (t, 1)) if want_loo else None)
                kq, Mi, dg = fits[v]; A = Mi @ Q; return _lsm(kq @ A, beta), (_lsm(Q - A / dg[:, None], beta) if want_loo else None)
            if c['tpart'] or c['opart']:
                Gs_ = G[c['cview']]; Sf = Gs_[:t + 1, :t + 1]; f0, fm = Sf.mean(0), Sf.mean(); evf, Uf = np.linalg.eigh(Sf - f0 - f0[:, None] + fm)     # state kernel of the delivered windows 0..t
            if c['retro'] and w < 1.0 and t:
                Dm = Dfull[:t + 1, :t + 1].copy(); np.fill_diagonal(Dm, np.inf); k_ = min(K, t)
                idx = np.argpartition(Dm, k_ - 1, axis=1)[:, :k_] if t > k_ else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
        for ti, k in enumerate(TN):
            S_ = TS[k]
            if k == 'oracle': Tp = oh[:t]
            else:
                Tt = bal(S_['raw'][t], S_['raw'], nbk['t'], 't' + k, t); Tt = (1 - g) * Tt + g * Pb; S_['T'][t] = Tt; Tp = S_['T'][:t]
                if act and c['retro'] and w < 1.0:
                    Pr = S_['raw'][:t + 1]
                    if 't' in NB: Wr = wmat(NB['t'], t); q = (K0 / 3 + Pr + Wr @ Pr) / (K0 + 1 + Wr.sum(1, keepdims=True))
                    else: q = (K0 / 3 + Pr + Pr[idx].sum(1)) / (K0 + 1 + idx.shape[1])
                    rr = Pr / np.maximum(q, 1e-6); Tr = (rr / rr.sum(1, keepdims=True))[:t]
                    Tr = (1 - Gt[:t, None]) * Tr + Gt[:t, None] * PB[:t]; Tp = w * Tp + (1 - w) * Tr
                if act and c['tpart']:
                    # STATE-REGRESSION de-biasing of the teacher: over the delivered windows, the log posterior's regression on the top r principal
                    # components of the state kernel is removed (the teacher's run-specific class bias as a smooth function of the recording state)
                    Ur = Uf[:, -c['tpart']:]; Y = np.log(np.maximum(Tp if c['tkeep'] else S_['raw'][:t], 1e-9)); Y1 = np.vstack([Y, np.log(np.maximum(S_['raw'][t], 1e-9))[None]])
                    Tr = _nrm(Y1 - Ur @ (Ur.T @ (Y1 - Y1.mean(0))))[:t]
                    if not c['tkeep']: Tr = (1 - Gt[:t, None]) * Tr + Gt[:t, None] * PB[:t]
                    Tp = w * S_['T'][:t] + (1 - w) * Tr if c['tgated'] else Tr
            if not act: continue
            lT = np.log(Tp); q1 = _targets(Tp, gamma); a = {v: spec[v][1] for v in V}; twv = {v: (1.0 - g) if off[v] else 1.0 for v in V}; H1 = {}; cons = 0.0; ll = 0.0
            H2 = {}; LO = {}
            for v in V:
                H1[v] = fit(v, q1)[0]; h2, loo = fit(v, _targets(_nrm(lT + S_['O1'][v][:t] + (c['cpk'] * np.log(PB[:t]) if c['cpk'] else 0.0) + (c['spk'] * np.log(np.maximum(out[:t], 1e-9)) if c['spk'] else 0.0)), gamma), bool(groups))
                H2[v] = h2; LO[v] = loo
                if groups: cons = cons + a[v] * r * twv[v] * loo
            xloo = 0.0; XH = []
            for gi, grp in enumerate(groups):
                Px = _nrm(lT + cons + (c['xpk'] * np.log(PB[:t]) if c['xpk'] else 0.0) + (c['sxk'] * np.log(np.maximum(out[:t], 1e-9)) if c['sxk'] else 0.0)) if c['xteach'] == 'swapT' else _nrm(cons) if c['xteach'] == 'swap' else Tp
                qx = _targets(Px, c['xgamma']); more = (c['cascade'] and gi + 1 < len(groups)) or c['back'] > 0; add = 0.0
                for x, (lm_, ax) in grp.items():
                    hx, lx = fit(x, qx, more); XH.append((x, ax, hx, lx))
                    if more: add = add + ax * rx * (1.0 - g) * lx
                if c['cascade'] and gi + 1 < len(groups): cons = cons + add
                xloo = xloo + add
                if gi == 0 and ti == 0: diag['xteach_acc'].append((Px.argmax(1) == inp['y'][:t]).mean())
            if c['back'] > 0 and groups:
                # THIRD ROUND (back-teaching): every co-taught head is fitted once more on  teacher x LOO of the OTHER co-taught heads x LOO of the x heads
                H2a = dict(H2)
                for it in range(c['back_iters']):
                    last = it == c['back_iters'] - 1; N2 = {}
                    for v in (V if c['back_only'] is None else [v_ for v_ in V if v_ in c['back_only']]): H2[v], N2[v] = fit(v, _targets(_nrm(lT + cons - a[v] * r * twv[v] * LO[v] + c['back'] * xloo), gamma), not last)
                    if not last:     # further iteration: the x heads are re-taught by the re-fitted co-taught heads' leave-one-out outputs, then teach them again
                        LO.update(N2); cons = sum(a[v] * r * twv[v] * LO[v] for v in V); qx = _targets(_nrm(lT + cons), c['xgamma']); XH2 = []; xloo = 0.0
                        for (x, ax, hx, lx) in XH: hx2, lx2 = fit(x, qx, True); XH2.append((x, ax, hx2, lx2)); xloo = xloo + ax * rx * (1.0 - g) * lx2
                        XH = XH2
                if c['back_x']:      # ... and the x heads once more on teacher x LOO of the co-taught heads x LOO of the OTHER x heads
                    XH = [(x, ax, fit(x, _targets(_nrm(lT + cons + c['back'] * (xloo - ax * rx * (1.0 - g) * lx)), c['xgamma']))[0], lx) for (x, ax, hx, lx) in XH]
            if c['back'] > 0 and groups and c['back_g'] and g > 0: H2 = {v: g * H2a[v] + (1.0 - g) * H2[v] for v in V}      # recognised stream: the covariance heads keep their v24 fits
            ll = ll + sum(a[v] * r * (1.0 - sh[v] * g) * H2[v] for v in V) + sum(ax * rx * (1.0 - c['xsh'] * g) * hx for (x, ax, hx, lx) in XH)
            L1 = {v: a[v] * r * twv[v] * H1[v] for v in V}; tot = sum(L1.values())
            for v in V: S_['O1'][v][t] = tot - L1[v]
            lp = lp + tw[ti] * ll
            if t: diag['teach_acc'][k].append((Tp.argmax(1) == inp['y'][:t]).mean())
        pm = _nrm(lp); out[t] = bal(pm, mixed, nbk['m'], 'm', t); mixed[t] = pm; raw_p[t] = p[t]
        if act and c['opart']:     # the same de-biasing for the output: regression of the log output on the state components removed, then the overall mean divided out
            Ur = Uf[:, -c['opart']:]; Y1 = np.log(np.maximum(mixed[:t + 1], 1e-12)); Rz = _nrm(Y1 - Ur @ (Ur.T @ (Y1 - Y1.mean(0)))); q = (K0 / 3 + Rz.sum(0)) / (K0 + t + 1); o2 = Rz[t] / np.maximum(q, 1e-6); o2 /= o2.sum()
            out[t] = w * out[t] + (1 - w) * o2 if c['ogated'] else o2
    return out, diag
