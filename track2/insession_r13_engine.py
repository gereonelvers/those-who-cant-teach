"""Round 13 engine: the round-11 engine (track2/insession_r11_engine.engine, copied unchanged) with options for the SLOW START of the in-session
learner.  With the new options off it is the round-11 engine (`python -m track2.insession_r13_engine`: equal on recorded streams for the v24 and
the v26 configuration).  Everything is causal: step t uses windows 0..t-1 and the current window's features and population outputs.
new cfg
  tmix     {w, src 'bal' | 'raw', + schedule}  the teacher's posterior of the CURRENT window multiplies the product with exponent w x schedule
           (x (1 - g): strangers only).  The heads carry the teacher's labels of the EARLIER windows; the teacher's own answer for the current
           window is otherwise unused.  'bal' = the state-locally balanced posterior the heads are taught with, 'raw' = as it comes.
           det True: x (1 - order detector weight) (off when the delivery is time-coherent)
  gsched   list aligned with `groups`: schedule of each x-head group (None = the design's ramp)
  schedule keys (tmix and gsched):  rise: x min(1, t / rise);  f0, f1: x clip((f1 - t) / (f1 - f0), 0, 1) (fade by position);
           ramp: x (1 - min(1, t / ramp)) (the complement of the heads' ramp);  a0, a1: x clip((a1 - agr) / (a1 - a0), 0, 1), agr = share of the
           earlier windows where the co-taught heads' leave-one-out consensus agrees with the teacher target (fade by the heads' own agreement)
  pmean    {S0: {view: (n, 3) population read-out of every window}, c0, n0}  PRIOR MEAN of the kernel-ridge heads of those views: the head is
           fitted to (target - c S0) and c S0 of the current window is added back (ridge shrinkage towards the population solution instead of
           towards zero); c = c0 x n0 / (n0 + t) (n0 None: constant), S0 centred on the earlier windows
  pmix     {w, S (n, 3), beta, + schedule}  a population read-out of the current window (S minus its mean over the delivered windows, log-softmax
           with beta) multiplies the product with exponent w x schedule (x (1 - g))
  aramp    {a0, a1, cap}  the heads' ramp is raised to cap x clip((agr - a0) / (a1 - a0), 0, 1) when that exceeds t / t_full (agr of the previous step):
           heads that already reproduce the teacher on held-out windows enter the product earlier
  skrelax  {w, + schedule}  RELAXED class balance of the targets: among the first t windows of a randomly ordered stream the classes are not
           equally frequent (counts fluctuate by about sqrt(2 t / 9)), so the exact balance imposed by the Sinkhorn step is wrong early.  The
           class masses are driven to (1 - eta) t / 3 + eta x (masses of the sharpened teacher posteriors), eta = w x schedule
  gmix     {G: {view: (n, n) alternative Gram}, w, + schedule}  the view's kernel is (1 - u) K + u K_alt with u = w x schedule (K_alt rescaled to
           the trace of K on the earlier windows): a population-learned metric used while few windows are stored;
           gg True: x (1 - g) (plain kernel for recognised streams)
  lamt     n0: ridge of every head x max(1, n0 / t) (stronger regularisation while few windows are stored; use with a smaller min_n)
  hsched   callable t -> ramp value of all heads (replaces min(1, t / t_full))
Low-dimensional population read-out views (source-person classifiers, deep-seed logits, teacher-member logits) enter as ordinary Gram matrices
in inp['G'] and are used through `groups` + `gsched`."""
import numpy as np
from track2.insession_r11_engine import DEF, K0, V22, X24, _targets, _lsm, _nrm, engine
DEF13 = dict(DEF, tmix=None, gsched=None, pmean=None, lamt=0.0, hsched=None, pmix=None, aramp=None, skrelax=None, gmix=None)

def _targets13(P, gamma, eta):
    """targets with a RELAXED class balance: the class masses are driven to (1 - eta) n / 3 + eta x (masses of the sharpened posteriors) instead of n / 3."""
    q = np.maximum(P, 1e-6) ** gamma; q /= q.sum(1, keepdims=True); n = len(q); tgt = (1.0 - eta) * (n / 3) + eta * q.sum(0)
    for _ in range(8): q = q / q.sum(0, keepdims=True) * tgt; q = q / q.sum(1, keepdims=True)
    return q - q.mean(0)
XV = ('osc', 'sh', 'slow')
REC = dict(partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3)          # gated-v26 = insession_stream9.RECOMMENDED

def engine13(inp, **kw):
    c = dict(DEF13, **kw); G, p = inp['G'], inp['p']; n = len(p); GS, GD = G['S'], G['D']; ssd, ddd = np.diag(GS).copy(), np.diag(GD).copy(); nS, nD = inp['nS'], inp['nD']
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
    diag = dict(w=W, teach_acc={k: [] for k in TN}, xteach_acc=[], tmix=np.zeros(n), gw=np.zeros((n, max(len(groups), 1))), agr=np.full(n, np.nan)); kms = {}
    gs_ = list(c['gsched'] or []) + [None] * len(groups); PM = c['pmean'] or {}; agr = 1.0 / 3; TM = c['tmix']; hk = c['hsched']; PX = c['pmix']; AR = c['aramp']; SK = c['skrelax']; GM = c['gmix']
    def sched(sd, t, r_, agr_):          # weight of a scheduled term at step t: rise x fade (by position or by the heads' agreement with the teacher)
        if sd is None: return r_
        u = min(1.0, t / sd['rise']) if sd.get('rise') else 1.0
        if sd.get('f1') is not None: u *= float(np.clip((sd['f1'] - t) / max(sd['f1'] - sd.get('f0', 0.0), 1e-9), 0, 1))
        if sd.get('a1') is not None: u *= float(np.clip((sd['a1'] - agr_) / max(sd['a1'] - sd['a0'], 1e-9), 0, 1))
        if sd.get('ramp'): u *= 1.0 - min(1.0, t / sd['ramp'])
        return u

    def bal(P, hist, nb, key, t):
        q = (K0 / 3 + P + (hist[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb)); a = qt.get(key, np.full(3, 1 / 3)); a = a + max(1.0 / (3.0 + t + 1), c['bal_step']) * (P - a); qt[key] = a
        q = w * a + (1 - w) * q; r = P / np.maximum(q, 1e-6); return r / r.sum()

    for t in range(n):
        if t >= 3:
            D = (ssd[:t] + ssd[t] - 2.0 * GS[:t, t]) / nS + (ddd[:t] + ddd[t] - 2.0 * GD[:t, t]) / nD
            Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); m += 1; w = float(np.clip((Sd / np.sqrt(m / 12.0) - c['z0']) / (c['z1'] - c['z0']), 0, 1))
        W[t] = w; nb = np.arange(t) if t <= K else np.argpartition(snd[:t] - 2.0 * GN[:t, t], K - 1)[:K]
        Pb = bal(p[t], raw_p, nb, 'p', t)
        if gate is not None: gsum += gate[t]; g = float(np.clip((gsum / (t + 1) - c['gate_lo']) / c['gate_width'], 0, 1))
        PB[t] = Pb; Gt[t] = g; r = min(1.0, t / c['t_full']); rx = min(1.0, t / c['xramp']) if c['xramp'] else r; act = t >= min_n
        if hk: r = float(hk(t)); rx = r
        if AR and act: r = max(r, AR.get('cap', 1.0) * float(np.clip((agr - AR['a0']) / max(AR['a1'] - AR['a0'], 1e-9), 0, 1))); rx = r      # ramp raised by the heads' agreement at the previous step
        eta = SK['w'] * sched(SK, t, 1.0, agr) if SK else 0.0
        _tg = _targets if eta <= 0 else (lambda P_, g_, eta=eta: _targets13(P_, g_, eta))
        lmul = max(1.0, c['lamt'] / max(t, 1)) if c['lamt'] else 1.0; lp = np.log(p[t]) * c['pw']
        if act:
            fits = {}; Cm = None
            if c['centre']:
                # LOCAL CENTRING of the head views, recomputed at every step.  Earlier windows (the fit set): each minus the mean over its group
                # among the earlier windows (itself included).  Current window: minus the mean over ITS group among the earlier windows (it is not
                # part of any mean, so its kernel values with its own group carry no self term).  Means shrunk to the overall mean by k0 pseudo-windows.
                kind = c['centre'][0]
                if kind in ('run', 'task', 'ctx', 'km'):  # true run / task / interface context (ORACLE diagnostic), or 'km': label-free state clusters
                    if kind == 'km':
                        from track2.insession_r10_calib import state_clusters
                        lab = state_clusters(G[c['cview']], t, c['centre'][2], state=kms)
                    else: lab = inp[kind]
                    A = (lab[:t, None] == lab[None, :t]).astype(float); at = (lab[:t] == lab[t]).astype(float); k0c = c['centre'][1]
                else:                                      # 'knn': K nearest earlier windows in the state space (label-free)
                    Kc_, k0c = c['centre'][1], c['centre'][2]; GV = G[c['cview']]; dv = np.diag(GV)[:t]; Dm_ = dv[:, None] + dv[None] - 2.0 * GV[:t, :t]; np.fill_diagonal(Dm_, -np.inf)
                    kk = min(Kc_ + 1, t); ix = np.argpartition(Dm_, kk - 1, axis=1)[:, :kk]; A = np.zeros((t, t)); A[np.arange(t)[:, None], ix] = 1.0
                    dt_ = dv - 2.0 * GV[:t, t]; k2 = min(Kc_, t); at = np.zeros(t); at[np.argpartition(dt_, k2 - 1)[:k2]] = 1.0
                A = (A + k0c / t) / (A.sum(1, keepdims=True) + k0c); at = (at + k0c / t) / max(at.sum() + k0c, 1e-9) if at.sum() + k0c > 0 else np.full(t, 1.0 / t); Cm = np.eye(t) - A
            Hp = None
            if c['partial']:
                Gs_ = G[c['cview']]; Sp = Gs_[:t, :t]; s0, sm = Sp.mean(0), Sp.mean(); Sc_ = Sp - s0 - s0[:, None] + sm; ks = Gs_[:t, t] - s0 - Gs_[:t, t].mean() + sm
                if c['partial'][0] == 'pc':
                    ev, U = np.linalg.eigh(Sc_); r_ = min(c['partial'][1], t - 1); Ur = U[:, -r_:]; Hp = Ur @ Ur.T; hp = Ur @ ((Ur.T @ ks) / np.maximum(ev[-r_:], 1e-12))
                else:
                    Ri = np.linalg.inv(Sc_ + c['partial'][1] * np.trace(Sc_) / t * np.eye(t)); Hp = Sc_ @ Ri; hp = Ri @ ks
            for v in views:
                Gv = G[v]
                if GM and v in GM['G']:          # scheduled blend with an alternative kernel of the same view (rescaled to the same trace on the earlier windows)
                    u_ = GM['w'] * sched(GM, t, 1.0, agr) * ((1.0 - g) if GM.get('gg') else 1.0)
                    if u_ > 0: Ga = GM['G'][v][:t + 1, :t + 1]; Gv = (1.0 - u_) * Gv[:t + 1, :t + 1] + u_ * Ga * (np.trace(Gv[:t, :t]) / max(np.trace(Ga[:t, :t]), 1e-12))
                if Cm is not None and (c['cviews'] is None or v in c['cviews']):
                    Gtr = Gv[:t, :t]; gt_ = Gv[:t, t]; G2 = np.empty((t + 1, t + 1)); G2[:t, :t] = Cm @ Gtr @ Cm.T; cr = Cm @ (gt_ - Gtr @ at); G2[:t, t] = cr; G2[t, :t] = cr; G2[t, t] = Gv[t, t] - 2 * at @ gt_ + at @ Gtr @ at; Gv = G2
                Gp = Gv[:t, :t]; gk = Gv[:t, t]; m0, mm = Gp.mean(0), Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; kq = gk - m0 - gk.mean() + mm
                if Hp is not None and (c['pviews'] is None or v in c['pviews']):
                    # PARTIALLING-OUT of the state: the view's component that is predictable from the state vector (across the earlier windows) is removed
                    R_ = np.eye(t) - Hp; kq = R_ @ (kq - Kc @ hp); Kc = R_ @ Kc @ R_.T
                if c['defl']:            # drop the top principal directions of the view among the earlier windows
                    ev, U = np.linalg.eigh(Kc); Ud = U[:, -c['defl']:]; kq = kq - Ud @ (Ud.T @ kq); Kc = Kc - (Ud * ev[-c['defl']:]) @ Ud.T
                sc = np.trace(Kc) / t
                if not sc > 1e-12: fits[v] = None; continue
                Mi = np.linalg.inv(Kc / sc + lam[v] * lmul * np.eye(t)); fits[v] = (kq / sc, Mi, np.maximum(np.diag(Mi), 1e-9))
            def fit(v, Q, want_loo=False):
                if fits[v] is None: u = np.full(3, np.log(1 / 3)); return u, (np.tile(u, (t, 1)) if want_loo else None)
                kq, Mi, dg = fits[v]
                if v in PM.get('S0', {}):      # PRIOR MEAN: ridge fit of the residual target after subtracting the population read-out (centred on the earlier windows)
                    s0 = PM['S0'][v][:t + 1]; s0 = s0 - s0[:t].mean(0); cw = PM['c0'] * (PM['n0'] / (PM['n0'] + t) if PM.get('n0') else 1.0) * (1.0 - g)
                    A = Mi @ (Q - cw * s0[:t]); return _lsm(kq @ A + cw * s0[t], beta), (_lsm(Q - A / dg[:, None], beta) if want_loo else None)
                A = Mi @ Q; return _lsm(kq @ A, beta), (_lsm(Q - A / dg[:, None], beta) if want_loo else None)
            if c['tpart'] or c['opart']:
                Gs_ = G[c['cview']]; Sf = Gs_[:t + 1, :t + 1]; f0, fm = Sf.mean(0), Sf.mean(); evf, Uf = np.linalg.eigh(Sf - f0 - f0[:, None] + fm)     # state kernel of the delivered windows 0..t
            if c['retro'] and w < 1.0 and t:
                Dm = Dfull[:t + 1, :t + 1].copy(); np.fill_diagonal(Dm, np.inf); k_ = min(K, t)
                idx = np.argpartition(Dm, k_ - 1, axis=1)[:, :k_] if t > k_ else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
        for ti, k in enumerate(TN):
            S_ = TS[k]
            if k == 'oracle': Tp = oh[:t]
            else:
                Tt = bal(S_['raw'][t], S_['raw'], nb, 't' + k, t); Tt = (1 - g) * Tt + g * Pb; S_['T'][t] = Tt; Tp = S_['T'][:t]
                if act and c['retro'] and w < 1.0:
                    Pr = S_['raw'][:t + 1]; q = (K0 / 3 + Pr + Pr[idx].sum(1)) / (K0 + 1 + idx.shape[1]); rr = Pr / np.maximum(q, 1e-6); Tr = (rr / rr.sum(1, keepdims=True))[:t]
                    Tr = (1 - Gt[:t, None]) * Tr + Gt[:t, None] * PB[:t]; Tp = w * Tp + (1 - w) * Tr
                if act and c['tpart']:
                    # STATE-REGRESSION de-biasing of the teacher: over the delivered windows, the log posterior's regression on the top r principal
                    # components of the state kernel is removed (the teacher's run-specific class bias as a smooth function of the recording state)
                    Ur = Uf[:, -c['tpart']:]; Y = np.log(np.maximum(Tp if c['tkeep'] else S_['raw'][:t], 1e-9)); Y1 = np.vstack([Y, np.log(np.maximum(S_['raw'][t], 1e-9))[None]])
                    Tr = _nrm(Y1 - Ur @ (Ur.T @ (Y1 - Y1.mean(0))))[:t]
                    if not c['tkeep']: Tr = (1 - Gt[:t, None]) * Tr + Gt[:t, None] * PB[:t]
                    Tp = w * S_['T'][:t] + (1 - w) * Tr if c['tgated'] else Tr
            if not act: continue
            lT = np.log(Tp); q1 = _tg(Tp, gamma); a = {v: spec[v][1] for v in V}; twv = {v: (1.0 - g) if off[v] else 1.0 for v in V}; H1 = {}; cons = 0.0; ll = 0.0
            H2 = {}; LO = {}
            for v in V:
                H1[v] = fit(v, q1)[0]; h2, loo = fit(v, _tg(_nrm(lT + S_['O1'][v][:t] + (c['cpk'] * np.log(PB[:t]) if c['cpk'] else 0.0) + (c['spk'] * np.log(np.maximum(out[:t], 1e-9)) if c['spk'] else 0.0)), gamma), bool(groups))
                H2[v] = h2; LO[v] = loo
                if groups: cons = cons + a[v] * r * twv[v] * loo
            xloo = 0.0; XH = []
            if groups and ti == 0: agr = float((np.asarray(cons).argmax(1) == Tp.argmax(1)).mean()) if r > 0 else 1.0 / 3; diag['agr'][t] = agr
            for gi, grp in enumerate(groups):
                rg = sched(gs_[gi], t, rx, agr); diag['gw'][t, gi] = rg
                Px = _nrm(lT + cons + (c['xpk'] * np.log(PB[:t]) if c['xpk'] else 0.0) + (c['sxk'] * np.log(np.maximum(out[:t], 1e-9)) if c['sxk'] else 0.0)) if c['xteach'] == 'swapT' else _nrm(cons) if c['xteach'] == 'swap' else Tp
                qx = _tg(Px, c['xgamma']); more = (c['cascade'] and gi + 1 < len(groups)) or c['back'] > 0; add = 0.0
                for x, (lm_, ax) in grp.items():
                    hx, lx = fit(x, qx, more); XH.append((x, ax * rg, hx, lx))
                    if more: add = add + ax * rg * (1.0 - g) * lx
                if c['cascade'] and gi + 1 < len(groups): cons = cons + add
                xloo = xloo + add
                if gi == 0 and ti == 0: diag['xteach_acc'].append((Px.argmax(1) == inp['y'][:t]).mean())
            if c['back'] > 0 and groups:
                # THIRD ROUND (back-teaching): every co-taught head is fitted once more on  teacher x LOO of the OTHER co-taught heads x LOO of the x heads
                H2a = dict(H2)
                for it in range(c['back_iters']):
                    last = it == c['back_iters'] - 1; N2 = {}
                    for v in (V if c['back_only'] is None else [v_ for v_ in V if v_ in c['back_only']]): H2[v], N2[v] = fit(v, _tg(_nrm(lT + cons - a[v] * r * twv[v] * LO[v] + c['back'] * xloo), gamma), not last)
                    if not last:     # further iteration: the x heads are re-taught by the re-fitted co-taught heads' leave-one-out outputs, then teach them again
                        LO.update(N2); cons = sum(a[v] * r * twv[v] * LO[v] for v in V); qx = _tg(_nrm(lT + cons), c['xgamma']); XH2 = []; xloo = 0.0
                        for (x, ax, hx, lx) in XH: hx2, lx2 = fit(x, qx, True); XH2.append((x, ax, hx2, lx2)); xloo = xloo + ax * (1.0 - g) * lx2
                        XH = XH2
                if c['back_x']:      # ... and the x heads once more on teacher x LOO of the co-taught heads x LOO of the OTHER x heads
                    XH = [(x, ax, fit(x, _tg(_nrm(lT + cons + c['back'] * (xloo - ax * (1.0 - g) * lx)), c['xgamma']))[0], lx) for (x, ax, hx, lx) in XH]
            if c['back'] > 0 and groups and c['back_g'] and g > 0: H2 = {v: g * H2a[v] + (1.0 - g) * H2[v] for v in V}      # recognised stream: the covariance heads keep their v24 fits
            ll = ll + sum(a[v] * r * (1.0 - sh[v] * g) * H2[v] for v in V) + sum(ax * (1.0 - c['xsh'] * g) * hx for (x, ax, hx, lx) in XH)
            L1 = {v: a[v] * r * twv[v] * H1[v] for v in V}; tot = sum(L1.values())
            for v in V: S_['O1'][v][t] = tot - L1[v]
            lp = lp + tw[ti] * ll
            if t: diag['teach_acc'][k].append((Tp.argmax(1) == inp['y'][:t]).mean())
        if PX:                                 # a population read-out of the CURRENT window in the product (centred on the delivered windows), weight scheduled
            Sx = PX['S']; u = PX['w'] * sched(PX, t, 1.0, agr if act else 1.0 / 3) * (1.0 - g)
            if u > 0 and t: lp = lp + u * _lsm(Sx[t] - Sx[:t + 1].mean(0), PX.get('beta', beta))
        if TM:                                 # the teacher's posterior of the CURRENT window in the product, weight scheduled (strangers: x (1 - g))
            S0_ = TS[TN[0]]; tq = S0_['T'][t] if TM.get('src', 'bal') == 'bal' else S0_['raw'][t]; u = TM['w'] * sched(TM, t, 1.0, agr if act else 1.0 / 3) * (1.0 - g) * ((1.0 - w) if TM.get('det') else 1.0); diag['tmix'][t] = u
            if u > 0: lp = lp + u * np.log(np.maximum(tq, TM.get('floor', 1e-3)))
        pm = _nrm(lp); out[t] = bal(pm, mixed, nb, 'm', t); mixed[t] = pm; raw_p[t] = p[t]
        if act and c['opart']:     # the same de-biasing for the output: regression of the log output on the state components removed, then the overall mean divided out
            Ur = Uf[:, -c['opart']:]; Y1 = np.log(np.maximum(mixed[:t + 1], 1e-12)); Rz = _nrm(Y1 - Ur @ (Ur.T @ (Y1 - Y1.mean(0)))); q = (K0 / 3 + Rz.sum(0)) / (K0 + t + 1); o2 = Rz[t] / np.maximum(q, 1e-6); o2 /= o2.sum()
            out[t] = w * out[t] + (1 - w) * o2 if c['ogated'] else o2
    return out, diag


if __name__ == '__main__':
    from track2.insession_r11_lib import sessions
    worst = dict(v24=0.0, v26=0.0, v26_pkg_view=0.0)
    for fold, mode, seed in (('LOSO-P09', 'shuffle', 1), ('LOSO-P02', 'chrono', 0), ('LOSO-P10', 'runshuffle', 2), ('S1k2', 'shuffle', 0), ('LOSO-P05', 'task', 0)):
        for s in sessions(fold, mode, seed, light=True)[:2]:
            worst['v24'] = max(worst['v24'], float(np.abs(engine13(s)[0] - engine(s)[0]).max()), float(np.abs(engine13(s)[0] - s['P']).max())); worst['v26'] = max(worst['v26'], float(np.abs(engine13(s, **REC)[0] - engine(s, **REC)[0]).max()))
        print(fold, mode, seed, 'max |round-13 engine - round-11 engine| so far (v24 also against the recorded package output):', {k: '%.1e' % v for k, v in worst.items() if k != 'v26_pkg_view'}, flush=True)
