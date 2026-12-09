"""Round 18 engine = track2/insession_r16_engine.py (identical with the new options off) + a TIME-COHERENT MODE behind a hard order gate:
      tc_z      gate threshold on the order detector's statistic z (None = mode off).  The mode's weight at window t is
                    m_t = [z_t >= tc_z] x (1 - g_t)          (g = the heads' recognition gate: the mode is for unrecognised streams)
                z < tc_z on every window of a stream  =>  the output is EXACTLY the output with the mode off.
      tc_T      ramp length of the heads while the mode is on:  r_t = min(1, t / (90 - m_t (90 - tc_T)))   (teaching path and product)
      tc_heads  {view: (ridge, exponent)} further CO-TAUGHT heads that exist only while the mode is on: exponent x m_t in the product and in
                everything they teach (their Gram matrices in inp['G'])
      the second return value also holds 'z' (n,) and 'tcm' (n,) = m_t
Original description:
Round 16 engine = track2/insession_r14_engine.py (identical with the new options at their defaults) + what the combiner study needs:
      inp['Galt'] {view: (n, n)}  alternative Gram matrices for the HEAD FITS of those views (the population metric of v27m, as track2/stack_v27_lib);
                 the order detector keeps the recorded D kernel and every balancing neighbourhood the recorded state kernel
      keep       co-taught heads that stay on for a recognised stream at 1 - shrink_od g (default O, D; round 15's two-view heads add Ok, Dk)
      comp=True  the second return value holds, per window, everything that enters the FINAL PRODUCT and its output balance, so that any
                 re-weighting of the product can be replayed exactly without the engine (the heads' teaching path does not depend on the product):
                   names (C,) components: every co-taught head, then every x head;  L (n, C, 3) their log outputs (0 before min_n);
                   Wd (n, C) the design weights a r (1 - sh g);  lpk (n, 3) log of the package blend;  lT (n, 3) log balanced tri3 posterior of
                   the window, lPb (n, 3) log balanced package posterior;  r, g, w (n,);  nb (n, K) state neighbours of the output balance (-1 = none);
                   stats (n, S) label-free causal reliability statistics (names in 'snames'), computed from the EARLIER windows at each step
Original description:
Round 14 engine = track2/insession_r11b_engine.py (identical with the new options at their defaults: `insession_r14_run check`) + options for
RECOGNISED streams.  All of them act through the heads' recognition gate g (0 for every stranger stream in the recordings):
      kteach     how the teacher of a recognised stream is formed from the balanced tri3 posterior T and a "known-side" posterior P:
                 'mix' (1 - g) T + g P (v26) | 'prod' T x P^g renormalised | 'geo' T^(1-g) P^g | 'tri3' T
      kP         name of the known-side posterior for the COVARIANCE heads (inp['teachers'][name]; None = the package blend, v26); it is
                 balanced at arrival with the same state-local rule as the package posterior
      kPx, kteach_x   the same for the TEACHER-FEATURE (x) heads (None = as the covariance heads)
      shrink_od  O / D exponents x (1 - shrink_od g) (0.75 = v26);  shrink_ae: the same for A / E (1 = off for a recognised stream, v26)
      xsh        x heads enter the product with 1 - xsh g (1 = v26)   [already in round 11]
      tsh_ae, tsh_x   weight of A / E in what the covariance heads hand to the x heads, and of the x heads in the back-teaching: 1 - tsh g (1 = v26)
      back_g     True (v26): for g > 0 the covariance heads keep their second-round fit in proportion g (back-teaching off for recognised streams)
Original description:
Round 11b engine = track2/insession_r11_engine.py (unchanged logic; identical with the new options at their defaults) + three options for the
follow-up checks:
      pwr, pw0, pw1   exponent of the package posterior in the product = 1 - pwr * clip((t - pw0) / (pw1 - pw0), 0, 1) * (1 - g)   (pw1 None = t_full)
      oK              number of state neighbours of the FINAL OUTPUT balance only (None = K)
      ocw             weight of the cumulative mean (all earlier outputs) against the K-neighbour mean in the state-local part of the output balance
                      (0 = v24; 1 = cumulative mean whenever the order is not time-coherent; the detector blend with the time-local mean is kept)
Original description:
Round 11 engine: one recorded stream (track2/insession_r11_lib) through a generalised RobustHeadsX.  Works on Gram matrices in the delivered
order.  With the default options it is the v24 design (RobustHeadsX: v22 covariance heads + x heads on the teacher network's features + gated
retrospective re-balancing; the recorded state vector is already the un-scaled one) and reproduces the package's own output of the same pass
(`python -m track2.insession_r11_run check`).

inp   G {view: (n, n)}  'O' 'D' 'A' 'E' covariance views, 'S' state, any further view (teacher features osc / sh / slow, deep-branch views ...);
      nS, nD; p (n, 3) blend before the heads; gate (n,) raw recognition gate; y (n,) labels (ORACLE variants and scoring only);
      teachers {name: (n, 3) raw posterior}  ('t3' = tri3 fused, what v24 uses)
cfg   spec      {view: (ridge, exponent)}  CO-TAUGHT heads (v22 rule: first round on the teacher, second round on teacher x the OTHER co-taught
                heads' first-round outputs made when each window arrived).  O / D keep 1 - 0.75 g for recognised streams, every other head 1 - g.
      groups    list of {view: (ridge, exponent)}: x-head groups, fitted in a CASCADE.  Group k is taught by
                    teacher x leave-one-out consensus of the co-taught heads [x LOO outputs of the groups before it if cascade]
                and enters the product with (1 - g); it teaches nobody unless a later group cascades on it.  v24 = one group (osc, sh, slow).
      cascade   True: later groups also see the earlier groups' leave-one-out outputs in their targets
      teachers  list of teacher names: one INDEPENDENT head set (co-taught heads + groups) per teacher, each with its own targets and
                balancing; their log contributions are averaged (tw: optional weights).  ['t3'] = v24.  'oracle' = true labels of the earlier windows.
      xteach    'swapT' (teacher x consensus, v24) | 'swap' (consensus alone) | 'T' (teacher alone)
      retro     True: detector-gated retrospective re-balancing of the teacher targets (v24) | False: targets as made at arrival (v22)
      nogate    True: the heads ignore the recognition gate (g = 0 for teacher mixing and exponents);  gate_lo / gate_width: g = clip((running mean
                of the raw gate - gate_lo) / gate_width);  xsh: the x groups enter with 1 - xsh g (1 = strangers only, v24)
      spk / sxk exponent of the design's OWN final outputs of the earlier windows (made when they arrived) in the second-round / x-group targets
      xpk / cpk exponent of the package's balanced posterior (made at arrival) in the targets of the x groups / of the co-taught heads' second round
      centre    LOCAL CENTRING of the head views (cviews: which; default all), recomputed at every step over the delivered windows:
                ('knn', K, k0) every earlier window minus the mean over itself and its K nearest EARLIER windows in the state space (cview); the
                current window minus the mean over its K nearest earlier windows (it enters no mean); means shrunk to the overall mean by k0
                pseudo-windows;  ('run' | 'task' | 'ctx', k0) ORACLE diagnostic: groups = true run / task / interface context;
                ('km', k0, k) groups = k label-free clusters of the delivered windows in the state space (kernel k-means, warm-started)
      partial   PARTIALLING-OUT of the state from the head views (pviews: which; default all), recomputed at every step on the earlier windows:
                ('pc', r) remove the views' regression on the top r principal components of the centred state kernel; ('ridge', lam) on a
                kernel-ridge smoother in the state space (ridge lam x mean eigenvalue).  The current window's state enters through its kernel row.
      tpart     r: STATE-REGRESSION de-biasing of the teacher targets (all earlier windows, recomputed at every step): the regression of the raw log
                posterior on the top r principal components of the state kernel of the delivered windows is removed; tgated: blended with the
                arrival targets by the detector weight (as v24's re-balancing, which it replaces unless tkeep: then it is applied on top of it)
      opart     r: the same for the final output (replaces the K-nearest-neighbour balance; ogated: blended by the detector weight)
      back      b > 0: THIRD ROUND.  After the x groups, every co-taught head is fitted once more on  teacher x leave-one-out outputs of the OTHER
                co-taught heads x (leave-one-out outputs of the x heads) ** b  and this fit enters the product; back_x: the x heads likewise
                back_g: for a recognised stream (g > 0) the covariance heads' log outputs are g x (v24 second-round fit) + (1 - g) x (back-taught fit)
      defl      drop the top `defl` principal directions of every head view among the earlier windows
      nbview    view whose Gram matrix defines the neighbourhoods of every balancing step ('S' = the state vector, v24); the order detector keeps S and D
      xramp     ramp length of the x groups (default t_full);  gamma, xgamma, beta, min_n, t_full, z0, z1, bal_step, K as v24
Returns the final posterior (n, 3) and diagnostics (order-detector weight, accuracy of the targets)."""
import numpy as np
K0 = 3.0
V22 = {'O': (0.1, 0.75), 'D': (0.3, 0.3), 'A': (0.3, 0.3), 'E': (1.0, 0.15)}
X24 = {'osc': (0.3, 0.3), 'sh': (0.3, 0.15), 'slow': (0.3, 0.15)}
DEF = dict(spec=V22, groups=[X24], cascade=False, teachers=['t3'], tw=None, xteach='swapT', retro=True, nogate=False, gamma=4.0, xgamma=4.0, beta=3.0, min_n=12, t_full=90.0,
           xramp=None, z0=2.0, z1=4.0, bal_step=0.05, K=10, pw=1.0, gate_lo=0.3, gate_width=0.4, xsh=1.0, nbview='S', xpk=0.0, cpk=0.0, centre=None, cviews=None, cview='S', partial=None, pviews=None, defl=0, tpart=None, tgated=True, tkeep=False, opart=None, ogated=True, back=0.0, back_x=False, spk=0.0, sxk=0.0, back_only=None, back_iters=1, back_g=False, pwr=0.0, pw0=0.0, pw1=None, oK=None, ocw=0.0,
           kteach='mix', kP=None, kPx=None, kteach_x=None, shrink_od=0.75, shrink_ae=1.0, tsh_ae=1.0, tsh_x=1.0, keep=('O', 'D'), comp=False, tc_z=None, tc_T=None, tc_heads=None)

def _targets(P, gamma):
    q = np.maximum(P, 1e-6) ** gamma; q /= q.sum(1, keepdims=True); n = len(q)
    for _ in range(8): q = q / q.sum(0, keepdims=True) * (n / 3); q = q / q.sum(1, keepdims=True)
    return q - q.mean(0)

def _lsm(s, beta):
    z = beta * s; z = z - z.max(-1, keepdims=True); return z - np.log(np.exp(z).sum(-1, keepdims=True))

def _kmix(T, P, g, kind):
    if kind == 'mix': return (1 - g) * T + g * P
    if kind == 'tri3': return T
    lt = np.log(np.maximum(T, 1e-6)) * ((1 - g) if kind == 'geo' else 1.0) + g * np.log(np.maximum(P, 1e-6))
    e = np.exp(lt - lt.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def _nrm(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def engine(inp, **kw):
    c = dict(DEF, **kw)
    if c['tc_z'] is not None and c['tc_heads']: c['spec'] = {**c['spec'], **c['tc_heads']}
    TCH = set(c['tc_heads'] or ()) if c['tc_z'] is not None else set(); G, p = inp['G'], inp['p']; n = len(p); GS, GD = G['S'], G['D']; ssd, ddd = np.diag(GS).copy(), np.diag(GD).copy(); nS, nD = inp['nS'], inp['nD']
    spec, groups = c['spec'], [g_ for g_ in c['groups'] if g_]; V = list(spec); K = c['K']; beta, gamma, min_n = c['beta'], c['gamma'], c['min_n']
    views = V + [x for g_ in groups for x in g_]; lam = {**{v: spec[v][0] for v in V}, **{x: g_[x][0] for g_ in groups for x in g_}}
    TN = list(c['teachers']); tw = np.asarray(c['tw'] if c['tw'] is not None else np.ones(len(TN)), float); tw = tw / tw.sum()
    gate = None if c['nogate'] else inp.get('gate'); Sd, m, w = 0.0, 0, 0.0; gsum = 0.0; g = 0.0; qt = {}
    sh = {v: (c['shrink_od'] if v in c['keep'] else c['shrink_ae']) for v in V}; off = {v: v not in c['keep'] for v in V}; GA = inp.get('Galt') or {}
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
    kn = [x for x in dict.fromkeys([c['kP'], c['kPx']]) if x]; KR = {x: (lambda a_: a_ / a_.sum(1, keepdims=True))(np.maximum(np.asarray(inp['teachers'][x], float), 1e-9)) for x in kn}; KB = {x: np.zeros((n, 3)) for x in kn}
    xsep = bool(c['kPx'] or c['kteach_x']); kPx = c['kPx'] or c['kP']; ktx = c['kteach_x'] or c['kteach']
    XN0 = next((x for g_ in groups for x in g_), None); CN = V + [x for g_ in groups for x in g_]; SN = ['agr_cx', 'agr_cT', 'agr_xT', 'tconf', 'tmargin', 'cconf', 'xconf', 'erO', 'erX', 'cur_tconf', 'cur_agree', 'cur_cconf', 'cur_xconf']
    CP = dict(names=CN, snames=SN, L=np.zeros((n, len(CN), 3)), Wd=np.zeros((n, len(CN))), lpk=np.zeros((n, 3)), lT=np.zeros((n, 3)), lPb=np.zeros((n, 3)), r=np.zeros(n), g=np.zeros(n), w=np.zeros(n), nb=np.full((n, K), -1), stats=np.zeros((n, len(SN)))) if c['comp'] else None; er = {}

    def bal(P, hist, nb, key, t):
        q = (K0 / 3 + P + (hist[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb))
        if key == 'm' and c['ocw'] > 0: q = (1 - c['ocw']) * q + c['ocw'] * (K0 / 3 + P + hist[:t].sum(0)) / (K0 + 1 + t)
        a = qt.get(key, np.full(3, 1 / 3)); a = a + max(1.0 / (3.0 + t + 1), c['bal_step']) * (P - a); qt[key] = a
        q = w * a + (1 - w) * q; r = P / np.maximum(q, 1e-6); return r / r.sum()

    zc = 0.0; ZC = np.zeros(n); TCM = np.zeros(n)
    for t in range(n):
        if t >= 3:
            D = (ssd[:t] + ssd[t] - 2.0 * GS[:t, t]) / nS + (ddd[:t] + ddd[t] - 2.0 * GD[:t, t]) / nD
            Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); m += 1; zc = Sd / np.sqrt(m / 12.0); w = float(np.clip((zc - c['z0']) / (c['z1'] - c['z0']), 0, 1))
        W[t] = w; nb = np.arange(t) if t <= K else np.argpartition(snd[:t] - 2.0 * GN[:t, t], K - 1)[:K]
        Pb = bal(p[t], raw_p, nb, 'p', t)
        for x in kn: KB[x][t] = bal(KR[x][t], KR[x], nb, 'k' + x, t)
        if gate is not None: gsum += gate[t]; g = float(np.clip((gsum / (t + 1) - c['gate_lo']) / c['gate_width'], 0, 1))
        PB[t] = Pb; Gt[t] = g; PKc = KB[c['kP']] if c['kP'] else PB; PKx = KB[kPx] if kPx else PB; tcm = (1.0 - g) * float(c['tc_z'] is not None and zc >= c['tc_z']); ZC[t] = zc; TCM[t] = tcm
        r = min(1.0, t / (c['t_full'] - tcm * (c['t_full'] - (c['tc_T'] or c['t_full'])))); rx = min(1.0, t / c['xramp']) if c['xramp'] else r; act = t >= min_n
        lp = np.log(p[t]) * c['pw'] * (1.0 - c['pwr'] * float(np.clip((t - c['pw0']) / ((c['pw1'] or c['t_full']) - c['pw0']), 0, 1)) * (1.0 - g))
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
                Gv = GA.get(v, G[v])
                if Cm is not None and (c['cviews'] is None or v in c['cviews']):
                    Gtr = Gv[:t, :t]; gt_ = Gv[:t, t]; G2 = np.empty((t + 1, t + 1)); G2[:t, :t] = Cm @ Gtr @ Cm.T; cr = Cm @ (gt_ - Gtr @ at); G2[:t, t] = cr; G2[t, :t] = cr; G2[t, t] = Gv[t, t] - 2 * at @ gt_ + at @ Gtr @ at; Gv = G2
                Gp = Gv[:t, :t]; gk = Gv[:t, t]; m0, mm = Gp.mean(0), Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; kq = gk - m0 - gk.mean() + mm
                if Hp is not None and (c['pviews'] is None or v in c['pviews']):
                    # PARTIALLING-OUT of the state: the view's component that is predictable from the state vector (across the earlier windows) is removed
                    R_ = np.eye(t) - Hp; kq = R_ @ (kq - Kc @ hp); Kc = R_ @ Kc @ R_.T
                if c['defl']:            # drop the top principal directions of the view among the earlier windows
                    ev, U = np.linalg.eigh(Kc); Ud = U[:, -c['defl']:]; kq = kq - Ud @ (Ud.T @ kq); Kc = Kc - (Ud * ev[-c['defl']:]) @ Ud.T
                sc = np.trace(Kc) / t
                if CP is not None and v in ('O', XN0): er[v] = float(np.trace(Kc) ** 2 / max((Kc * Kc).sum(), 1e-30)) / t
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
                Tt0 = bal(S_['raw'][t], S_['raw'], nb, 't' + k, t); Tt = _kmix(Tt0, PKc[t], g, c['kteach']); S_['T'][t] = Tt; Tp = S_['T'][:t]
                if xsep: S_.setdefault('TX', np.zeros((n, 3)))[t] = _kmix(Tt0, PKx[t], g, ktx); Tpx = S_['TX'][:t]
                if act and c['retro'] and w < 1.0:
                    Pr = S_['raw'][:t + 1]; q = (K0 / 3 + Pr + Pr[idx].sum(1)) / (K0 + 1 + idx.shape[1]); rr = Pr / np.maximum(q, 1e-6); Tr = (rr / rr.sum(1, keepdims=True))[:t]
                    if xsep: Tpx = w * Tpx + (1 - w) * _kmix(Tr, PKx[:t], Gt[:t, None], ktx)
                    Tr = _kmix(Tr, PKc[:t], Gt[:t, None], c['kteach']); Tp = w * Tp + (1 - w) * Tr
                if act and c['tpart']:
                    # STATE-REGRESSION de-biasing of the teacher: over the delivered windows, the log posterior's regression on the top r principal
                    # components of the state kernel is removed (the teacher's run-specific class bias as a smooth function of the recording state)
                    Ur = Uf[:, -c['tpart']:]; Y = np.log(np.maximum(Tp if c['tkeep'] else S_['raw'][:t], 1e-9)); Y1 = np.vstack([Y, np.log(np.maximum(S_['raw'][t], 1e-9))[None]])
                    Tr = _nrm(Y1 - Ur @ (Ur.T @ (Y1 - Y1.mean(0))))[:t]
                    if not c['tkeep']: Tr = (1 - Gt[:t, None]) * Tr + Gt[:t, None] * PB[:t]
                    Tp = w * S_['T'][:t] + (1 - w) * Tr if c['tgated'] else Tr
            if not act: continue
            lT = np.log(Tp); q1 = _targets(Tp, gamma); a = {v: spec[v][1] * (tcm if v in TCH else 1.0) for v in V}; twv = {v: (1.0 - c['tsh_ae'] * g) if off[v] else 1.0 for v in V}; H1 = {}; cons = 0.0; ll = 0.0
            lTx = np.log(np.maximum(Tpx, 1e-12)) if (xsep and k != 'oracle') else lT; gx = 1.0 - c['tsh_x'] * g
            H2 = {}; LO = {}
            for v in V:
                H1[v] = fit(v, q1)[0]; h2, loo = fit(v, _targets(_nrm(lT + S_['O1'][v][:t] + (c['cpk'] * np.log(PB[:t]) if c['cpk'] else 0.0) + (c['spk'] * np.log(np.maximum(out[:t], 1e-9)) if c['spk'] else 0.0)), gamma), bool(groups))
                H2[v] = h2; LO[v] = loo
                if groups: cons = cons + a[v] * r * twv[v] * loo
            xloo = 0.0; XH = []
            for gi, grp in enumerate(groups):
                Px = _nrm(lTx + cons + (c['xpk'] * np.log(PB[:t]) if c['xpk'] else 0.0) + (c['sxk'] * np.log(np.maximum(out[:t], 1e-9)) if c['sxk'] else 0.0)) if c['xteach'] == 'swapT' else _nrm(cons) if c['xteach'] == 'swap' else np.exp(lTx)
                qx = _targets(Px, c['xgamma']); more = (c['cascade'] and gi + 1 < len(groups)) or c['back'] > 0; add = 0.0
                for x, (lm_, ax) in grp.items():
                    hx, lx = fit(x, qx, more); XH.append((x, ax, hx, lx))
                    if more: add = add + ax * rx * gx * lx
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
                        LO.update(N2); cons = sum(a[v] * r * twv[v] * LO[v] for v in V); qx = _targets(_nrm(lTx + cons), c['xgamma']); XH2 = []; xloo = 0.0
                        for (x, ax, hx, lx) in XH: hx2, lx2 = fit(x, qx, True); XH2.append((x, ax, hx2, lx2)); xloo = xloo + ax * rx * gx * lx2
                        XH = XH2
                if c['back_x']:      # ... and the x heads once more on teacher x LOO of the co-taught heads x LOO of the OTHER x heads
                    XH = [(x, ax, fit(x, _targets(_nrm(lTx + cons + c['back'] * (xloo - ax * rx * gx * lx)), c['xgamma']))[0], lx) for (x, ax, hx, lx) in XH]
            if c['back'] > 0 and groups and c['back_g'] and g > 0: H2 = {v: g * H2a[v] + (1.0 - g) * H2[v] for v in V}      # recognised stream: the covariance heads keep their v24 fits
            ll = ll + sum(a[v] * r * (1.0 - sh[v] * g) * H2[v] for v in V) + sum(ax * rx * (1.0 - c['xsh'] * g) * hx for (x, ax, hx, lx) in XH)
            if CP is not None and ti == 0:
                for i_, v in enumerate(V): CP['L'][t, i_] = H2[v]; CP['Wd'][t, i_] = a[v] * r * (1.0 - sh[v] * g)
                for i_, (x, ax, hx, lx) in enumerate(XH): CP['L'][t, len(V) + i_] = hx; CP['Wd'][t, len(V) + i_] = ax * rx * (1.0 - c['xsh'] * g)
                ca = np.asarray(cons).argmax(1) if groups else None; xa = np.asarray(xloo).argmax(1) if (groups and np.ndim(xloo)) else None; Ta = Tp.argmax(1); Ts = np.sort(Tp, 1)
                pc = _nrm(np.asarray(cons)) if groups else None; px = _nrm(np.asarray(xloo)) if xa is not None else None
                hc = sum(a[v] * H2[v] for v in V); hxs = sum(ax * hx for (x, ax, hx, lx) in XH) if XH else np.zeros(3)
                CP['stats'][t] = [(ca == xa).mean() if xa is not None else 0.0, (ca == Ta).mean() if ca is not None else 0.0, (xa == Ta).mean() if xa is not None else 0.0, Ts[:, -1].mean(), (Ts[:, -1] - Ts[:, -2]).mean(),
                                  pc.max(1).mean() if pc is not None else 0.0, px.max(1).mean() if px is not None else 0.0, er.get('O', 0.0), er.get(XN0, 0.0), float(Tt0.max()) if k != 'oracle' else 1.0, float(hc.argmax() == hxs.argmax()),
                                  float(_nrm(hc).max()), float(_nrm(hxs).max())]
            L1 = {v: a[v] * r * twv[v] * H1[v] for v in V}; tot = sum(L1.values())
            for v in V: S_['O1'][v][t] = tot - L1[v]
            lp = lp + tw[ti] * ll
            if t: diag['teach_acc'][k].append((Tp.argmax(1) == inp['y'][:t]).mean())
        nbo = nb if not c['oK'] else (np.arange(t) if t <= c['oK'] else np.argpartition(snd[:t] - 2.0 * GN[:t, t], c['oK'] - 1)[:c['oK']])
        pm = _nrm(lp); out[t] = bal(pm, mixed, nbo, 'm', t); mixed[t] = pm; raw_p[t] = p[t]
        if CP is not None:
            CP['lpk'][t] = np.log(p[t]); CP['lPb'][t] = np.log(np.maximum(Pb, 1e-12)); CP['r'][t] = r; CP['g'][t] = g; CP['w'][t] = w; CP['nb'][t, :len(nbo)] = nbo
            k0_ = TN[0]; CP['lT'][t] = np.log(np.maximum(TS[k0_]['T'][t], 1e-12)) if k0_ != 'oracle' else 0.0
        if act and c['opart']:     # the same de-biasing for the output: regression of the log output on the state components removed, then the overall mean divided out
            Ur = Uf[:, -c['opart']:]; Y1 = np.log(np.maximum(mixed[:t + 1], 1e-12)); Rz = _nrm(Y1 - Ur @ (Ur.T @ (Y1 - Y1.mean(0)))); q = (K0 / 3 + Rz.sum(0)) / (K0 + t + 1); o2 = Rz[t] / np.maximum(q, 1e-6); o2 /= o2.sum()
            out[t] = w * out[t] + (1 - w) * o2 if c['ogated'] else o2
    if CP is not None: CP['z'] = ZC; CP['tcm'] = TCM
    return (out, CP) if CP is not None else (out, diag)
