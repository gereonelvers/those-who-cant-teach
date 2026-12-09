"""Round 10 engine: one stream of the decomposed bed (track2/insession_r10_lib) through a GENERALISED RobustHeads (order detector included).
With the default options it is the package's RobustHeads (v22) exactly (`python -m track2.insession_r10_run check`).  Works on Gram matrices.

inp   G {view: (n, n) Gram in the delivered order}  ('S' state, 'D' also drive the detector), nS, nD, p (n, 3) package blend before balancing,
      t3 (n, 3) causal tri3 posterior, optional R(t) -> (t + 1, 3) raw teacher posteriors of windows 0..t as known at step t (retrospective alignment),
      y (n,) labels (ORACLE variants and scoring only), optional gate (n,) raw recognition gate (default 0: strangers of the classical bed) and
      p_bal_step; with a gate the teacher is (1 - g) tri3 + g package and the exponents follow v22: O / D x (1 - 0.75 g), every other head x (1 - g)
cfg   spec      {view: (ridge, exponent)}                     covariance heads (taught by the teacher, co-taught)
      xspec     {view: (ridge, exponent)}                     heads on the teacher network's features, taught according to `xteach`
      teacher   'causal'  posterior of each window as computed when it arrived (v22)
                'retro'   at step t all earlier windows carry the posterior under the alignment of step t (inp R)
                'oracle'  true labels of the earlier windows (bound)
      nbset     'arrival' each window is balanced over its K nearest EARLIER windows in state space (v22; with teacher 'retro' the same neighbour
                          sets with the re-computed posteriors)
                'all'     at step t every earlier window is re-balanced over its K nearest windows among ALL delivered ones
                'allg'    detector-gated form of 'all': target = w x (target made at arrival) + (1 - w) x (state-local re-balance over all delivered),
                          w = the order detector's weight (time-coherent delivery keeps v22's targets, exchangeable delivery re-balances)
                'none'    no state-local balancing of the teacher (for a teacher that is already calibrated on the session)
                'run'     ORACLE-RUN diagnostic: re-balanced over all delivered windows of the same TRUE run (rk0 uniform pseudo-windows)
      kfrac     with nbset 'all': K = max(K, kfrac x delivered windows)  (neighbourhood grows with the stream)
      co        'arrival' v22: second-round target of window i = teacher_i x the other heads' first-round outputs made when i arrived
                'loo'     second-round target of window i = teacher_i x the other heads' LEAVE-ONE-OUT outputs under the fit of step t
                'none'    one round
      rounds    number of teaching rounds for co 'loo' (>= 2)
      xteach    'swap'    targets of the x heads = consensus of the covariance heads (prod_u H_u ** a_u r), tri3's own output left out
                'swapT'   teacher x that consensus;   'T' teacher alone (the self-training of round 8)
      xco       'arrival' | 'loo'   which covariance-head outputs form the consensus
      xback     True: the x heads' outputs (made when each window arrived) join the "other heads" in the covariance heads' second-round targets;
                'both': they multiply the teacher in both rounds (the refined teacher of round 8);   xout False: the x heads stay out of the product
      xgamma    sharpening of the x heads' targets;  ramp / min_n as v22
      nbmode    neighbourhoods of every balancing step: 'state' (v22: 38-58 Hz state vector) | 'time' ORACLE-TIME diagnostic (K nearest delivered windows
                in TRUE recording time, inp tpos) | 'gram' (another label-free proxy, Gram matrix inp GN: the un-scaled state vector)
      state     'package' | 'unscaled' (the state tangent vector without the division by the training sd, for the detector AND the neighbourhoods)
Returns the final posterior (n, 3) and diagnostics."""
import numpy as np
K_NB, K0 = 10, 3.0
V22 = {'O': (0.1, 0.75), 'D': (0.3, 0.3), 'A': (0.3, 0.3), 'E': (1.0, 0.15)}
XS = {'osc': (0.3, 0.6), 'sh': (0.3, 0.3), 'slow': (0.3, 0.3)}
DEF = dict(spec=V22, xspec={}, teacher='causal', nbset='arrival', co='arrival', rounds=2, xteach='swap', xco='arrival', xback=False, xgamma=4.0, gamma=4.0, beta=3.0, min_n=12, t_full=90.0,
           z0=2.0, z1=4.0, bal_step=0.02, auto=True, K=K_NB, xmin_n=None, tfloor=0.0, nbmode='state', kfrac=0.0, rk0=K0, xout=True, state='package')

def _targets(P, gamma):
    q = np.maximum(P, 1e-6) ** gamma; q /= q.sum(1, keepdims=True); n = len(q)
    for _ in range(8): q = q / q.sum(0, keepdims=True) * (n / 3); q = q / q.sum(1, keepdims=True)
    return q - q.mean(0)

def _lsm(s, beta):
    z = beta * s; z = z - z.max(-1, keepdims=True); return z - np.log(np.exp(z).sum(-1, keepdims=True))

def _nrm(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def engine(inp, **kw):
    c = dict(DEF, **kw); G, p, t3 = inp['G'], inp['p'], inp['t3']; n = len(p); GS, GD = G['S'], G['D']
    if c['state'] == 'unscaled': GS = inp['GN'] * inp['nscale'] ** 2            # the state vector without the division by the training sd, for the detector and the neighbourhoods
    GNB = inp['GN'] if c['nbmode'] == 'gram' else GS; ssd, ddd = np.diag(GS).copy(), np.diag(GD).copy(); nS, nD = inp['nS'], inp['nD']
    spec, xspec = c['spec'], c['xspec']; V = list(spec); Xv = list(xspec); K = c['K']; beta, gamma = c['beta'], c['gamma']; min_n = c['min_n']; xmin = c['xmin_n'] or min_n
    Sd, m, w = 0.0, 0, 0.0; qt = {}; gate = inp.get('gate'); gsum = 0.0; g = 0.0; raw_p = np.zeros((n, 3)); PB = np.zeros((n, 3)); Gt = np.zeros(n)
    sh = {v: (0.75 if v in ('O', 'D') else 1.0) for v in V}; off = {v: sh[v] >= 1.0 for v in V}
    T = np.zeros((n, 3)); raw_t = np.zeros((n, 3)); mixed = np.zeros((n, 3)); out = np.zeros((n, 3)); NB = []
    O1 = {v: np.zeros((n, 3)) for v in V}        # arrival: sum over the OTHER heads of their first-round log outputs (x exponent x ramp) when the window arrived
    CA = np.zeros((n, 3)); CAn = np.zeros(n, bool)                # arrival: covariance heads' consensus (second-round log outputs x exponent x ramp)
    XA = np.zeros((n, 3))                                           # arrival: x heads' log outputs x exponent x ramp
    W = np.zeros(n); diag = dict(w=W, teach_acc=[], xteach_acc=[])
    oh = None
    if c['teacher'] == 'oracle':
        oh = np.full((n, 3), 1e-3); oh[np.arange(n), inp['y']] = 1.0; oh /= oh.sum(1, keepdims=True)
    Dfull = np.diag(GNB)[:, None] + np.diag(GNB)[None] - 2.0 * GNB if c['nbset'] in ('all', 'allg') else None

    def bal(P, hist, nb, key, t):
        q = (K0 / 3 + P + (hist[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb))
        if c['auto']:
            a = qt.get(key, np.full(3, 1 / 3)); a = a + max(1.0 / (3.0 + t + 1), c['bal_step']) * (P - a); qt[key] = a; q = w * a + (1 - w) * q
        r = P / np.maximum(q, 1e-6); return r / r.sum()

    def rebalance(Praw, t):
        """teacher targets of windows 0..t-1 at step t from raw posteriors Praw (t + 1, 3) (index t = current window)."""
        if c['nbset'] == 'none': return Praw[:t]
        if c['nbset'] == 'run':            # ORACLE-RUN diagnostic: every delivered window of the same true run
            rn = inp['run'][:t + 1]; same = (rn[:, None] == rn[None]).astype(float); qs = (c['rk0'] / 3 + same @ Praw) / (c['rk0'] + same.sum(1, keepdims=True))
        elif c['nbset'] in ('all', 'allg'):
            Dm = (Dfull if c['nbmode'] != 'time' else np.abs(inp['tpos'][:, None] - inp['tpos'][None]))[:t + 1, :t + 1].copy(); np.fill_diagonal(Dm, np.inf); k = min(max(K, int(round(c['kfrac'] * t))), t)
            idx = np.argpartition(Dm, k - 1, axis=1)[:, :k] if t > k else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
            qs = (K0 / 3 + Praw + Praw[idx].sum(1)) / (K0 + 1 + idx.shape[1])
        else:
            qs = np.array([(K0 / 3 + Praw[i] + (Praw[NB[i]].sum(0) if len(NB[i]) else 0.0)) / (K0 + 1 + len(NB[i])) for i in range(t)] + [np.full(3, 1 / 3)])
        q = qs
        if c['auto'] and w > 0 and c['nbset'] != 'allg':
            a = np.full(3, 1 / 3); qa = np.empty_like(Praw)
            for i in range(t + 1): a = a + max(1.0 / (3.0 + i + 1), c['bal_step']) * (Praw[i] - a); qa[i] = a
            q = w * qa + (1 - w) * qs
        r = Praw / np.maximum(q, 1e-6); return (r / r.sum(1, keepdims=True))[:t]

    for t in range(n):
        if c['auto'] and t >= 3:
            D = (ssd[:t] + ssd[t] - 2.0 * GS[:t, t]) / nS + (ddd[:t] + ddd[t] - 2.0 * GD[:t, t]) / nD
            Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); m += 1; w = float(np.clip((Sd / np.sqrt(m / 12.0) - c['z0']) / (c['z1'] - c['z0']), 0, 1))
        W[t] = w
        dnb = (ssd[:t] - 2.0 * GS[:t, t]) if c['nbmode'] == 'state' else np.abs(inp['tpos'][:t] - inp['tpos'][t]) if c['nbmode'] == 'time' else (np.diag(GNB)[:t] - 2.0 * GNB[:t, t])
        nb = np.arange(t) if t <= K else np.argpartition(dnb, K - 1)[:K]; NB.append(nb)
        Tt = bal(t3[t], raw_t, nb, 't', t); r = min(1.0, t / c['t_full']) if c['t_full'] else 1.0
        if gate is not None:
            Pb = bal(p[t], raw_p, nb, 'p', t); gsum += gate[t]; g = float(np.clip((gsum / (t + 1) - 0.3) / 0.4, 0, 1)); Tt = (1 - g) * Tt + g * Pb; PB[t] = Pb; Gt[t] = g
        # teacher targets of the earlier windows as known now
        if c['teacher'] == 'oracle': Tp = oh[:t]
        elif c['teacher'] == 'retro' or c['nbset'] != 'arrival':
            Praw = inp['R'](t) if c['teacher'] == 'retro' else np.vstack([raw_t[:t], t3[t][None]]); Tp = rebalance(Praw, t) if t else T[:0]
            if gate is not None and t: Tp = (1 - Gt[:t, None]) * Tp + Gt[:t, None] * PB[:t]
            if c['nbset'] == 'allg' and t: Tp = w * T[:t] + (1 - w) * Tp
        else: Tp = T[:t]
        if c['tfloor'] > 0 and t: Tp = (1 - c['tfloor']) * Tp + c['tfloor'] / 3
        lp = np.log(p[t]); H1 = {}; fits = {}; act = t >= min_n
        if act:
            q1 = _targets(_nrm(np.log(Tp) + XA[:t]) if c['xback'] == 'both' else Tp, gamma); loo = {}
            for v in V + Xv:
                lam = (spec.get(v) or xspec.get(v))[0]; Gv = G[v]; Gp = Gv[:t, :t]; gk = Gv[:t, t]; m0, mm = Gp.mean(0), Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t
                kq = (gk - m0 - gk.mean() + mm) / sc; Mi = np.linalg.inv(Kc / sc + lam * np.eye(t)); fits[v] = (kq, Mi, np.maximum(np.diag(Mi), 1e-9))
            def fit(v, Q, want_loo=False):
                kq, Mi, dg = fits[v]; A = Mi @ Q; return _lsm(kq @ A, beta), (_lsm(Q - A / dg[:, None], beta) if want_loo else None)
            need_loo = c['co'] == 'loo' or (Xv and c['xco'] == 'loo')
            cur = {v: fit(v, q1, need_loo) for v in V}
            for v in V: H1[v] = cur[v][0]
            a = {v: spec[v][1] for v in V}; tw = {v: (1.0 - g) if off[v] else 1.0 for v in V}; ow = {v: 1.0 - sh[v] * g for v in V}
            if c['co'] == 'arrival':
                xb = XA[:t] if c['xback'] else 0.0
                cur2 = {v: fit(v, _targets(_nrm(np.log(Tp) + O1[v][:t] + xb), gamma), need_loo) for v in V}
            elif c['co'] == 'loo':
                cur2 = cur
                for _ in range(c['rounds'] - 1):
                    tot = sum(a[v] * r * tw[v] * cur2[v][1] for v in V); cur2 = {v: fit(v, _targets(_nrm(np.log(Tp) + tot - a[v] * r * tw[v] * cur2[v][1]), gamma), True) for v in V}
            else: cur2 = cur
            cons_t = sum(a[v] * r * tw[v] * cur2[v][0] for v in V); lp = lp + sum(a[v] * r * ow[v] * cur2[v][0] for v in V)
            # heads on the teacher network's features
            if Xv and t >= xmin:
                if c['xco'] == 'loo': cons = sum(a[v] * r * tw[v] * cur2[v][1] for v in V)
                else: cons = CA[:t]
                if c['xteach'] == 'swap': Px = _nrm(cons)
                elif c['xteach'] == 'swapT': Px = _nrm(np.log(Tp) + cons)
                else: Px = Tp
                qx = _targets(Px, c['xgamma']); xl = sum(xspec[x][1] * r * (1.0 - g) * fit(x, qx)[0] for x in Xv); lp = lp + (xl if c['xout'] else 0.0); XA[t] = xl
                if inp.get('y') is not None: diag['xteach_acc'].append((Px.argmax(1) == inp['y'][:t]).mean())
            CA[t] = cons_t; CAn[t] = True
            L1 = {v: a[v] * r * tw[v] * H1[v] for v in V}; tot = sum(L1.values())
            for v in V: O1[v][t] = tot - L1[v]
            if inp.get('y') is not None and t: diag['teach_acc'].append((Tp.argmax(1) == inp['y'][:t]).mean())
        pm = _nrm(lp); out[t] = bal(pm, mixed, nb, 'm', t); T[t] = Tt; raw_t[t] = t3[t]; mixed[t] = pm; raw_p[t] = p[t]
    return out, diag
