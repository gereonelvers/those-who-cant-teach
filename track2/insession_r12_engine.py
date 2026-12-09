"""Round 12 causal engine: the v24 / v25 design of round 10 (insession_r10_engine with xspec XH, xteach 'swapT', xco 'loo', nbset 'allg',
state 'unscaled'; strangers, gate 0) with a PLUGGABLE LEARNER, to test causally the labellers that looked best with all windows available
(insession_r12_trans).  Everything outside the learner (order detector, state neighbourhoods, detector-gated retrospective re-balancing of the
teacher targets, ramp, final balancing) is the round-10 code path; `python -m track2.insession_r12_engine` checks learner 'v24' against it.
learner   'v24'        reference: teacher targets, one co-teaching round at arrival, x heads taught by teacher x leave-one-out consensus
          the others first build ONE labelling Q of the earlier windows and then fit all seven heads to it:
          'teacher'    Q = teacher targets (one round, no co-teaching; control)
          'em-R'       consensus EM, R rounds:  Q <- Sinkhorn(teacher x (all heads' leave-one-out outputs for Q) ^ 0.5 x (Q / teacher) ^ 0.5)
          'ridge'      Q = teacher x leave-one-out outputs of heads whose ridge is chosen per view and step by the leave-one-out error on the teacher targets
          'prune-F'    Q = teacher x leave-one-out outputs of heads fitted without the F % of earlier windows where the heads contradict the teacher most confidently
At step t only windows 0..t-1 (features, teacher posteriors) and the features and teacher posterior of window t are used."""
import numpy as np
from track2.insession_r10_engine import _targets, _lsm, _nrm, K_NB, K0, V22
from track2.insession_r12_lib import XH, sinkhorn
LAMS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

def engine12(inp, learner='v24', bal_step=0.02, gamma=4.0, beta=3.0, min_n=12, t_full=90.0, z0=2.0, z1=4.0, K=K_NB):
    G, p, t3 = inp['G'], inp['p'], inp['t3']; n = len(p); GS = inp['GN'] * inp['nscale'] ** 2; GD = G['D']; ssd, ddd = np.diag(GS).copy(), np.diag(GD).copy(); nS, nD = inp['nS'], inp['nD']
    spec = {**V22, **XH}; V = list(V22); Xv = list(XH); AV = V + Xv; a = {v: spec[v][1] for v in AV}
    Sd, m, w = 0.0, 0, 0.0; qt = {}; T = np.zeros((n, 3)); raw_t = np.zeros((n, 3)); mixed = np.zeros((n, 3)); out = np.zeros((n, 3)); O1 = {v: np.zeros((n, 3)) for v in V}
    Dfull = np.diag(GS)[:, None] + np.diag(GS)[None] - 2.0 * GS

    def bal(P, hist, nb, key, t):
        q = (K0 / 3 + P + (hist[nb].sum(0) if len(nb) else 0.0)) / (K0 + 1 + len(nb)); a_ = qt.get(key, np.full(3, 1 / 3)); a_ = a_ + max(1.0 / (3.0 + t + 1), bal_step) * (P - a_); qt[key] = a_
        q = w * a_ + (1 - w) * q; r = P / np.maximum(q, 1e-6); return r / r.sum()

    for t in range(n):
        if t >= 3:
            D = (ssd[:t] + ssd[t] - 2.0 * GS[:t, t]) / nS + (ddd[:t] + ddd[t] - 2.0 * GD[:t, t]) / nD; Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); m += 1; w = float(np.clip((Sd / np.sqrt(m / 12.0) - z0) / (z1 - z0), 0, 1))
        dnb = ssd[:t] - 2.0 * GS[:t, t]; nb = np.arange(t) if t <= K else np.argpartition(dnb, K - 1)[:K]; Tt = bal(t3[t], raw_t, nb, 't', t); r = min(1.0, t / t_full)
        if t:                                                  # teacher targets of the earlier windows as known now (detector-gated retrospective re-balancing)
            Praw = np.vstack([raw_t[:t], t3[t][None]]); Dm = Dfull[:t + 1, :t + 1].copy(); np.fill_diagonal(Dm, np.inf); k = min(K, t)
            idx = np.argpartition(Dm, k - 1, axis=1)[:, :k] if t > k else np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)])
            qs = (K0 / 3 + Praw + Praw[idx].sum(1)) / (K0 + 1 + idx.shape[1]); rr = Praw / np.maximum(qs, 1e-6); Tp = w * T[:t] + (1 - w) * (rr / rr.sum(1, keepdims=True))[:t]
        else: Tp = T[:0]
        lp = np.log(p[t])
        if t >= min_n:
            fits = {}; lT = np.log(Tp)
            for v in AV:
                Gv = G[v]; Gp = Gv[:t, :t]; gk = Gv[:t, t]; m0, mm = Gp.mean(0), Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t; Mi = np.linalg.inv(Kc / sc + spec[v][0] * np.eye(t))
                fits[v] = ((gk - m0 - gk.mean() + mm) / sc, Mi, np.maximum(np.diag(Mi), 1e-9), Kc / sc)
            def fit(v, Q):
                kq, Mi, dg, _ = fits[v]; A = Mi @ Q; return _lsm(kq @ A, beta), _lsm(Q - A / dg[:, None], beta)
            def cons(Q, lam=None):                             # sum over the seven heads of their leave-one-out log outputs for targets Q (already centred)
                tot = 0.0
                for v in AV:
                    if lam is None: tot = tot + a[v] * r * fit(v, Q)[1]
                    else:
                        ev, U = lam[v][1]; M = (U / (ev + lam[v][0])) @ U.T; tot = tot + a[v] * r * _lsm(Q - (M @ Q) / np.maximum(np.diag(M), 1e-9)[:, None], beta)
                return tot
            q1 = _targets(Tp, gamma)
            if learner == 'v24':
                cur = {v: fit(v, q1) for v in V}; cur2 = {v: fit(v, _targets(_nrm(lT + O1[v][:t]), gamma)) for v in V}; lp = lp + sum(a[v] * r * cur2[v][0] for v in V)
                qx = _targets(_nrm(lT + sum(a[v] * r * cur2[v][1] for v in V)), gamma); lp = lp + sum(a[x] * r * fit(x, qx)[0] for x in Xv)
                L1 = {v: a[v] * r * cur[v][0] for v in V}; tot = sum(L1.values())
                for v in V: O1[v][t] = tot - L1[v]
            else:
                if learner == 'teacher': Q = Tp
                elif learner.startswith('em-'):
                    Q = Tp
                    for _ in range(int(learner[3:])): Q = sinkhorn(_nrm(lT + 0.5 * cons(_targets(Q, gamma)) + 0.5 * (np.log(np.maximum(Q, 1e-9)) - lT)))
                elif learner == 'ridge':
                    sel = {}
                    for v in AV:
                        ev, U = np.linalg.eigh(fits[v][3]); UQ = U.T @ q1; U2 = U * U; err = [(((U / (ev + l)) @ UQ / np.maximum(U2 @ (1.0 / (ev + l)), 1e-9)[:, None]) ** 2).sum() for l in LAMS]; sel[v] = (LAMS[int(np.argmin(err))], (ev, U))
                    Q = sinkhorn(_nrm(lT + cons(q1, sel)))
                elif learner.startswith('prune-'):
                    Ph = _nrm(cons(q1)); tl = Tp.argmax(1); sc_ = np.where(Ph.argmax(1) != tl, Ph.max(1) - Ph[np.arange(t), tl], -1.0); bad = np.argsort(-sc_)[:int(float(learner[6:]) / 100 * t)]; bad = bad[sc_[bad] > 0]
                    q = q1.copy(); q[bad] = 0.0; Q = sinkhorn(_nrm(lT + cons(q - q.mean(0))))
                else: raise KeyError(learner)
                qf = _targets(Q, gamma); lp = lp + sum(a[v] * r * fit(v, qf)[0] for v in AV)
        pm = _nrm(lp); out[t] = bal(pm, mixed, nb, 'm', t); T[t] = Tt; raw_t[t] = t3[t]; mixed[t] = pm
    return out

if __name__ == '__main__':
    from track2.insession_r12_lib import streams, engine, F8
    worst = 0.0
    for P, o in (('P09', 'random:1'), ('P05', 'chrono'), ('P03', 'runs:2'), ('P10', 'task'), ('P04', 'random:7')):
        for s in streams(P, o): worst = max(worst, float(np.abs(engine12(s) - engine(s, **F8)[0]).max()))
        print(f'{P} {o}: max |round-12 engine (learner v24) - round-10 engine (F8)| so far {worst:.1e}', flush=True)
