"""Line v30-slow: STREAMING REFERENCE of the window-mean model (pure numpy, one window at a time), what a package would add to the v29 composition.

The model (reports/track2/v30-slow.md): the mean of every channel over the 4-second window (the frontal channels AF3 AF4 F1-F6 Fz left out),
whitened with the teacher's own causal whitening of the stream, standardised, a 41 x 3 linear read-out, softmax.

    wm = WindowMean(arrays)                      arrays: prior (41, 41), k0, drop (indices), mu (41,), sd (41,), A (3, 41), b (3,)
    wm.reset()                                   new stream
    q = wm.posterior(x)                          x (41, 480) raw microvolt window -> (3,);  x = None (a window the amplitude guard keeps out):
                                                 nothing is updated and the caller uses neither q nor a multiplier for that window
    t3 = wm.fused(osc, sh, slow, q, a)           fused teacher (osc + sh + 0.5 slow + a q) / (2.5 + a)   [a = 0: the shipped teacher]
    qb = wm.balanced(q, nb, w)                   q balanced as RobustHeadsX balances the teacher at arrival: nb = indices of the K state
                                                 neighbours among the stream's earlier (kept) windows, w = the order detector's weight
    p2 = wm.base(p, qb, weight)                  the package's blend before the heads, multiplied:  p x qb ** weight

What a package must ship: A, b, mu, sd (126 + 82 numbers) and the list of dropped channels.  The whitening W_t is the one PopBranch.step_raw
already computes for the teacher (same prior = mean covariance of the training windows, same k0 = 2), so no further state is needed besides the
balance history (one (3,) vector per kept window, as for the teacher).  Cost: one 41 x 41 matrix-vector product per window.
All-people fit: `python -m track2.v30_slow_stream export` -> artifacts/track2/v30-wm-all.npz (fitted on all 2,655 released windows; its prior is
checked against the shipped teacher's).  Self-test: `python -m track2.v30_slow_stream` (against track2/v30_slow_lib, v30_slow_run and the engine)."""
import sys
import numpy as np
K0, BAL_STEP = 3.0, 0.05


def _inv_sqrt(R, eps=1e-3):
    R = R + eps * np.trace(R) / len(R) * np.eye(len(R)); w, V = np.linalg.eigh(R); return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


class WindowMean:
    def __init__(self, arrays):
        g = lambda k: np.asarray(arrays[k], np.float64); self.prior, self.k0, self.mu, self.sd, self.A, self.b = g('prior'), float(arrays['k0']), g('mu'), g('sd'), g('A'), g('b')
        self.drop = np.asarray(arrays['drop']).astype(int) if ('drop' in arrays and arrays['drop'] is not None) else np.zeros(0, int); self.reset()

    def reset(self):
        self.S, self.n = self.k0 * self.prior, self.k0; self.hist = []; self.a = np.full(3, 1.0 / 3.0)

    def posterior(self, x):
        if x is None: return None
        x = np.asarray(x, np.float64); xd = x - x.mean(-1, keepdims=True); self.S = self.S + xd @ xd.T / xd.shape[-1]; self.n += 1          # PopBranch.step_raw
        m = x.mean(-1); m[self.drop] = 0.0; f = _inv_sqrt(self.S / self.n) @ m; z = self.A @ ((f - self.mu) / self.sd) + self.b; e = np.exp(z - z.max()); return e / e.sum()

    @staticmethod
    def fused(osc, sh, slow, q, a):
        nr = lambda v: np.maximum(np.asarray(v, np.float64), 1e-9) / np.maximum(np.asarray(v, np.float64), 1e-9).sum(); s = nr(osc) + nr(sh) + 0.5 * nr(slow) + a * nr(q); return s / s.sum()

    def balanced(self, q, nb, w):
        t = len(self.hist); nb = np.asarray(nb, int); qm = (K0 / 3.0 + q + (np.sum([self.hist[i] for i in nb], 0) if len(nb) else 0.0)) / (K0 + 1 + len(nb))
        self.a = self.a + max(1.0 / (3.0 + t + 1), BAL_STEP) * (q - self.a); qq = w * self.a + (1.0 - w) * qm; r = q / np.maximum(qq, 1e-6); self.hist.append(np.asarray(q, np.float64)); return r / r.sum()

    @staticmethod
    def base(p, qb, weight):
        return np.asarray(p, np.float64) * np.maximum(qb, 1e-6) ** weight


def export():
    """the all-people fit: every released window, every session in recording order"""
    import os, torch
    from track2.v30_slow_lib import ROOT, data, groups, meta, wm_fit, train_prior
    X, ch = data(); M = meta(); rows = np.arange(len(M['y'])); fr = groups(ch)['frontal (Fp, AF, F)']; pr = train_prior(rows); mdl = wm_fit(rows, pr, drop=fr); out = ROOT + '/artifacts/track2/v30-wm-all.npz'
    chk = {}
    for fp in ('artifacts/track2/pop/pop-tri3-det-plain.pt', 'artifacts/track2/pop-recol.pt'):
        if os.path.exists(f'{ROOT}/{fp}'):
            b = torch.load(f'{ROOT}/{fp}', map_location='cpu', weights_only=True)
            if 'ea_prior' in b: chk[fp] = float(np.abs(b['ea_prior'].numpy() - pr).max() / np.abs(pr).max())
    np.savez(out, prior=pr.astype(np.float64), k0=np.array(2.0), drop=np.array(fr), mu=mdl['mu'], sd=mdl['sd'], A=mdl['A'], b=mdl['b'], ch_names=np.array(ch), dropped=np.array([ch[i] for i in fr]), n_windows=np.array(len(rows)))
    print('written', out, '| windows', len(rows), '| dropped channels', [ch[i] for i in fr], '| prior against the shipped teachers\' (relative):', chk)


def selftest(weight=0.15, a=0.5, variant=None, vset='3'):
    import json
    from track2.v30_slow_lib import data, wm_features, wm_post, C30S
    from track2.v30_base_lib import load_comp, E1, kw29, fast
    from track2.stack_v29_lib import prep, engine
    from track2 import v30_slow_run as R
    X, _ = data(); w1 = w2 = w3 = w4 = 0.0; same = tot = 0; variant = variant or f'F:0.5*slow+{a}*WMn|B:WMn:{weight}'
    for (fold, mode, seed) in (('LOSO-P03', 'shuffle', 1), ('LOSO-P10', 'chrono', 0), ('LOSO-P06', 'runshuffle', 2), ('LOSO-P04', 'task', 0), ('LOSO-P09', 'shuffle', 7)):
        cs = load_comp(fold, mode, seed); ss, kw = prep(fold, mode, seed, emb=E1); kw = kw29(kw); QS = R.posteriors(fold, mode, seed, cs, ss, None); mdl = R.wm_models(fold, cs)['WMn']; preds = []
        for k, c in enumerate(cs):
            wm = WindowMean(dict(mdl, prior=R.wm_models(fold, cs)['prior'])); n = len(c['y']); Q = QS[k]; q = np.zeros((n, 3)); qb = np.zeros((n, 3)); p2 = np.zeros((n, 3)); t3 = np.zeros((n, 3)); T = ss[k]['teachers']
            for t in range(n):
                q[t] = wm.posterior(X[c['rows'][t]]); t3[t] = wm.fused(T['osc'][t], T['sh'][t], T['slow'][t], q[t], a); nb = c['nb'][t]; qb[t] = wm.balanced(q[t], nb[nb >= 0], c['w'][t]); p2[t] = wm.base(c['p'][t], qb[t], weight)
            w1 = max(w1, float(np.abs(q - Q['WMn']).max())); w2 = max(w2, float(np.abs(t3 - R.fused(Q, f'0.5*slow+{a}*WMn')).max())); w3 = max(w3, float(np.abs(qb - R.teacher_bal(Q['WMn'], c)).max()))
            w4 = max(w4, float(np.abs(p2 / p2.sum(1, keepdims=True) - (lambda z: z / z.sum(1, keepdims=True))(R.base_mul(f'B:WMn:{weight}', Q, c))).max()))
            preds.append(engine(dict(ss[k], p=p2, teachers=dict(ss[k]['teachers'], t3=t3)), **kw)[0].argmax(1))
        fp = f'{C30S}/res{vset}/{fold}/{mode}-{seed}.npz'
        try:
            z = np.load(fp); names = [str(x) for x in z['names']]
            if variant in names: pr = z['pred'][names.index(variant)]; same += int((np.concatenate(preds) == pr).sum()); tot += len(pr)
        except FileNotFoundError: pass
    print('streaming reference against the study code, five recorded passes: posterior %.1e | fused teacher %.1e | balanced posterior %.1e | multiplied base %.1e' % (w1, w2, w3, w4))
    if tot: print(f'decisions of the engine fed by the reference against the stored replay of "{variant}": {same} of {tot} windows equal')
    # the guard: a skipped window leaves the state untouched
    wm = WindowMean(dict(mdl, prior=R.wm_models(fold, cs)['prior'])); c = cs[0]; a_ = [wm.posterior(X[r]) for r in c['rows'][:5]]; S0 = wm.S.copy(); assert wm.posterior(None) is None and (wm.S == S0).all(); print('guarded window: state unchanged')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'export': export()
    else: selftest(*[float(x) for x in sys.argv[1:3]])
