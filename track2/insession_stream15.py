"""Streaming reference, round 15: TWO-VIEW COVARIANCE HEADS = the v27m heads (insession_stream12.RobustHeadsV27 with RECOMMENDED_11B and the population
metric) with two further co-taught heads on a RANK-20 tangent view.  The heads' logic is unchanged: only the head set (`spec`) and two new
head inputs.  Evidence and status: reports/track2/insession-search-r15.json.

1. THE RANK-k VIEW, window -> head inputs (k = 20; everything except steps c-e is the package's `tsg` view)
   a. band-pass the raw window x (41, 480) into the 7 bands TS_BANDS and form the band covariances exactly as the package does:
          C = proteus_submission.band_covs(x[None], sfreq)[0]                                  (7, 41, 41)   (OAS-type shrinkage inside, unchanged)
   b. reference of each band: R_b = tsg_ts_ref[b] (41, 41), the Riemannian mean of the training windows that the package already stores.
   c. projector, fitted once per package from R alone:   R_b = U diag(w) U'  (eigh, ascending);  U_k = the 20 eigenvectors with the LARGEST w
          Wp_b = diag(w_k ** -0.5) U_k'        (20, 41)       projection onto the top-20 subspace of the reference AND whitening in it
      The projection is applied BEFORE the log map (it replaces the package's symmetric whitening R^-1/2 . R^-1/2).
   d. log map in the subspace:        S_b = Wp_b C_b Wp_b'   (20, 20);    L_b = spd_fn(S_b, log)   (20, 20)
   e. back to the channel layout:     T_b = U_k L_b U_k'     (41, 41), symmetric, rank 20
      (for k = 41 this is spd_fn(R^-1/2 C R^-1/2, log), the package's ts_features, to 1e-13)
   f. vectorise as ts_features does:  iu, wts = _upper(41);  t = concat_b( T_b[iu] * wts )     (6027,)   off-diagonal entries x sqrt(2)
   g. scale with the package's own statistic of the FULL-rank view:   z = t / tsg_pool_sd[0]    (6027,)   (NOT a rank-specific sd: that loses the gain)
   h. split with the package's mask:  dg = _tri_mask(6027, 7, 'diag');   'Ok' = z[~dg]  (5740,),   'Dk' = z[dg]  (287,)
   What differs from the package's O / D inputs: steps c-e only (W R^-1/2-type whitening restricted to 20 principal directions of the reference).
2. FITTED / STORED PER PACKAGE (from the training rows only): nothing new is estimated.  The projector comes from tsg_ts_ref, which is stored.
   A builder may store it to save the eigen-decomposition at load time:  rank_Wp (7, 20, 41) and rank_U (7, 41, 20) float64 = 2 x 45.9 kB.
   The population metric for the two new heads is the SAME (V, a) as for O and D (fitted on the full-rank head inputs of the training rows:
   insession_r13_metric.fit_metric, rank 32, c 10): wmap['Ok'] = wmap['O'], wmap['Dk'] = wmap['D'].  No second fit.
3. HEAD SET (on top of v27m; ridge lam, exponent alpha, recognised-stream factor):
        view     part       input            lam    alpha     known                       metric
        tsg      offdiag    O  (full rank)   0.1    0.375     shrink 0.75 (1 - 0.75 g)    wmap O
        tsg      diag       D  (full rank)   0.3    0.15      shrink 0.75                 wmap D
        aug      offdiag    A                0.3    0.3       off (1 - g)                 -
        erp      all        E                1.0    0.15      off (1 - g)                 wmap E
        tsg-k20  offdiag    Ok (rank 20)     0.1    0.375     shrink 0.75                 wmap O
        tsg-k20  diag       Dk (rank 20)     0.3    0.15      shrink 0.75                 wmap D
   (v27m: O 0.75, D 0.3 and no Ok / Dk.)  All six are co-taught heads: each is taught in its second round by teacher x the OTHER five heads'
   first-round outputs, they form the consensus that teaches the teacher-feature heads, and take part in the back-teaching, exactly as the four
   do now.  The teacher-feature heads (osc, sh, slow), state partialling, back-teaching, gate 0.6 / 0.3, ocw 0.25 are unchanged.
   The ORDER DETECTOR keeps the full-rank, un-mapped D vector.  Recognised streams: as tested here Ok / Dk follow O / D (1 - 0.75 g); see the JSON
   for the recognised splits before keeping them on there (`known: "off"` = sh 1.0 in SPEC_2V_OFF below is the restricted form).
4. REFERENCE:  rank_view(window, tsg_ts_ref, tsg_pool_sd) below;  heads = insession_stream12.RobustHeadsV27(bal_step=<package bal_step>,
   **RECOMMENDED_11B, spec=SPEC_2V, wmap=two_view_wmap(metric of the fit)).   `python -m track2.insession_stream15` checks it against the round-15
   engine that produced the tables (real head inputs of held-out people, metric fitted on the other nine; and gated streams of the recognised splits).
5. COST: see the self-test (feature function and step time)."""
import numpy as np
from track2.insession_stream9 import RECOMMENDED_11B
from track2.insession_stream12 import RobustHeadsV27
K_RANK = 20
SPEC_2V = {'O': (0.1, 0.375, .75), 'D': (0.3, 0.15, .75), 'A': (0.3, 0.3, 1.), 'E': (1.0, 0.15, 1.), 'Ok': (0.1, 0.375, .75), 'Dk': (0.3, 0.15, .75)}      # view: (ridge, exponent, recognised-stream shrink)
SPEC_2V_OFF = {**SPEC_2V, 'Ok': (0.1, 0.375, 1.), 'Dk': (0.3, 0.15, 1.)}                                                                              # Ok / Dk off for recognised streams

def rank_projector(tsg_ts_ref, k=K_RANK):
    """tsg_ts_ref (7, 41, 41) -> Wp (7, k, 41), Uk (7, 41, k): step c."""
    w, U = np.linalg.eigh(np.asarray(tsg_ts_ref, np.float64)); Uk = U[..., -k:]; return np.swapaxes(Uk / np.sqrt(w[..., None, -k:]), -1, -2), Uk

def rank_view(window, tsg_ts_ref, tsg_pool_sd, sfreq=120.0, k=K_RANK, proj=None):
    """one raw window (41, 480) -> {'Ok': (5740,), 'Dk': (287,)}: steps a-h.  proj = rank_projector(tsg_ts_ref, k) if precomputed."""
    from track2 import proteus_submission as sub
    Wp, Uk = proj or rank_projector(tsg_ts_ref, k); C = sub.band_covs(np.asarray(window, np.float64)[None], sfreq)[0]                 # a
    T = Uk @ sub.spd_fn(Wp @ C @ np.swapaxes(Wp, -1, -2), np.log) @ np.swapaxes(Uk, -1, -2)                                         # d, e   (7, 41, 41)
    iu, wts = sub._upper(T.shape[-1]); z = (T[:, iu[0], iu[1]] * wts).reshape(-1) / np.asarray(tsg_pool_sd, np.float64).reshape(-1)   # f, g
    dg = sub._tri_mask(z.size, len(sub.TS_BANDS), 'diag'); return {'Ok': z[~dg], 'Dk': z[dg]}                                           # h

def two_view_wmap(wmap):
    """the population metric of the fit {O, D, E: (V, a)} -> the same with the rank-k heads sharing the maps of O and D."""
    return {**wmap, 'Ok': wmap['O'], 'Dk': wmap['D']}

def make_heads(bal_step, wmap, spec=SPEC_2V, **kw):
    return RobustHeadsV27(bal_step=bal_step, **dict(RECOMMENDED_11B, **kw), spec=spec, wmap=two_view_wmap(wmap) if wmap else None)


if __name__ == '__main__':
    import time
    import track2.insession_r6_bed
    from track2 import proteus_submission as sub
    from track2.insession_stream8 import XSPEC
    from track2.insession_r11_lib import sessions
    from track2.insession_r12_pop import own
    from track2.insession_r13_metric import metric
    from track2.insession_r13_lib import _loc
    from track2.insession_r15_engine import engine15, REC15, V22
    from track2.insession_r15_feats import data, fold_rows, grams, grams_m, rank_tangent, covs, stats
    X, meta, ch, sf = data(); XS0 = {k: (l, a, '') for k, (l, a, n) in XSPEC.items()}; sur = lambda G: (lambda ev, U: U * np.sqrt(np.maximum(ev, 0)))(*np.linalg.eigh(G))
    spec_e = {**{v: (l, a) for v, (l, a) in V22.items()}, 'O': (0.1, 0.375), 'D': (0.3, 0.15), 'Ok': (0.1, 0.375), 'Dk': (0.3, 0.15)}; KEEP = ('O', 'D', 'Ok', 'Dk')
    # (i) the feature function against the round-15 feature code and against the package's ts_features
    tr, te, W = fold_rows('LOSO-P03'); proj = rank_projector(W['tsg_ts_ref']); f = [rank_view(np.asarray(X[g], np.float64), W['tsg_ts_ref'], W['tsg_pool_sd'], sf, proj=proj) for g in te[:6]]
    ref = rank_tangent(np.asarray(covs('ts')[te[:6]]), stats('LOSO-P03')['ts'], K_RANK) / W['tsg_pool_sd'][0]; dg = sub._tri_mask(ref.shape[1], 7, 'diag')
    f41 = rank_view(np.asarray(X[te[0]], np.float64), W['tsg_ts_ref'], W['tsg_pool_sd'], sf, k=41); t41 = sub.ts_features(sub.band_covs(np.asarray(X[te[:1]], np.float64), sf), sub.spd_fn(W['tsg_ts_ref'], lambda x: 1 / np.sqrt(x)))[0] / W['tsg_pool_sd'][0]
    print('rank_view vs insession_r15_feats.rank_tangent (the code behind the tables): max difference %.1e;  rank_view(k = 41) vs the package tsg head inputs: %.1e' % (
        max(np.abs(np.concatenate([a_['Ok'] for a_ in f]) - ref[:, ~dg].ravel()).max(), np.abs(np.concatenate([a_['Dk'] for a_ in f]) - ref[:, dg].ravel()).max()), max(np.abs(f41['Ok'] - t41[~dg]).max(), np.abs(f41['Dk'] - t41[dg]).max())))
    # (ii) strangers: real head inputs (O, D, E of the held-out person, Ok / Dk from rank_view), metric fitted on the other nine people
    worst = 0.0; tt = {'v27m': [], 'two-view': [], 'feat': []}
    for P, mode, seed in (('P03', 'shuffle', 2), ('P10', 'chrono', 0), ('P07', 'runshuffle', 1), ('P05', 'task', 0)):
        fold = 'LOSO-' + P; Zo = own(P); M = metric(P, 32, 10.0); tr, te, W = fold_rows(fold); proj = rank_projector(W['tsg_ts_ref']); zg = grams(fold); zm = grams_m(fold)
        for s in sessions(fold, mode, seed, light=True)[:1]:
            loc = _loc(P, s['rows']); n = len(loc); ix = np.ix_(loc, loc); F = {v: sur(s['G'][v]) for v in ('A', 'S', 'osc', 'sh', 'slow')}; cs_ = np.sqrt(n / s['nS']); Fk = []
            for g in s['rows']: t0 = time.perf_counter(); Fk.append(rank_view(np.asarray(X[g], np.float64), W['tsg_ts_ref'], W['tsg_pool_sd'], sf, proj=proj)); tt['feat'].append(time.perf_counter() - t0)
            s2 = dict(s, G=dict(s['G'], D=Zo['D'][loc] @ Zo['D'][loc].T, Ok=zm['Om20'][ix], Dk=zm['Dm20'][ix]))          # the detector's D: the un-mapped head input of the same features
            eng = engine15(s2, **dict(REC15, spec=spec_e, keep=KEEP, gmix=dict(G={'O': zm['Om41'][ix], 'D': zm['Dm41'][ix], 'E': zm['Em'][ix]}, w=1.0)))[0]
            for nm, h in (('v27m', RobustHeadsV27(**dict(RECOMMENDED_11B, xspec=XS0), wmap=M)), ('two-view', make_heads(0.05, M, xspec=XS0))):
                o = []
                for i in range(n):
                    fe = {'O': Zo['O'][loc[i]], 'D': Zo['D'][loc[i]], 'A': F['A'][i], 'E': Zo['E'][loc[i]], **Fk[i]}; t0 = time.perf_counter()
                    o.append(h.step(fe if nm == 'two-view' else {v: fe[v] for v in 'ODAE'}, F['S'][i] * cs_, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in ('osc', 'sh', 'slow')})); tt[nm].append(time.perf_counter() - t0)
                if nm == 'two-view': worst = max(worst, float(np.abs(np.array(o) - eng).max()))
        print(fold, mode, seed, 'max |RobustHeadsV27(RECOMMENDED_11B, spec=SPEC_2V, wmap) on real head inputs - round-15 engine (two-view heads + population metric)| so far %.1e' % worst, flush=True)
    # (iii) recognised splits (gate active): the same class without wmap on vectors that reproduce the mapped Gram matrices, against the engine
    worst_k = 0.0
    for fold, mode, seed in (('S1k2', 'shuffle', 0), ('S1k3', 'runshuffle', 1), ('S1k2', 'chrono', 0)):
        zm = grams_m(fold); pos = {g: i for i, g in enumerate(zm['rows'])}
        for s in sessions(fold, mode, seed, light=True)[:2]:
            loc = np.array([pos[g] for g in s['rows']]); ix = np.ix_(loc, loc); n = len(loc); s2 = dict(s, G=dict(s['G'], O=zm['Om41'][ix], E=zm['Em'][ix], Ok=zm['Om20'][ix], Dk=zm['Dm20'][ix], Dm=zm['Dm41'][ix]))
            eng = engine15(s2, **dict(REC15, spec=spec_e, keep=KEEP, gmix=dict(G={'D': zm['Dm41'][ix]}, w=1.0)))[0]; F = {v: sur(s2['G'][v]) for v in ('O', 'D', 'Dm', 'A', 'E', 'Ok', 'Dk', 'S', 'osc', 'sh', 'slow')}; cs_, cd = np.sqrt(n / s['nS']), np.sqrt(n / s['nD'])
            class H(RobustHeadsV27):          # test double: the head kernel of D from the mapped vectors, the detector from the recorded D (the class does this itself when wmap is given)
                def step(self, feats, *a, **k):
                    class Fd(dict):
                        first = True
                        def __getitem__(s_, key):
                            if key == 'D' and s_.first: s_.first = False; return feats['D']
                            return feats['Dm'] if key == 'D' else dict.__getitem__(s_, key)
                    return super().step(Fd(feats), *a, **k)
            h = H(**dict(RECOMMENDED_11B, xspec=XS0), spec=SPEC_2V)
            o = np.array([h.step({**{v: F[v][i] for v in ('O', 'A', 'E', 'Ok', 'Dk', 'Dm')}, 'D': F['D'][i] * cd}, F['S'][i] * cs_, s['p'][i], s['teachers']['t3'][i], s['gate'][i], {v: F[v][i] for v in ('osc', 'sh', 'slow')}) for i in range(n)])
            worst_k = max(worst_k, float(np.abs(o - eng).max()))
        print(fold, mode, seed, '(mean gate %.2f) max |class - engine| on recognised streams so far %.1e' % (float(np.mean(s['gate'])), worst_k), flush=True)
    print('time per window, one CPU thread: rank_view (band covariances + rank-20 view) %.2f ms;  heads step v27m %.2f ms -> two-view %.2f ms' % (1e3 * np.mean(tt['feat']), 1e3 * np.mean(tt['v27m']), 1e3 * np.mean(tt['two-view'])))
