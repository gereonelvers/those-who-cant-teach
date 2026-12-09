"""Round 15 features: RANK-REDUCED covariance views (fresh-eyes review 3, lead 1) and a SLOW-BAND covariance view (lead 3), per honest fold.

rank-k tangent view of a set of band covariances C_b (the package's own band_covs / aug_covs, unchanged):
    R_b = the fold's reference of band b (Riemannian mean of the TRAINING windows; the package's `tsg_ts_ref` / `aug_ref_isqrt`)
    R_b = U diag(w) U',   W_b = diag(w_k ** -0.5) U_k'        (k x c: the top-k principal directions of the reference, whitened)
    f   = upper triangle of log(W_b C_b W_b'), off-diagonal entries x sqrt(2), bands concatenated        (B k (k + 1) / 2 numbers)
  k = c gives the package's own view (log(R^-1/2 C R^-1/2) up to a rotation that leaves the Gram matrix unchanged).
  Head inputs as in the package: 'O' = off-diagonal entries, 'D' = diagonal entries of the 7-band view; 'A' = off-diagonal entries of the
  delay-embedded 3-band view (82-dimensional covariances); each coordinate divided by its standard deviation over the training windows (each
  training session centred on its own mean; the package divides by the sd of the causally centred training features) or left unscaled ('u').
slow view 'W': band_covs of the 0.3-4 Hz band (same shrinkage), reference = Riemannian mean of the training windows, rank ks, all entries.
Everything a fold uses (reference, projector, scaling) comes from the fold's training rows only: LOSO-<P> = the other nine people;
S1k2 / S1k3 = everything except the tested later sessions (as the split's package).
  grams(fold) -> {'rows', 'O<k>', 'D<k>', 'O<k>u', 'D<k>u', 'A<kA>', 'W<ks>', 'Ob', 'Db', 'Ab'}  Gram matrices of the fold's test windows
  python -m track2.insession_r15_feats            builds all caches (.cache/track2/r15)"""
import os, sys, time
import numpy as np
import track2.insession_r6_bed          # puts the vendored harness on sys.path (proteus_submission imports benchmark_utils)
ROOT = '/tmp/pnpl-track2/eeg-foundation-challenge'; C15 = ROOT + '/.cache/track2/r15'; os.makedirs(C15, exist_ok=True)
KS = (12, 16, 20, 24, 28, 41); KA = (24, 40, 56, 82); KW = (12, 20, 41); SLOW = ((0.3, 4.0),)
PEOPLE = [f'P{i:02d}' for i in range(1, 11)]; FOLDS = [f'LOSO-{p}' for p in PEOPLE]; KNOWN = ['S1k2', 'S1k3']

def data():
    from track2.insession_r6_bed import data as d
    return d()

def covs(kind):
    """band covariances of every released window: 'ts' (n, 7, 41, 41) float64, 'aug' (n, 3, 82, 82) float32, 'slow' (n, 1, 41, 41) float64 (memory-mapped)."""
    fp = f'{C15}/covs-{kind}.npy'
    if not os.path.exists(fp):
        from track2 import proteus_submission as sub
        X, meta, ch, sf = data(); n = len(meta['y']); fn = {'ts': lambda x: sub.band_covs(x, sf), 'aug': lambda x: sub.aug_covs(x, sf).astype(np.float32), 'slow': lambda x: sub.band_covs(x, sf, SLOW)}[kind]
        out = np.concatenate([fn(np.asarray(X[i:i + 128], np.float64)) for i in range(0, n, 128)]); np.save(fp + '.tmp.npy', out); os.replace(fp + '.tmp.npy', fp)
    return np.load(fp, mmap_mode='r')

def projector(ref, k):
    """ref (B, c, c) SPD -> (B, k, c): top-k principal directions of each band's reference, whitened."""
    w, U = np.linalg.eigh(ref); return np.swapaxes(U[..., -k:] / np.sqrt(w[..., None, -k:]), -1, -2)

def rank_ts(C, Wp):
    """C (n, B, c, c), Wp (B, k, c) -> tangent features (n, B, k (k + 1) / 2) and the mask of the diagonal entries."""
    k = Wp.shape[1]; iu = np.triu_indices(k); wts = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)); out = np.empty((len(C), len(Wp), len(iu[0])))
    for b in range(len(Wp)):
        for s in range(0, len(C), 256):
            S = Wp[b] @ np.asarray(C[s:s + 256, b], np.float64) @ Wp[b].T; w, V = np.linalg.eigh(S); out[s:s + 256, b] = ((V * np.log(np.maximum(w, 1e-12))[:, None, :]) @ np.swapaxes(V, -1, -2))[:, iu[0], iu[1]] * wts
    return out.reshape(len(C), -1), np.tile(iu[0] == iu[1], len(Wp))

def fold_rows(fold):
    """(training rows, test rows in canonical order, package weights of the fold's classical fit)"""
    from track2.insession_r7_fit import variant_weights
    X, meta, ch, sf = data()
    if fold in KNOWN:
        from track2 import insession_r7_bed as kb
        te = kb.test_rows(fold); m = np.ones(len(meta['y']), bool); m[te] = False; return np.flatnonzero(m), te, variant_weights(fold, 'perm2')
    P = fold[5:]; return np.flatnonzero(meta['subject'] != P), np.flatnonzero(meta['subject'] == P), variant_weights(P, 'perm2')

def _sd(F, seg):
    Fc = F.copy()
    for s in np.unique(seg): Fc[seg == s] -= Fc[seg == s].mean(0)
    sd = Fc.std(0); return np.where(sd > 0, sd, 1.0)

def stats(fold):
    """what a package would store for the fold: references per view (from the training rows only)."""
    fp = f'{C15}/ref-{fold}.npz'
    if not os.path.exists(fp):
        from track2.proteus_package import riemann_mean
        from track2 import proteus_submission as sub
        tr, te, W = fold_rows(fold); aug_ref = sub.spd_fn(W['aug_ref_isqrt'], lambda x: 1.0 / x ** 2); slow_ref = riemann_mean(np.asarray(covs('slow')[tr], np.float64))
        np.savez(fp + '.tmp.npz', ts=W['tsg_ts_ref'], aug=aug_ref, slow=slow_ref); os.replace(fp + '.tmp.npz', fp)
    return dict(np.load(fp))

def grams(fold):
    fp = f'{C15}/grams-{fold}.npz'
    if not os.path.exists(fp):
        X, meta, ch, sf = data(); tr, te, W = fold_rows(fold); R = stats(fold); seg = np.array([f'{a}|{b}' for a, b in zip(meta['subject'][tr], meta['session'][tr])]); out = dict(rows=te); t0 = time.time()
        from track2 import proteus_submission as sub
        def add(tag, C, ref, k, parts, unscaled=False):
            Wp = projector(ref, k); Ftr, dg = rank_ts(C[tr] if not isinstance(C, np.memmap) else np.asarray(C[tr]), Wp); Fte, _ = rank_ts(np.asarray(C[te]), Wp); sd = _sd(Ftr, seg)
            for nm, m in parts(dg).items():
                Z = Fte[:, m] / sd[m]; out[f'{nm}{tag}'] = Z @ Z.T
                if unscaled: out[f'{nm}{tag}u'] = Fte[:, m] @ Fte[:, m].T
        for k in KS: add(str(k), covs('ts'), R['ts'], k, lambda dg: {'O': ~dg, 'D': dg}, unscaled=k in (16, 20, 41))
        for k in KA: add(str(k), covs('aug'), R['aug'], k, lambda dg: {'A': ~dg})
        for k in KW: add(str(k), covs('slow'), R['slow'], k, lambda dg: {'W': np.ones(len(dg), bool)})
        # the package's own head inputs from the same covariances (control: must reproduce the recorded Gram matrices)
        isq = sub.spd_fn(W['tsg_ts_ref'], lambda x: 1.0 / np.sqrt(x)); T = sub.ts_features(np.asarray(covs('ts')[te]), isq) / W['tsg_pool_sd'][0]; dg = sub._tri_mask(T.shape[1], 7, 'diag'); out['Ob'] = T[:, ~dg] @ T[:, ~dg].T; out['Db'] = T[:, dg] @ T[:, dg].T
        Ca = np.asarray(covs('aug')[te], np.float64); iu, wts = sub._upper(82); Ta = (sub.spd_fn(W['aug_ref_isqrt'] @ Ca @ W['aug_ref_isqrt'], np.log)[..., iu[0], iu[1]] * wts).reshape(len(te), -1) / W['aug_sd']; da = sub._tri_mask(Ta.shape[1], 3, 'diag'); out['Ab'] = Ta[:, ~da] @ Ta[:, ~da].T
        np.savez(fp + '.tmp.npz', **out); os.replace(fp + '.tmp.npz', fp); print(f'[r15 feats] {fold}: {len(te)} test windows, {time.time() - t0:.0f}s', flush=True)
    return np.load(fp)

def rank_tangent(C, ref, k):
    """REFERENCE FEATURE FUNCTION of round 15.  C (n, B, c, c) band covariances of the windows (proteus_submission.band_covs / aug_covs, unchanged),
    ref (B, c, c) the package's reference of each band (`tsg_ts_ref`; for the delay-embedded view the inverse square of `aug_ref_isqrt`), k the rank.
        ref_b = U diag(w) U';  U_k, w_k = its k largest eigen-pairs;  W_b = diag(w_k ** -0.5) U_k'
        L_b   = U_k log(W_b C_b W_b') U_k'                    (c x c, rank k: the tangent vector at the reference, restricted to the top-k subspace)
    -> (n, B c (c + 1) / 2): upper triangles of L_b, off-diagonal entries x sqrt(2), bands concatenated: the layout of proteus_submission.ts_features,
    so the package's per-coordinate scaling (`tsg_pool_sd`, `aug_sd`) and its off-diagonal / diagonal split apply unchanged.  k = c returns
    ts_features(C, ref ** -0.5) exactly.  No new fitted statistic: only k."""
    w, U = np.linalg.eigh(ref); Uk = U[..., -k:]; Wp = np.swapaxes(Uk / np.sqrt(w[..., None, -k:]), -1, -2); c = ref.shape[-1]; iu = np.triu_indices(c); wts = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)); F = np.empty((len(C), len(ref), len(iu[0])))
    for b in range(len(ref)):
        for s_ in range(0, len(C), 128):
            S = Wp[b] @ np.asarray(C[s_:s_ + 128, b], np.float64) @ Wp[b].T; e, V = np.linalg.eigh(S); L = Uk[b] @ ((V * np.log(np.maximum(e, 1e-12))[:, None, :]) @ np.swapaxes(V, -1, -2)) @ Uk[b].T; F[s_:s_ + 128, b] = L[:, iu[0], iu[1]] * wts
    return F.reshape(len(C), -1)

def grams_c(fold):
    """the same rank-k views expressed in the CHANNEL basis of the package's view, so that the package's own per-coordinate scaling and its
    off-diagonal / diagonal split apply:   f = upper triangle of U_k log(W_b C_b W_b') U_k'   (41 x 41 per band; k = 41 is exactly the package's
    log(R^-1/2 C R^-1/2)).  Keys: 'Oc<k>', 'Dc<k>' (divided by the package's tsg_pool_sd), 'Ocs<k>', 'Dcs<k>' (divided by the sd of the session-
    centred training features of that rank), 'Ac<k>' (delay-embedded view, divided by the package's aug_sd)."""
    fp = f'{C15}/gramsc-{fold}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_submission as sub
        X, meta, ch, sf = data(); tr, te, W = fold_rows(fold); R = stats(fold); seg = np.array([f'{a}|{b}' for a, b in zip(meta['subject'][tr], meta['session'][tr])]); out = dict(rows=te); t0 = time.time()
        chan = rank_tangent
        dg = sub._tri_mask(W['tsg_prior'].size, 7, 'diag'); Cts = covs('ts'); Cte = np.asarray(Cts[te])
        for k in KS:
            F = chan(Cte, R['ts'], k); Z = F / W['tsg_pool_sd'][0]; out[f'Oc{k}'] = Z[:, ~dg] @ Z[:, ~dg].T; out[f'Dc{k}'] = Z[:, dg] @ Z[:, dg].T
            if k in (20, 41): sd = _sd(chan(np.asarray(Cts[tr]), R['ts'], k), seg); Z = F / sd; out[f'Ocs{k}'] = Z[:, ~dg] @ Z[:, ~dg].T; out[f'Dcs{k}'] = Z[:, dg] @ Z[:, dg].T
        da = sub._tri_mask(W['aug_prior'].size, 3, 'diag'); Ca = np.asarray(covs('aug')[te], np.float64)
        for k in KA[:3]: Z = chan(Ca, R['aug'], k) / W['aug_sd']; out[f'Ac{k}'] = Z[:, ~da] @ Z[:, ~da].T
        np.savez(fp + '.tmp.npz', **out); os.replace(fp + '.tmp.npz', fp); print(f'[r15 feats, channel basis] {fold}: {time.time() - t0:.0f}s', flush=True)
    return np.load(fp)

def grams_w(fold):
    """slow-band (0.3-4 Hz) covariance view in the same layout as the package's tangent views: rank_tangent at the fold's slow-band reference,
    every coordinate divided by the sd of the FULL-rank view over the session-centred training windows (the analogue of tsg_pool_sd; a rank-
    specific sd is worse, see the O / D controls).  Keys 'Wc<k>' (all entries), 'WOc<k>' / 'WDc<k>' (off-diagonal / diagonal entries)."""
    fp = f'{C15}/gramsw-{fold}.npz'
    if not os.path.exists(fp):
        X, meta, ch, sf = data(); tr, te, W = fold_rows(fold); R = stats(fold); seg = np.array([f'{a}|{b}' for a, b in zip(meta['subject'][tr], meta['session'][tr])]); out = dict(rows=te); C = covs('slow')
        sd = _sd(rank_tangent(np.asarray(C[tr]), R['slow'], 41), seg); iu = np.triu_indices(41); dg = iu[0] == iu[1]
        for k in (12, 16, 20, 28, 41): Z = rank_tangent(np.asarray(C[te]), R['slow'], k) / sd; out[f'Wc{k}'] = Z @ Z.T; out[f'WOc{k}'] = Z[:, ~dg] @ Z[:, ~dg].T; out[f'WDc{k}'] = Z[:, dg] @ Z[:, dg].T
        np.savez(fp + '.tmp.npz', sd=sd, **out); os.replace(fp + '.tmp.npz', fp)
    return np.load(fp)

def grams_m(fold):
    """COMBINATION with round 13's population metric (track2/insession_r13_metric: head inputs z -> z - V (a * V'z), V = top 32 eigen-directions of the
    within-class, within-session scatter of the other nine people's package head inputs).  Stranger folds only.  Keys 'Om<k>', 'Dm<k>' (rank-k
    channel-basis view / tsg_pool_sd, then the metric of the O / D view), 'Em' (slow time course with its metric)."""
    fp = f'{C15}/gramsm-{fold}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_submission as sub
        from track2.insession_r13_metric import metric, apply_metric
        from track2.insession_r12_pop import own
        tr, te, W = fold_rows(fold); R = stats(fold); dg = sub._tri_mask(W['tsg_prior'].size, 7, 'diag'); Cte = np.asarray(covs('ts')[te]); out = dict(rows=te); X, meta, ch, sf = data()
        erp = lambda rows: np.concatenate([sub.erp_features(np.asarray(X[rows[i:i + 128]], np.float64), sf) for i in range(0, len(rows), 128)]) / W['erp_pool_sd'][0]
        if fold in KNOWN:      # recognised splits: the metric is fitted on everything the split's package is fitted on (the tested person's released session(s) included)
            from track2.insession_r13_metric import fit_metric
            Ttr = rank_tangent(np.asarray(covs('ts')[tr]), R['ts'], 41) / W['tsg_pool_sd'][0]; g = np.unique(np.array([f'{a}|{b}|{y}' for a, b, y in zip(meta['subject'][tr], meta['session'][tr], meta['y'][tr])]), return_inverse=True)[1]
            M = fit_metric(dict(O=Ttr[:, ~dg], D=Ttr[:, dg], E=erp(tr)), g, 32, 10.0); Ete = erp(te)
        else: M = metric(fold[5:], 32, 10.0); Ete = own(fold[5:])['E']
        mp = lambda Z, v: Z - (Z @ M[v][0].astype(np.float64)) * M[v][1] @ M[v][0].T.astype(np.float64)
        for k in (20, 24, 41): F = rank_tangent(Cte, R['ts'], k) / W['tsg_pool_sd'][0]; Zo = mp(F[:, ~dg], 'O'); Zd = mp(F[:, dg], 'D'); out[f'Om{k}'] = Zo @ Zo.T; out[f'Dm{k}'] = Zd @ Zd.T
        Ze = mp(Ete, 'E'); out['Em'] = Ze @ Ze.T
        np.savez(fp + '.tmp.npz', **out); os.replace(fp + '.tmp.npz', fp)
    return np.load(fp)

def _b(f): grams(f)
def _bm(f): grams_m(f)
def _bw(f): grams_w(f)
def _bc(f): grams_c(f)

if __name__ == '__main__':
    from multiprocessing import Pool
    for k in ('ts', 'aug', 'slow'): print(k, covs(k).shape, flush=True)
    C = np.asarray(covs('ts')[:2655]); t = 480 * 4 / 120.0
    print('eigenvalues at the shrinkage floor (within 1e-6 relative of the smallest), median per band:', [int(np.median((np.linalg.eigvalsh(C[::7, b]) < np.linalg.eigvalsh(C[::7, b])[:, :1] * (1 + 1e-6)).sum(1))) for b in range(7)])
    with Pool(int(os.environ.get('R15_PROCS', 3))) as pool: pool.map(_b, sys.argv[1:] or FOLDS + KNOWN); pool.map(_bc, sys.argv[1:] or FOLDS + KNOWN); pool.map(_bw, sys.argv[1:] or FOLDS + KNOWN)
    from track2.insession_r11_lib import sessions
    for f in ('LOSO-P03', 'LOSO-P10', 'S1k2'):
        z = grams(f); s = sessions(f, 'shuffle', 0, light=True)[0]; pos = {g: i for i, g in enumerate(z['rows'])}; loc = np.array([pos[g] for g in s['rows']]); ix = np.ix_(loc, loc)
        zc = grams_c(f); print(f, 'channel-basis rank 41 with the package scaling vs the recomputed package view: max relative difference', {v: '%.1e' % (np.abs(zc[v + 'c41'] - z[v + 'b']).max() / np.abs(z[v + 'b']).max()) for v in 'OD'})
        print(f, 'own recomputation vs the recorded Gram matrices of the real package: max relative difference', {v: '%.1e' % (np.abs(z[v + 'b'][ix] - s['G'][v]).max() / np.abs(s['G'][v]).max()) for v in 'ODA'}, '| rank 41 (rotated basis, other scaling) correlation with O: %.4f' % np.corrcoef(z['O41u'][ix].ravel(), s['G']['O'].ravel())[0, 1])
