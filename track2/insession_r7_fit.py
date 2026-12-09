"""Round 7: FIT VARIANTS of the classical heads (pooled head and per-person heads of every view), built from the package's own building blocks
(proteus_package.raw_features / _fit_lr, proteus_stream.causal_center) without editing the package.  Only the centring of the TRAINING sessions
before the logistic regressions changes; router, references, priors and the in-session statistics are taken from the base fit.
  ema      package default: causal running-mean re-centring of each training session in worker (chronological) order, k0 / min_step of the configuration
  cum      cumulative running mean (min_step 0) in chronological order
  sess     each training session minus its own full mean
  perm2    'ema' re-centring computed under 2 random permutations of each training session (heads trained for shuffled delivery)
  mix      chronological 'ema' + 1 permuted 'ema' copy (2 x rows)
  cummix   cumulative mean in chronological order + under 1 permutation
  emastate chronological 'ema' + state-local (chronological) + state-local (1 permutation): heads for the detector blend of the two centrings
  state30  state-local centring: window minus the mean of its 30 nearest EARLIER windows in state space (38-58 Hz vector) + k0 pseudo-windows of the prior,
           chronological order;   statemix = chronological + 1 permuted copy
Folds: 'S1k2' / 'S1k3' (gated B fit of insession_r7_bed) and 'P01'..'P10' (A fit of insession_r6_bed, held-out strangers).
variant_weights(fold, name) -> full weight dict (cached: .cache/track2/bed/fitv-<fold>-<name>.npz holds the changed arrays).
  python -m track2.insession_r7_fit S1k2 S1k3 [P01 ...]"""
import json, os, sys, time
import numpy as np
from track2.insession_r6_bed import ROOT, BED, VIEWS, data, fit_fold
from track2 import insession_r7_bed as kb
NAMES = ('ema', 'cum', 'sess', 'perm2', 'mix', 'cummix', 'state30', 'statemix', 'emastate', 'ema2', 'perm4')

def base_fit(fold):
    X, meta, ch, sf = data()
    if fold in kb.SPLITS:
        W = kb.fit_split(fold); te = np.zeros(len(meta['y']), bool); te[kb.test_rows(fold)] = True; return W, np.flatnonzero(~te)
    return fit_fold(fold), np.flatnonzero(meta['subject'] != fold)

def state_center(F, S, seg, prior, k0, K):
    out = np.empty_like(F); start = 0; n = len(F)
    for i in range(n):
        if i == 0 or seg[i] != seg[i - 1]: start = i
        m = i - start
        if m <= K: nb = np.arange(start, i)
        else: d = ((S[start:i] - S[i]) ** 2).sum(1); nb = start + np.argpartition(d, K - 1)[:K]
        out[i] = F[i] - (k0 * prior + F[i] + F[nb].sum(0)) / (k0 + 1 + len(nb))
    return out

def state_vectors(W, Xr, sf):
    from track2 import proteus_submission as sub
    cs = np.concatenate([sub.band_covs(Xr[i:i + 128], sf, sub.STATE_BAND)[:, 0] for i in range(0, len(Xr), 128)]); isq = W['state_ref_isqrt']; cu, wts = sub._upper(cs.shape[-1])
    return sub.spd_fn(isq @ cs @ isq, np.log)[:, cu[0], cu[1]] * wts / W['state_sd']

def build(fold, names=NAMES):
    todo = [n for n in names if not os.path.exists(f'{BED}/fitv-{fold}-{n}.npz')]
    if not todo: return
    from track2 import proteus_package as pk
    from track2.proteus_stream import causal_center, order_key
    X, meta, ch, sf = data(); W, idx = base_fit(fold); cfg = json.loads(str(W['config_json'])); k0, ms, C = cfg['k0'], cfg['min_step'], cfg['fit']['C_head']
    order = order_key(meta); m = np.zeros(len(meta['y']), bool); m[idx] = True; itr = order[m[order]]; sub_, y = meta['subject'][itr], meta['y'][itr]; people = sorted(np.unique(sub_))
    seg = np.char.add(np.char.add(sub_, '|'), meta['session'][itr]); t0 = time.time()
    F = pk.raw_features(X[itr], sf, VIEWS, {v: W[f'{v}_ts_ref'] for v in VIEWS if f'{v}_ts_ref' in W}); S = state_vectors(W, np.asarray(X[itr], np.float64), sf)
    rng = np.random.default_rng(12345); perms = []
    for _ in range(4):          # permutation of each training session's windows (sessions stay contiguous)
        p = np.concatenate([rng.permutation(np.flatnonzero(seg == s)) for s in dict.fromkeys(seg.tolist())]); perms.append(p)
    print(f'[fitv] {fold}: features {time.time() - t0:.0f}s, {len(itr)} training windows', flush=True)
    for name in todo:
        t0 = time.time(); out = {}
        for b in VIEWS:
            prior = W[f'{b}_prior']; Fb = F[b]
            def cen(o, mode):
                if mode == 'ema': return causal_center(Fb[o], seg[o], prior, k0, ms)
                if mode == 'cum': return causal_center(Fb[o], seg[o], prior, k0, 0.)
                if mode == 'state': return state_center(Fb[o], S[o], seg[o], prior, k0, 30)
            ident = np.arange(len(itr))
            if name == 'ema': parts = [(ident, cen(ident, 'ema'))]
            elif name == 'cum': parts = [(ident, cen(ident, 'cum'))]
            elif name == 'sess':
                Fc = Fb.copy()
                for s in np.unique(seg): Fc[seg == s] -= Fb[seg == s].mean(0)
                parts = [(ident, Fc)]
            elif name == 'perm2': parts = [(p, cen(p, 'ema')) for p in perms[:2]]
            elif name == 'perm4': parts = [(p, cen(p, 'ema')) for p in perms]
            elif name == 'ema2': parts = [(ident, cen(ident, 'ema'))] * 2          # control: the same rows twice (regularisation halved, no permutation)
            elif name == 'mix': parts = [(ident, cen(ident, 'ema')), (perms[0], cen(perms[0], 'ema'))]
            elif name == 'cummix': parts = [(ident, cen(ident, 'cum')), (perms[0], cen(perms[0], 'cum'))]
            elif name == 'state30': parts = [(ident, cen(ident, 'state'))]
            elif name == 'statemix': parts = [(ident, cen(ident, 'state')), (perms[0], cen(perms[0], 'state'))]
            elif name == 'emastate': parts = [(ident, cen(ident, 'ema')), (ident, cen(ident, 'state')), (perms[0], cen(perms[0], 'state'))]
            Fc = np.concatenate([f for _, f in parts]); yy = np.concatenate([y[o] for o, _ in parts]); ss = np.concatenate([sub_[o] for o, _ in parts])
            mu, sd, coef, b0 = pk._fit_lr(Fc, yy, C); out[f'{b}_pool_mu'], out[f'{b}_pool_sd'], out[f'{b}_pool_coef'], out[f'{b}_pool_b'] = mu[None], sd[None], coef[None], b0[None]
            heads = [pk._fit_lr(Fc[ss == s], yy[ss == s], C) for s in people]
            for j, k in enumerate(('mu', 'sd', 'coef', 'b')): out[f'{b}_head_{k}'] = np.stack([h[j] for h in heads])
        if name == 'ema': print(f'[fitv] {fold} ema: max |refit - package fit| = %.2e' % max(float(np.abs(out[k] - W[k]).max()) for k in out), flush=True)
        tmp = f'{BED}/fitv-{fold}-{name}.{os.getpid()}.npz'; np.savez(tmp, **{k: v.astype(np.float64) for k, v in out.items()}); os.replace(tmp, f'{BED}/fitv-{fold}-{name}.npz')
        print(f'[fitv] {fold} {name}: {time.time() - t0:.0f}s', flush=True)

_VW = {}
def variant_weights(fold, name):
    if (fold, name) not in _VW:
        W = dict(base_fit(fold)[0])
        if name != 'pkg':
            with np.load(f'{BED}/fitv-{fold}-{name}.npz') as z: W.update({k: z[k] for k in z.files})
        _VW[(fold, name)] = W
    return _VW[(fold, name)]

if __name__ == '__main__':
    names = tuple(os.environ.get('R7_NAMES', ','.join(NAMES)).split(','))
    for f in sys.argv[1:]: build(f, names)
