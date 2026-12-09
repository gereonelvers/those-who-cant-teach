"""Round 10 library: DECOMPOSED ten-stranger bed (same folds, fits, teacher and orders as insession_r6_bed / insession_r8_bed, v22 design).

The in-session heads do not feed back into the package, so one pass of the real package per (person, order) yields everything the heads consume:
  static(P)        stateless per-window inputs of RobustHeads, recorded from the real StreamModel (variant_weights(P, 'perm2'), "A" run-time settings):
                   Gram matrices of O / D (tsg off-diagonal / diagonal), A (delay-embedded, off-diagonal), E (erp) and the state vector, per person.
  dyn(P, order)    order-dependent inputs recorded from the real StreamModel in the delivered order: p_pkg (blend before balancing) and tri3's
                   causal posterior (PopBranch.step_raw); plus the causal tri3 stream posteriors.
  retro(P, order)  RETROSPECTIVE teacher: R[t, i] = tri3 posterior of delivered window i <= t when aligned with the session whitener available at
                   step t (CausalEA state after t + 1 windows), all four outputs (osc, sh, slow, fused).  R[t, t] is the causal posterior.
Everything is label-free and causal; labels are used for scoring and for the ORACLE variants only.
  python -m track2.insession_r10_lib static | dyn | retro | check"""
import json, os, sys, time, io, contextlib, warnings
warnings.filterwarnings('ignore')
import numpy as np
from track2.insession_r6_bed import ROOT, BED, VIEWS, PEOPLE, EASY, V19_INS, SETTINGS, data, view_feats, rows_of, pop_path, session_orders
C10 = BED + '/r10'; os.makedirs(C10, exist_ok=True)
ORDERS = {'chronological': ['chrono'], 'grouped by task': ['task'], 'random permutation': [f'random:{s}' for s in range(1, 6)], 'runs shuffled': [f'runs:{s}' for s in range(1, 6)]}
ALL_ORDERS = [o for v in ORDERS.values() for o in v]
ROBA = {**V19_INS, 'robust': True, 'state_k': 10, 'auto': True, 'z0': 2.0, 'z1': 4.0}
BINS = [(0, 12), (12, 30), (30, 60), (60, 90), (90, 130), (130, 400)]
BAL_STEP = SETTINGS['A']['bal_step']

class _Rec:
    def __init__(self, store, full): self.store, self.full = store, full
    def step(self, feats, state, p, t, known):
        self.store.append(dict(p=np.array(p, np.float64), t=np.array(t, np.float64), known=float(known), **(dict(state=np.array(state), **{k: np.array(v) for k, v in feats.items()}) if self.full else {})))
        return p

def _model(P, full, tset='a', setting='A'):
    from track2 import proteus_submission as sub
    from track2.insession_r7_fit import variant_weights
    X, meta, ch, sf = data(); W = variant_weights(P, 'perm2'); store = []
    class M(sub.StreamModel):
        def reset_state(self):
            super().reset_state(); self.co = _Rec(store, full)
    ov = dict(max_threads=1, budget_off=True, **SETTINGS[setting], insession=dict(ROBA, auto_bal_step=SETTINGS[setting]['bal_step']))
    with contextlib.redirect_stdout(io.StringIO()):
        m = M(W, dict(sfreq=sf, n_chans=len(ch), n_times=X.shape[-1], n_classes=3, device='cpu'), ov)
    m.pop = sub.PopBranch(teacher_path(P, tset), 'cpu'); m.reset_state(); return m, store, W

def teacher_path(P, tset='a'):
    if tset == 'a': return pop_path(P)
    from track2.insession_r8_bed import teacher_path as tp8
    return tp8(P, 'b')

def static(P):
    """{'rows': canonical rows of P, 'sess': session index per row, 'G_O', 'G_D', 'G_A', 'G_E', 'G_S': person-wide Gram matrices (float64)}"""
    fp = f'{C10}/static-{P}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_submission as sub
        X, meta, ch, sf = data(); F = view_feats(P); r = rows_of(P); m, store, W = _model(P, True); Fv = {v: F[v][:] for v in VIEWS}
        for i, g in enumerate(r): m.step({v: Fv[v][i] for v in VIEWS}, np.asarray(X[g], np.float64))
        Do = sub._tri_mask(W['tsg_prior'].size, len(sub.TS_BANDS), 'diag'); Ao = sub._tri_mask(W['aug_prior'].size, len(sub.AUG_BANDS), 'offdiag')
        Z = dict(O=np.array([s['tsg'][~Do] for s in store]), D=np.array([s['tsg'][Do] for s in store]), A=np.array([s['aug'][Ao] for s in store]), E=np.array([s['erp'] for s in store]), S=np.array([s['state'] for s in store]))
        ses = meta['session'][r]; out = dict(rows=r, sess=np.array([sorted(np.unique(ses)).index(s) for s in ses]), nS=np.array(Z['S'].shape[1]), nD=np.array(Z['D'].shape[1]))
        for k, z in Z.items(): z = z.astype(np.float64); out['G_' + k] = z @ z.T
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    return dict(np.load(fp))

def static_n(P):
    """person-wide Gram matrix of the state tangent vector WITHOUT the division by the training sd (same reference point, same band): 'G_N';
    also checks that the scaled version reproduces static(P)['G_S']."""
    fp = f'{C10}/static2-{P}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_submission as sub
        from track2.insession_r7_fit import variant_weights
        X, meta, ch, sf = data(); W = variant_weights(P, 'perm2'); r = rows_of(P); isq = W['state_ref_isqrt']; cu, wts = sub._upper(isq.shape[-1])
        cs = np.concatenate([sub.band_covs(np.asarray(X[r[i:i + 128]], np.float64), sf, sub.STATE_BAND)[:, 0] for i in range(0, len(r), 128)]); T = sub.spd_fn(isq @ cs @ isq, np.log)[:, cu[0], cu[1]] * wts
        Ts = T / W['state_sd']; err = float(np.abs(Ts @ Ts.T - static(P)['G_S']).max()); assert err < 1e-6 * np.abs(static(P)['G_S']).max(), err
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, G_N=T @ T.T, scale=np.array(1.0 / np.sqrt(np.mean(W['state_sd'] ** 2)))); os.replace(tmp, fp)
    return dict(np.load(fp))

def dyn(P, order, tset='a'):
    """{'rows': delivered rows (sessions concatenated), 'p': p_pkg, 't3': causal tri3 fused posterior}.  tset: teacher seed set 'a' (0-2) | 'b' (3-5),
    with a trailing 'B' for the "B-like" run-time settings of the package (k0 5, min_step 0.03, bal_step 0.05) instead of "A"."""
    fp = f'{C10}/dyn-{P}-{order.replace(":", "")}{"" if tset == "a" else "-" + tset}.npz'
    if not os.path.exists(fp):
        X, meta, ch, sf = data(); F = view_feats(P); r = rows_of(P); pos = {g: i for i, g in enumerate(r)}; m, store, W = _model(P, False, tset[0], 'B-like' if tset.endswith('B') else 'A'); Fv = {v: F[v][:] for v in VIEWS}; rows = []
        for o in session_orders(P, order):
            m.reset_state()
            for g in o: m.step({v: Fv[v][pos[g]] for v in VIEWS}, np.asarray(X[g], np.float64)); rows.append(g)
        assert max(s['known'] for s in store) == 0.0
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, rows=np.array(rows), p=np.array([s['p'] for s in store]), t3=np.array([s['t'] for s in store])); os.replace(tmp, fp)
    return dict(np.load(fp))

# ---------------------------------------------------------------- batched tri3 (== PopBranch.step per window)
def tri3_batch(pop, XA, feats=False, chunk=48, logits=False):
    """XA: (B, 41, 480) aligned windows (channel means kept) -> probs (B, 4, 3) [osc, sh, slow, fused] and optionally the head inputs."""
    import torch, torch.nn.functional as Fn
    from track2.pop_plain import T, CROP, SEG, STEP
    S = pop.S; outs = []; fo = {'osc': [], 'sh': [], 'slow': []}; zs = []
    with torch.inference_mode():
        for s0 in range(0, len(XA), chunk):
            x = torch.as_tensor(np.asarray(XA[s0:s0 + chunk], np.float32)); B = len(x); Xf = torch.fft.rfft(x, dim=-1)
            xb = torch.fft.irfft(Xf[:, None] * pop.fb[None, :, None, :], n=T, dim=-1)                       # (B, 9, 41, 480)
            h = torch.matmul(pop.osc_w[None], xb); nb, m = h.shape[1], h.shape[2] // S                       # (B, 9, S*32, 480)
            h = h.reshape(B, nb, S, m, T).permute(0, 2, 1, 3, 4).reshape(B, S, nb * m, T) + pop.osc_b[None, :, :, None]; h = Fn.silu(h)
            f = torch.stack([torch.log(torch.clamp(h[..., o:o + CROP].reshape(B, S, nb * m, SEG, CROP // SEG).var(-1), 1e-6, 1e6)).reshape(B, S, -1) for o in pop.offsets], 1)   # (B, 3, S, F)
            f_osc = f.mean(1); z_osc = torch.einsum('bcsf,skf->bcsk', f, pop.osc_head_w).mean(1) + pop.osc_head_b
            x0 = x - x.mean(-1, keepdim=True); g = Fn.conv1d(x0, pop.sh_w, pop.sh_b); L = CROP - pop.sh_w.shape[-1] + 1
            f = torch.stack([torch.log(torch.clamp(Fn.avg_pool1d(g[:, :, o:o + L] ** 2, 36, 7), min=1e-6)).reshape(B, S, -1) for o in pop.offsets], 1)
            f_sh = f.mean(1); z_sh = torch.einsum('bcsf,skf->bcsk', f, pop.sh_head_w).mean(1) + pop.sh_head_b
            xs = torch.fft.irfft(Xf * pop.lp, n=T, dim=-1)[:, :, ::STEP]
            f = Fn.avg_pool1d((torch.matmul(pop.slow_w[None], xs[:, None]) + pop.slow_b[None, :, :, None]).reshape(B * S, pop.slow_w.shape[1], -1), 2).reshape(B, S, -1)
            z_slow = torch.einsum('bsf,skf->bsk', f, pop.slow_head_w) + pop.slow_head_b
            p = [torch.softmax(z, -1) for z in (z_osc, z_sh, z_slow)]; fused = sum(w * q for w, q in zip(pop.stream_w, p)) / pop.wsum
            outs.append(torch.stack([q.mean(1) for q in p] + [fused.mean(1)], 1).numpy())
            if logits: zs.append(torch.stack([z_osc, z_sh, z_slow], 2).numpy())                         # (B, S, 3 streams, 3 classes)
            if feats: fo['osc'].append(f_osc.reshape(B, -1).numpy()); fo['sh'].append(f_sh.reshape(B, -1).numpy()); fo['slow'].append(f.reshape(B, -1).numpy())
    P = np.concatenate(outs)
    if logits: return P, np.concatenate(zs)
    return (P, {k: np.concatenate(v) for k, v in fo.items()}) if feats else P

def whiteners(pop, Xs):
    """causal whiteners of one stream: W[t] = CausalEA whitener after windows 0..t (float64)."""
    from track2.pop_plain import CausalEA
    ea = CausalEA(pop.ea.prior, pop.ea.k0); return np.array([ea.whitener(x) for x in Xs])

def retro(P, order, tset='a', every=1):
    """per session: R (n, n, 4, 3) float32, R[t, i <= t] = tri3 posteriors of delivered window i under the whitener of step t (0 above the diagonal)."""
    fp = f'{C10}/retro-{P}-{order.replace(":", "")}{"" if tset == "a" else "-" + tset}.npz'
    if not os.path.exists(fp):
        import torch
        from track2.pop_plain import PopBranch
        torch.set_num_threads(1); X, meta, ch, sf = data(); pop = PopBranch(teacher_path(P, tset), 'cpu'); out = {}
        for j, o in enumerate(session_orders(P, order)):
            Xs = np.asarray(X[o], np.float64); Wt = whiteners(pop, Xs); n = len(o); R = np.zeros((n, n, 4, 3), np.float32)
            for t in range(n): R[t, :t + 1] = tri3_batch(pop, np.einsum('ab,nbt->nat', Wt[t], Xs[:t + 1]).astype(np.float32))
            out[f'R{j}'] = R
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    z = np.load(fp); return [z[f'R{j}'] for j in range(len(z.files))]

def tri3_logits(P, order, tset='a'):
    """per session (n, S, 3, 3) float32: logits of every member (seed x stream [osc, sh, slow]) under the causal alignment of the arrival step."""
    fp = f'{C10}/logit-{P}-{order.replace(":", "")}{"" if tset == "a" else "-" + tset}.npz'
    if not os.path.exists(fp):
        import torch
        from track2.pop_plain import PopBranch
        torch.set_num_threads(1); X, meta, ch, sf = data(); pop = PopBranch(teacher_path(P, tset), 'cpu'); out = {}
        for j, o in enumerate(session_orders(P, order)):
            Xs = np.asarray(X[o], np.float64); Wt = whiteners(pop, Xs); out[f'Z{j}'] = tri3_batch(pop, np.einsum('nab,nbt->nat', Wt, Xs).astype(np.float32), logits=True)[1]
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    z = np.load(fp); return [z[f'Z{j}'].astype(np.float64) for j in range(len(z.files))]

def tri3_feats(P, order, align='causal', tset='a'):
    """tri3 head inputs per session in the delivered order: align 'causal' (whitener of the arrival step) or 'final' (whitener after the whole session:
    NOT causal, diagnostic only).  -> list of {'osc', 'sh', 'slow'} (n, d) float32, seeds concatenated; computed on the fly (not cached)."""
    import torch
    from track2.pop_plain import PopBranch
    torch.set_num_threads(1); X, meta, ch, sf = data(); pop = PopBranch(teacher_path(P, tset), 'cpu'); out = []
    for o in session_orders(P, order):
        Xs = np.asarray(X[o], np.float64); Wt = whiteners(pop, Xs); XA = np.einsum('nab,nbt->nat', Wt, Xs) if align == 'causal' else np.einsum('ab,nbt->nat', Wt[-1], Xs)
        out.append(tri3_batch(pop, XA.astype(np.float32), feats=True)[1])
    return out

# ---------------------------------------------------------------- scoring
def cells(rows, prob):
    from sklearn.metrics import balanced_accuracy_score as bas
    X, meta, ch, sf = data(); y = meta['y'][rows]; cell = np.array([f"{a}|{b}|{c}" for a, b, c in zip(meta['subject'][rows], meta['session'][rows], meta['context'][rows])])
    return {c: 100 * bas(y[cell == c], prob[cell == c].argmax(1)) for c in np.unique(cell)}

def person_score(rows, prob): return float(np.mean(list(cells(rows, prob).values())))

def base_out(p, bal_step=BAL_STEP):
    """the package's own running balance of one stream (StreamModel._finish without in-session heads)."""
    q = np.full(3, 1 / 3); out = np.empty_like(p)
    for i in range(len(p)):
        q = q + max(1.0 / (3.0 + i + 1), bal_step) * (p[i] - q); r = p[i] / np.maximum(q, 1e-6); out[i] = r / r.sum()
    return out

def stream_index(P, order):
    """list of (delivered global rows, local canonical index into static(P) arrays) per session."""
    r = rows_of(P); pos = {g: i for i, g in enumerate(r)}; return [(o, np.array([pos[g] for g in o])) for o in session_orders(P, order)]

if __name__ == '__main__':
    from multiprocessing import Pool
    cmd = sys.argv[1]; procs = int(os.environ.get('R10_PROCS', 5))
    if cmd == 'static':
        with Pool(procs) as pool: pool.map(static, PEOPLE)
    elif cmd in ('dyn', 'retro', 'logits'):
        tset = sys.argv[2] if len(sys.argv) > 2 else 'a'; orders = sys.argv[3].split(',') if len(sys.argv) > 3 else ALL_ORDERS
        jobs = [(P, o, tset) for o in orders for P in PEOPLE]; jobs.sort(key=lambda j: j[0] not in ('P04', 'P10')); t0 = time.time()
        with Pool(procs) as pool:
            for i, _ in enumerate(pool.starmap({'dyn': dyn, 'retro': retro, 'logits': tri3_logits}[cmd], jobs, chunksize=1)): pass
        print(f'[r10] {cmd} {tset}: {len(jobs)} jobs, {time.time() - t0:.0f}s', flush=True)
    elif cmd == 'check':
        import torch
        from track2.pop_plain import PopBranch
        torch.set_num_threads(1); X, meta, ch, sf = data(); P = 'P09'; pop = PopBranch(pop_path(P), 'cpu'); o = session_orders(P, 'random:1')[0][:40]; Xs = np.asarray(X[o], np.float64)
        Wt = whiteners(pop, Xs); XA = np.einsum('nab,nbt->nat', Wt, Xs).astype(np.float32); pop.reset_state(); ref = []; rf = []
        for x in Xs:
            pr, f = pop.step_features(pop.ea.step(x)); ref.append([pr[k] for k in ('osc', 'sh', 'slow', 'fused')]); rf.append(f)
        t0 = time.perf_counter(); Pb, fb = tri3_batch(pop, XA, feats=True); dt = time.perf_counter() - t0
        print('tri3_batch vs PopBranch.step_features: max |dprob| %.1e, max |dfeat| %s; %.2f ms per window (1 thread)' % (np.abs(Pb - np.array(ref)).max(), {k: float(np.abs(fb[k] - np.array([f[k] for f in rf])).max()) for k in fb}, 1e3 * dt / len(o)))
        d = dyn(P, 'random:1'); print('dyn t3 vs batch causal: %.1e' % np.abs(d['t3'][:40] - Pb[:, 3]).max())
