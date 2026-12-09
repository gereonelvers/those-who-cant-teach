"""Round 6 test bed: PACKAGE-LEVEL, leave-one-person-out, CPU, everything recomputed in the delivered order.

For each held-out person P:
  fit      track2.proteus_package.fit on all PROTEUS windows of the other nine people, configuration "A" of track2/reproduce.py
           (ten classical views, k0 2, min_step 0.01, bal_step 0.02, w_max 0, C_head 0.03, C_router 0.01) without any deep branch,
           with the in-session statistics (aug view, state vector) -> .cache/track2/bed/fit-A-<P>.npz
  teacher  tri3 fold model trained WITHOUT P (Modal volume pnpl-track2-pop:/runs/tri3-feats-s0/<P>.pt, seeds 0-2), exported with
           track2.pop_plain.export -> .cache/track2/bed/pop-<P>.pt, attached as model.pop = PopBranch(...)
  stream   track2.proteus_submission.StreamModel; model.reset_state() per session, then one window at a time in ANY order.
           The only shortcut: the stateless per-window view vectors (block_features, exactly what StreamModel.decision computes)
           are cached per fold and fed to StreamModel.step(feats, raw_window); `check` verifies step == decision.
           Every stateful quantity (running re-centring, router evidence, balancing, the teacher's causal Euclidean alignment and
           its forward pass, aug / state vectors, the in-session heads) is recomputed by the real package code in the delivered order.
"B-like" stream settings are run-time overrides on the same fit (k0 5, min_step 0.03, bal_step 0.05; w_max 0).
Orders per session stream: 'chrono' (run number, start) | 'task' (task name, run, start) | 'random:<seed>' | 'runs:<seed>' (runs permuted, chronological inside).
Score: balanced accuracy per person x session x interface cell (all sessions of the held-out person).
  python -m track2.insession_r6_bed fit P04 [P09 ...]     python -m track2.insession_r6_bed check P09"""
import json, os, sys, time, glob, shutil, io, contextlib, warnings
warnings.filterwarnings('ignore')
import numpy as np
ROOT = '/tmp/pnpl-track2/eeg-foundation-challenge'; sys.path.insert(0, ROOT + '/vendor/competition'); BED = ROOT + '/.cache/track2/bed'; os.makedirs(BED, exist_ok=True)
PEOPLE = [f'P{i:02d}' for i in range(1, 11)]; EASY = ['P01', 'P02', 'P06', 'P07', 'P08', 'P09']
VIEWS = ["le", "tsg", "erp", "le_car", "tsg_car", "erp_car", "le@0-2", "le@2-4", "le_car@0-2", "le_car@2-4"]
A = dict(views=VIEWS, k0=2, min_step=0.01, bal_step=0.02, w_max=0, C_head=0.03, C_router=0.01)
V19_INS = {"view": "tsg", "gamma": 4.0, "beta": 3.0, "min_n": 12, "t_full": 90.0, "sinkhorn": 8, "teacher": "pop", "co": True, "known_shrink": 0.75, "gate_lo": 0.3, "gate_width": 0.4,
           "heads": [{"part": "offdiag", "lam": 0.1, "alpha": 0.75}, {"part": "diag", "lam": 0.3, "alpha": 0.3},
                     {"view": "aug", "part": "offdiag", "lam": 0.3, "alpha": 0.3, "known": "off"}, {"view": "erp", "part": "all", "lam": 1.0, "alpha": 0.15, "known": "off"}]}
SETTINGS = {'A': dict(k0=2, min_step=0.01, bal_step=0.02), 'B-like': dict(k0=5, min_step=0.03, bal_step=0.05)}
def designs(bal_step):
    return {'base': None, 'v19': V19_INS, 'robust': {**V19_INS, 'robust': True, 'state_k': 10},
            'robust+detector': {**V19_INS, 'robust': True, 'state_k': 10, 'auto': True, 'z0': 2.0, 'z1': 4.0, 'auto_bal_step': bal_step}}
_D = {}

def data():
    if not _D:
        from track2.deep_common import load
        X, meta, ch, sf = load(); _D.update(X=X, meta=meta, ch=ch, sf=sf)
    return _D['X'], _D['meta'], _D['ch'], _D['sf']

def fit_fold(P, force=False):
    fp = f'{BED}/fit-A-{P}.npz'
    if os.path.exists(fp) and not force: return dict(np.load(fp, allow_pickle=False))
    from track2 import proteus_package as pk
    X, meta, ch, sf = data(); t0 = time.time(); logs = []
    W = pk.fit(X, meta, np.flatnonzero(meta['subject'] != P), sf, ch, {**A, 'insession': {**V19_INS, 'robust': True, 'state_k': 10}}, log=logs.append)
    tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **W); os.replace(tmp, fp); print(f'[bed] fit {P}: {time.time() - t0:.0f}s, {len(W)} arrays', flush=True)
    return W

def pop_path(P):
    dst = f'{BED}/pop-{P}.pt'
    if not os.path.exists(dst):
        from track2 import pop_plain
        d = f'{BED}/tri3-export-{P}'; os.makedirs(d, exist_ok=True); shutil.copy(f'{BED}/tri3/{P}.pt', f'{d}/{P}.pt')
        info = pop_plain.export(d, dst); assert P not in info['people'] and info['seeds'] == [0, 1, 2], info
    return dst

def rows_of(P):
    X, meta, ch, sf = data(); return np.flatnonzero(meta['subject'] == P)

def view_feats(P):
    """stateless per-window view vectors of the held-out person's windows (what StreamModel.decision computes with block_features)."""
    fp = f'{BED}/feats-A-{P}.npz'
    if not os.path.exists(fp):
        from track2 import proteus_submission as sub
        W = fit_fold(P); X, meta, ch, sf = data(); r = rows_of(P)
        isq = {v: sub.spd_fn(W[f'{v}_ts_ref'], lambda x: 1. / np.sqrt(x)) for v in VIEWS if sub.parse_view(v)[0] == 'tsg'}
        Xp = np.asarray(X[r], np.float64); F = {v: [] for v in VIEWS}
        for s in range(0, len(Xp), 64):
            f = sub.block_features(Xp[s:s + 64], sf, tuple(VIEWS), isq, 1)
            for v in VIEWS: F[v].append(np.asarray(f[v]))
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **{v: np.concatenate(F[v]) for v in VIEWS}); os.replace(tmp, fp)
    return np.load(fp)

def make_model(P, ins, setting='A', extra=None):
    from track2.proteus_submission import StreamModel, PopBranch
    X, meta, ch, sf = data(); W = fit_fold(P)
    ov = dict(SETTINGS[setting], insession=ins, max_threads=1, budget_off=True, **(extra or {}))
    with contextlib.redirect_stdout(io.StringIO()):
        m = StreamModel(W, dict(sfreq=sf, n_chans=len(ch), n_times=X.shape[-1], n_classes=3, device='cpu'), ov)
    if ins is not None: m.pop = PopBranch(pop_path(P), 'cpu')
    m.reset_state(); return m

def session_orders(P, order):
    """list of row-index arrays (global rows), one per session, in the delivered order."""
    X, meta, ch, sf = data(); r = rows_of(P); out = []
    kind, _, seed = order.partition(':')
    for j, s in enumerate(sorted(np.unique(meta['session'][r]))):
        rr = r[meta['session'][r] == s]; run = np.asarray(meta['run'][rr]).astype(int); st = meta['start'][rr]; task = meta['task'][rr]
        chrono = rr[np.lexsort((st, run))]
        if kind == 'chrono': o = chrono
        elif kind == 'task': o = rr[np.lexsort((st, run, task))]
        elif kind == 'random': o = np.random.default_rng(7919 * int(seed) + 31 * j + int(P[1:])).permutation(chrono)
        elif kind == 'runs':
            rc = np.asarray(meta['run'][chrono]).astype(int); u = list(dict.fromkeys(rc.tolist())); pm = np.random.default_rng(104729 * int(seed) + 31 * j + int(P[1:])).permutation(len(u))
            o = np.concatenate([chrono[rc == u[i]] for i in pm])
        else: raise KeyError(order)
        out.append(o)
    return out

def stream(P, ins, order, setting='A', extra=None, model=None, hook=None):
    """-> (rows in delivered order, probabilities).  hook(model, row) is called after every window (diagnostics)."""
    X, meta, ch, sf = data(); F = view_feats(P); r = rows_of(P); pos = {g: i for i, g in enumerate(r)}; m = model or make_model(P, ins, setting, extra); rows, out = [], []
    Fv = {v: F[v] for v in VIEWS}
    for o in session_orders(P, order):
        m.reset_state()
        for g in o:
            out.append(m.step({v: Fv[v][pos[g]] for v in VIEWS}, np.asarray(X[g], np.float64))); rows.append(g)
            if hook: hook(m, g)
    return np.array(rows), np.array(out)

def cell_scores(rows, prob):
    from sklearn.metrics import balanced_accuracy_score as bas
    X, meta, ch, sf = data(); y = meta['y'][rows]; cell = np.array([f"{a}|{b}|{c}" for a, b, c in zip(meta['subject'][rows], meta['session'][rows], meta['context'][rows])])
    return {c: 100 * bas(y[cell == c], prob[cell == c].argmax(1)) for c in np.unique(cell)}

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'fit':
        for P in sys.argv[2:] or PEOPLE: fit_fold(P); pop_path(P); view_feats(P); print('[bed] ready', P, flush=True)
    elif cmd == 'check':
        P = sys.argv[2]; X, meta, ch, sf = data(); o = session_orders(P, 'chrono')[0][:40]
        for name, ins in designs(0.02).items():
            m = make_model(P, ins); a = np.array([m.decision(np.asarray(X[g:g + 1], np.float64))[0] for g in o])
            F = view_feats(P); r = rows_of(P); pos = {g: i for i, g in enumerate(r)}; m = make_model(P, ins); t0 = time.perf_counter()
            b = np.array([m.step({v: F[v][pos[g]] for v in VIEWS}, np.asarray(X[g], np.float64)) for g in o]); dt = (time.perf_counter() - t0) / len(o)
            print(f'{P} {name:16s} max |step(cached views) - decision(raw)| = {np.abs(a - b).max():.2e}   {1e3 * dt:.1f} ms per window', flush=True)
