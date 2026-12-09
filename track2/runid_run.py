"""Run-identity study, downstream: the learned embedding (and the TRUE run as a bound) plugged into the exact replay of the real fold packages
of round 11 (recordings .cache/track2/r11/dump, one per delivered order; track2/insession_r11_lib).  Reference = v26 (round 11's RECOMMENDED).
An embedding variant <emb> lives in .cache/track2/runid/<emb>/<Pxx>.npz (track2/runid_modal.py): the embedding of all released windows by the
encoder trained WITHOUT person Pxx; a stream of person Pxx always uses that file (also in the recognised-people splits S1k2 / S1k3, where the
package knows the person but the encoder does not: stricter than needed).
  python -m track2.runid_run check                 new options off == round-11 engine (v24 and v26)
  python -m track2.runid_run run <group> ...       local replay (RUNID_PROCS processes) -> .cache/track2/runid/results.jsonl
  cloud: modal run --detach track2/runid_modal.py::replay_main --names <group>,...   then  python -m track2.runid_run pull"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2 import insession_r11_lib as L
from track2.insession_r11_lib import FOLDS, KNOWN, ORDERS, ALL, BINS, PEOPLE
CLOUD = bool(os.environ.get('RUNID_CLOUD'))
if CLOUD:
    from track2.deep_common import load as _load
    L.DUMP = '/known/R11/dump'; L._M.update(_load('/data/proteus_windows_uv.npz')[1])
RC = '/vol/runs' if CLOUD else L.ROOT + '/.cache/track2/runid'; STORE = (RC + '/runid-replay' if CLOUD else RC) + '/results.jsonl'
XV = ('osc', 'sh', 'slow'); CV = ('O', 'D', 'A', 'E')
V26 = dict(partial=('pc', 4), pviews=XV, back=0.5, back_iters=6, back_g=True, gate_lo=0.6, gate_width=0.3)
CS = 500.0        # the state vector's mean squared distance between two windows of a session (released data: median 486); view Sn = S / CS
VAR, GROUPS = {}, {}
def V(group, name, emb=None, **kw): VAR[name] = dict(emb=emb, kw=dict(V26, **kw)); GROUPS.setdefault(group, []).append(name)

VAR['v24'] = dict(emb=None, kw={}); VAR['v26'] = dict(emb=None, kw=dict(V26)); GROUPS['base'] = ['v24', 'v26']
# ---- bounds with the TRUE run (ORACLE), on top of v26
for k0 in (0.0, 3.0): V('bound', f'ORACLE-RUN centring of all head views, k0 {k0:g}', centre=('run', k0))
V('bound', 'ORACLE-RUN centring, x views only, k0 3', centre=('run', 3.0), cviews=XV); V('bound', 'ORACLE-RUN centring, covariance views only, k0 3', centre=('run', 3.0), cviews=CV)
V('bound', 'ORACLE-TASK centring of all head views, k0 3', centre=('task', 3.0))
for key, nm in (('t', 'teacher'), ('p', 'package'), ('m', 'output')): V('bound', f'ORACLE-RUN balance: {nm}', nb={key: ('run',)})
V('bound', 'ORACLE-RUN balance: teacher + package + output', nb={k: ('run',) for k in 'tpm'}); V('bound', 'ORACLE-RUN balance: teacher + output', nb={k: ('run',) for k in 'tm'})
V('bound', 'ORACLE-RUN balance (all three) + centring of all head views k0 3', nb={k: ('run',) for k in 'tpm'}, centre=('run', 3.0))
V('bound', 'ORACLE-RUN balance (teacher) + centring of the x views k0 3', nb={'t': ('run',)}, centre=('run', 3.0), cviews=XV)
V('bound', 'ORACLE-RUN centring INSTEAD of the state partialling (x views, k0 3)', centre=('run', 3.0), cviews=XV, partial=None)
V('bound', 'ORACLE-TASK balance: teacher + package + output', nb={k: ('task',) for k in 'tpm'})

for w_ in ('all', 'x', 'cov'): V('bound2', f'DIAG non-causal centring within the true run (whole-session run means): {w_} views', pre=('runc', w_))
for k0 in (10.0, 30.0): V('bound2', f'ORACLE-RUN centring, covariance views only, k0 {k0:g}', centre=('run', k0), cviews=CV)
V('bound2', 'ORACLE-RUN centring of all head views k0 3, ONE back-teaching pass', centre=('run', 3.0), back_iters=1); V('bound2', 'v26 with ONE back-teaching pass', back_iters=1)
V('bound2', 'ORACLE-RUN centring of all head views k0 3, NO back-teaching', centre=('run', 3.0), back=0.0); V('bound2', 'v26 without back-teaching', back=0.0)
for md in ('run', 'task', 'ctx'):
    for al in (0.5, 2.0): V('bound2', f'ORACLE multi-task kernel (shared + {md}-specific heads), alpha {al:g}, all head views', pre=('mtl', al, md, 'all'))
    V('bound2', f'ORACLE multi-task kernel ({md}), alpha 1, x views', pre=('mtl', 1.0, md, 'x')); V('bound2', f'ORACLE multi-task kernel ({md}), alpha 1, covariance views', pre=('mtl', 1.0, md, 'cov'))
V('bound2', 'ORACLE-RUN balance (teacher + output) + multi-task kernel (run) alpha 0.5', nb={k: ('run',) for k in 'tm'}, pre=('mtl', 0.5, 'run', 'all'))

# ---- what the state vector buys in v26 today (each use switched off)
for key, nm in (('t', 'teacher'), ('m', 'output'), ('tpm', 'teacher + package + output')): V('ref', f'NO neighbourhood: {nm} balanced over ALL earlier windows', nb={k: ('kern', 'Sn', 1e12) for k in key})
V('ref', 'NO state partialling of the x views (back-teaching kept)', partial=None); V('ref', 'NO order detector (weight 0: state-local balancing only)', z0=1e9, z1=2e9)

# ---- run centring with strong shrinkage of the run means towards the overall mean (k0 pseudo-windows): the form in which the true run helps
for k0 in (20.0, 60.0, 100.0): V('cen30', f'ORACLE-RUN centring, covariance views only, k0 {k0:g}', centre=('run', k0), cviews=CV)
for k0 in (30.0, 60.0): V('cen30', f'ORACLE-RUN centring of all head views, k0 {k0:g}', centre=('run', k0))
V('cen30', 'ORACLE-RUN centring, x views only, k0 30', centre=('run', 30.0), cviews=XV); V('cen30', 'ORACLE-TASK centring, covariance views only, k0 30', centre=('task', 30.0), cviews=CV)
V('cen30', 'ORACLE-RUN centring (covariance views, k0 30) + balance (teacher + output)', centre=('run', 30.0), cviews=CV, nb={k: ('run',) for k in 'tm'})
V('cen30', 'ORACLE-RUN centring (all head views, k0 30) + balance (teacher + output)', centre=('run', 30.0), nb={k: ('run',) for k in 'tm'})
for f_ in (0.1, 0.2, 0.3, 0.5):      # how accurate must the run assignment be?
    V('noisy', f'true run with {int(100 * f_)}% of the windows mislabelled: centring (covariance views, k0 30) + balance (teacher + output)', centre=('run', 30.0), cviews=CV, nb={k: ('run',) for k in 'tm'}, pre=('noisyrun', f_))
    V('noisy', f'true run with {int(100 * f_)}% of the windows mislabelled: centring (covariance views, k0 30)', centre=('run', 30.0), cviews=CV, pre=('noisyrun', f_))
    V('noisy', f'true run with {int(100 * f_)}% of the windows mislabelled: balance (teacher + output)', nb={k: ('run',) for k in 'tm'}, pre=('noisyrun', f_))
def pcov(group, emb, view, tag):
    """label-free, shrunk stand-in for run-wise centring of the covariance views: a share alpha of their regression on the top r components of `view` removed"""
    for r_ in (4, 8):
        for al in (0.15, 0.3, 0.5): V(group, f'[{tag}] covariance views: {int(100 * al)}% of the regression on the top {r_} components of {view} removed', partial2=(r_, al, CV, view), emb=emb)
    V(group, f'[{tag}] covariance views: 30% of the regression on the top 16 components of {view} removed', partial2=(16, 0.3, CV, view), emb=emb)
pcov('pcov', None, 'S', 'STATE')
def kmw(group, emb, view, tag, r_=8):
    """over-clustered run proxy (k-means in whitened principal coordinates): shrunk centring of the covariance views, balance of teacher and output"""
    for k_ in (6, 9, 12):
        for k0 in (30.0, 60.0): V(group, f'[{tag}] centring covariance views: {k_} whitened clusters in {view}, k0 {k0:g}', centre=('kmw', k0, k_, r_), cview=view, pcv='S', cviews=CV, emb=emb)
        V(group, f'[{tag}] balance teacher + output: {k_} whitened clusters in {view}', nb={k: ('kmw', view, k_, r_) for k in 'tm'}, emb=emb)
    V(group, f'[{tag}] centring all head views: 12 whitened clusters in {view}, k0 60', centre=('kmw', 60.0, 12, r_), cview=view, pcv='S', emb=emb)
    V(group, f'[{tag}] centring covariance views (12 whitened clusters, k0 30) + balance teacher + output (12)', centre=('kmw', 30.0, 12, r_), cview=view, pcv='S', cviews=CV, nb={k: ('kmw', view, 12, r_) for k in 'tm'}, emb=emb)
kmw('kmw', None, 'Sn', 'STATE', 10)
def combo(group, emb, tag):
    """the uses that gained with the embedding, alone and together (R = embedding, SR = state + embedding)"""
    kw = dict(emb=emb); NBR = {k: ('knn', 'R', 10) for k in 'tpm'}
    for vw in ('R', 'SR'):
        for r_ in (3, 4, 6, 8): V(group, f'[{tag}] A{r_}{vw}: x-view partialling on the top {r_} components of {vw}', pcv=vw, partial=('pc', r_), **kw)
    V(group, f'[{tag}] B: A4R + output balance over the 10 nearest in R', pcv='R', nb={'m': ('knn', 'R', 10)}, **kw)
    V(group, f'[{tag}] C: A4R + all balances over the 10 nearest in R', pcv='R', nb=NBR, **kw)
    V(group, f'[{tag}] D: C + order detector with R (R in place of the state vector everywhere)', pcv='R', nb=NBR, det='R', **kw)
    V(group, f'[{tag}] D6: D with 6 components', pcv='R', partial=('pc', 6), nb=NBR, det='R', **kw)
    V(group, f'[{tag}] E: A4R + covariance views centred over the 20 nearest in R, k0 30', pcv='R', centre=('knn', 20, 30.0), cview='R', cviews=CV, **kw)
    V(group, f'[{tag}] F: D + covariance views centred over the 20 nearest in R, k0 30', pcv='R', nb=NBR, det='R', centre=('knn', 20, 30.0), cview='R', cviews=CV, **kw)
    V(group, f'[{tag}] DSR: SR in place of the state vector everywhere (4 components)', pcv='SR', nb={k: ('knn', 'SR', 10) for k in 'tpm'}, det='SR', **kw)
    V(group, f'[{tag}] DSR6: SR in place of the state vector everywhere (6 components)', pcv='SR', partial=('pc', 6), nb={k: ('knn', 'SR', 10) for k in 'tpm'}, det='SR', **kw)
    V(group, f'[{tag}] order detector with R in place of the state vector', det='R', **kw); V(group, f'[{tag}] A4R, K 20 for the balances in R', pcv='R', nb={k: ('knn', 'R', 20) for k in 'tpm'}, **kw)
def cen(group, emb, view, tag, hs, Ks=(20,), k0s=(30.0, 60.0)):
    for k0 in k0s:
        for K_ in Ks: V(group, f'[{tag}] centring covariance views: {K_} nearest in {view}, k0 {k0:g}', centre=('knn', K_, k0), cview=view, pcv='S', cviews=CV, emb=emb)
        for h in hs: V(group, f'[{tag}] centring covariance views: kernel in {view}, h {h}, k0 {k0:g}', centre=('kern', h, k0), cview=view, pcv='S', cviews=CV, emb=emb)
        V(group, f'[{tag}] centring covariance views: 6 clusters in {view}, k0 {k0:g}', centre=('km', k0, 6), cview=view, pcv='S', cviews=CV, emb=emb)
    V(group, f'[{tag}] centring all head views: kernel in {view}, h {hs[0]}, k0 30', centre=('kern', hs[0], 30.0), cview=view, pcv='S', emb=emb)
    V(group, f'[{tag}] centring all head views: 6 clusters in {view}, k0 30', centre=('km', 30.0, 6), cview=view, pcv='S', emb=emb)
cen('cen30', None, 'Sn', 'STATE', (0.2, 0.1))

def uses(group, emb, view='R', tag=None, hs=(0.3,), small=False):
    """every use of the run identity with the label-free view `view` (R = the embedding; S = the package's state vector, as a control)."""
    t = tag or emb or view; kw = dict(emb=emb)
    for key, nm in (('t', 'teacher'), ('p', 'package'), ('m', 'output')): V(group, f'[{t}] balance {nm}: 10 nearest in {view}', nb={key: ('knn', view, 10)}, **kw)
    V(group, f'[{t}] balance all three: 10 nearest in {view}', nb={k: ('knn', view, 10) for k in 'tpm'}, **kw)
    for h in hs:
        V(group, f'[{t}] balance all three: kernel in {view}, h {h}', nb={k: ('kern', view, h) for k in 'tpm'}, **kw)
        V(group, f'[{t}] balance teacher: kernel in {view}, h {h}', nb={'t': ('kern', view, h)}, **kw)
        V(group, f'[{t}] centring x views: kernel in {view}, h {h}, k0 3', centre=('kern', h, 3.0), cview=view, pcv='S', cviews=XV, **kw)
        V(group, f'[{t}] centring all head views: kernel in {view}, h {h}, k0 3', centre=('kern', h, 3.0), cview=view, pcv='S', **kw)
    V(group, f'[{t}] balance all three: 6 clusters in {view}', nb={k: ('km', view, 6) for k in 'tpm'}, **kw); V(group, f'[{t}] balance teacher: 6 clusters in {view}', nb={'t': ('km', view, 6)}, **kw)
    V(group, f'[{t}] x-view partialling on the components of {view} (4 PCs)', pcv=view, **kw)
    V(group, f'[{t}] order detector with {view} in place of the state vector', det=view, **kw)
    V(group, f'[{t}] centring x views: 6 clusters in {view}, k0 3', centre=('km', 3.0, 6), cview=view, pcv='S', cviews=XV, **kw)
    V(group, f'[{t}] centring all head views: 6 clusters in {view}, k0 3', centre=('km', 3.0, 6), cview=view, pcv='S', **kw)
    V(group, f'[{t}] multi-task kernel with exp(-d2 / {hs[-1]}) in {view}, alpha 0.5, all head views', pre=('mtl', 0.5, ('kern', view, hs[-1]), 'all'), **kw)
    if not small:
        V(group, f'[{t}] centring x views: 20 nearest in {view}, k0 3', centre=('knn', 20, 3.0), cview=view, pcv='S', cviews=XV, **kw)
        V(group, f'[{t}] {view} in place of the state vector everywhere: balance (10 nearest), partialling, detector', nb={k: ('knn', view, 10) for k in 'tpm'}, pcv=view, det=view, **kw)

_E = {}
def emb_of(emb, person):
    if emb.startswith('ens:'):          # 'ens:<a>+<b>+...': the embeddings of several encoders concatenated (their Gram matrices averaged)
        if (emb, person) not in _E: parts = [emb_of(e, person) for e in emb[4:].split('+')]; _E[(emb, person)] = np.concatenate(parts, 1) / np.sqrt(len(parts))
        return _E[(emb, person)]
    if (emb, person) not in _E: _E[(emb, person)] = np.load(f'{RC}/runid-{emb}/{person}.npz' if CLOUD else f'{RC}/{emb}/{person}.npz')['emb'].astype(np.float64)
    return _E[(emb, person)]

def with_emb(s, emb):
    """adds the views Sn (state vector, squared distances in units of CS), R (embedding; mean squared distance within a training session = 1) and
    SR (both concatenated) to a session.  n<view> = the divisor of the view's squared distances in the order detector, chosen so that Sn
    reproduces the package's detector exactly (nS / CS) and R, SR enter on the same scale."""
    G = dict(s['G']); G['Sn'] = s['G']['S'] / CS; s = dict(s, G=G, nSn=s['nS'] / CS)
    if emb is None: return s
    person = str(L.meta()['subject'][s['rows'][0]]); E = emb_of(emb, person)[s['rows']]; G['R'] = E @ E.T; G['SR'] = G['Sn'] + G['R']; return dict(s, nR=s['nS'] / CS, nSR=2 * s['nS'] / CS)

def pre_views(s, pre):
    """session-level view transforms (every entry of a transformed Gram matrix depends on its two windows only, except 'runc').
      ('runc', which)            NON-CAUSAL diagnostic: head views centred within the TRUE run with whole-session run means (which: 'all' | 'x' | 'cov')
      ('mtl', alpha, mode, which)  multi-task kernel: view kernel x (1 + alpha x W), W = 1 for two windows of the same true run / task / interface
                                 (mode 'run' | 'task' | 'ctx', ORACLE) or exp(-d2 / h) in a label-free view (mode ('kern', view, h)): a shared
                                 classifier plus a run-specific one"""
    if not pre: return s
    if pre[0] == 'noisyrun':       # ORACLE with errors: a share f of the windows gets the label of a random OTHER run of the session (fixed per session)
        rng = np.random.default_rng(int(np.sort(s['rows'])[0]) + 7); run = s['run'].copy(); u = np.unique(run); flip = rng.random(len(run)) < pre[1]
        run[flip] = [rng.choice(u[u != r]) for r in run[flip]]; return dict(s, run=run)
    G = dict(s['G']); kind = pre[0]; which = pre[-1]; vs = [v for v in CV + XV if which == 'all' or (which == 'x') == (v in XV)]
    if kind == 'runc':
        lab = s['run']; A = (lab[:, None] == lab[None]).astype(float); A /= A.sum(1, keepdims=True); C = np.eye(len(lab)) - A
        for v in vs: G[v + 'c' if v == 'D' else v] = C @ s['G'][v] @ C.T
    else:
        alpha, mode = pre[1], pre[2]
        if isinstance(mode, str): W = (s[mode][:, None] == s[mode][None]).astype(float)
        else: g = G[mode[1]]; dg = np.diag(g); W = np.exp(-np.maximum(dg[:, None] + dg[None] - 2 * g, 0) / mode[2])
        for v in vs: G[v + 'c' if v == 'D' else v] = s['G'][v] * (1.0 + alpha * W)
    if 'Dc' not in G: G['Dc'] = G['D']
    return dict(s, G=G)
SPEC_DC = {'O': (0.1, 0.75), 'Dc': (0.3, 0.3), 'A': (0.3, 0.3), 'E': (1.0, 0.15)}       # the D view feeds the order detector as it is; its transformed copy Dc feeds the head

def _job(j):
    from track2.runid_engine import engine
    fold, mode, seed, name = j; v = VAR[name]; ss = L.sessions(fold, mode, seed, light=True); outs = []
    for s in ss:
        kw = dict(v['kw']); pre = kw.pop('pre', None)
        if pre and pre[0] != 'noisyrun': kw['spec'] = SPEC_DC
        outs.append(engine(pre_views(with_emb(s, v['emb']), pre), **kw)[0])
    rows = np.concatenate([s['rows'] for s in ss]); out = np.concatenate(outs); y = np.concatenate([s['y'] for s in ss]); pos = np.concatenate([np.arange(len(s['rows'])) for s in ss]); ok = out.argmax(1) == y
    sc, per = L.score(rows, out)
    return json.dumps(list(j)), dict(score=sc, bins=[[int(ok[(pos >= a) & (pos < b)].sum()), int(((pos >= a) & (pos < b)).sum())] for a, b in BINS], sess=[float(L.score(s['rows'], o)[0]) for s, o in zip(ss, outs)])

def jk(fold, mode, seed, name): return json.dumps([fold, mode, seed, name])
def load_store(paths=None):
    done = {}
    for p in paths or [STORE]:
        if os.path.exists(p):
            for line in open(p):
                try: d = json.loads(line); done[d['key']] = d['res']
                except Exception: pass
    return done

def todo_list(names, folds, orders, done): return sorted([(f, m, s, n) for n in names for (m, s) in orders for f in folds if jk(f, m, s, n) not in done and L.have(f, m, s)], key=lambda j: (j[1], j[2], j[0]))

def run(names, folds=FOLDS, orders=ALL, procs=None):
    done = load_store(); todo = todo_list(names, folds, orders, done); t0 = time.time()
    if todo:
        with Pool(procs or int(os.environ.get('RUNID_PROCS', 2))) as pool, open(STORE, 'a') as f:
            for k, res in pool.imap_unordered(_job, todo, chunksize=2): f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
        print(f'[runid] {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def cloud_run(names, part, nparts, tag=''):
    """one of `nparts` containers: its share of the open jobs of the named groups / variants -> /vol/runs/runid-replay/results-<tag><part>.jsonl"""
    os.makedirs(RC + '/runid-replay', exist_ok=True); nm = [n for g in names for n in GROUPS.get(g, [g])]; d = RC + '/runid-replay'
    done = load_store([f'{d}/{f}' for f in os.listdir(d) if f.endswith('.jsonl')]); todo = todo_list(nm, FOLDS + KNOWN, ALL, done)[part::nparts]; t0 = time.time()
    with Pool(int(os.environ.get('RUNID_PROCS', 32))) as pool, open(f'{d}/results-{tag}{part}-{int(t0)}.jsonl', 'a') as f:
        for k, res in pool.imap_unordered(_job, todo, chunksize=4): f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush()
    print(f'[runid cloud] part {part}/{nparts}: {len(todo)} jobs, {time.time() - t0:.0f}s', flush=True); return len(todo)

def pull():
    import subprocess
    d = RC + '/replay'; os.makedirs(d + '/runid-replay', exist_ok=True); subprocess.run([L.MODAL, 'volume', 'get', '--force', 'pnpl-track2-pop', '/runs/runid-replay', d], capture_output=True, text=True)
    paths = [f'{d}/runid-replay/{f}' for f in os.listdir(d + '/runid-replay') if f.endswith('.jsonl')] + [STORE]; return load_store(paths)

def intrinsic_table(embs, seeds=range(10), K=10, mode='shuffle'):
    """same-run / same-interface / same-run-type share among the K nearest EARLIER windows in the delivered orders of the recordings (random
    permutation, the seeds of the replay), ten strangers.  '<emb>' = an embedding variant (honest folds), 'STATE' = the package's state vector as
    recorded, 'STATE+<emb>' = both concatenated (view SR).  -> {name: {run: {pos, all, late, per}, iface: .., rtype: .., ideal: ..}}"""
    from track2.runid_lib import intrinsic, by_pos, run_labels, PBINS
    M = L.meta(); names = ['STATE'] + [e for e in embs] + ['STATE+' + e for e in embs]; acc = {n: {k: [] for k in ('run', 'iface', 'rtype', 'ideal_run')} for n in names}; per = {n: {} for n in names}
    for fold in FOLDS:
        for seed in seeds:
            for s0 in L.sessions(fold, mode, seed, light=True):
                lab = run_labels(M, s0['rows']); lab = {k: lab[k] for k in ('run', 'iface', 'rtype')}
                for n in names:
                    e = None if n == 'STATE' else n[6:] if n.startswith('STATE+') else n; s = with_emb(s0, e); g = s['G']['Sn' if n == 'STATE' else 'SR' if n.startswith('STATE+') else 'R']; dg = np.diag(g); r = intrinsic(dg[:, None] + dg[None] - 2 * g, lab, K)
                    for k in acc[n]: acc[n][k].append(np.pad(r[k], (0, 210 - len(r[k])), constant_values=np.nan))
                    per[n].setdefault(fold[5:], []).append(np.nanmean(r['run'][60:]))
    out = {}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for n in names:
            A = {k: np.array(v) for k, v in acc[n].items()}
            out[n] = {k: dict(by_position=by_pos(np.nanmean(A[k], 0)), all=float(np.nanmean(A[k])), late=float(np.nanmean(A[k][:, 60:]))) for k in A}; out[n]['run']['per_person_late'] = [float(np.mean(per[n][p])) for p in PEOPLE]
    return out

def print_intrinsic(T):
    from track2.runid_lib import PBINS
    print('%-26s same-run share by position %s | all  | 60+  | iface | rtype || per person (60+) %s' % ('', ' '.join('%5s' % ('%d-' % a) for a, b in PBINS), ' '.join(p[1:] for p in PEOPLE)))
    for n, r in T.items(): print('%-26s %27s %s | %.3f | %.3f | %.3f | %.3f || %s' % (n[:26], '', ' '.join('%.3f' % v for v in r['run']['by_position']), r['run']['all'], r['run']['late'], r['iface']['all'], r['rtype']['all'], ' '.join('%.2f' % v for v in r['run']['per_person_late'])))
    r = next(iter(T.values())); print('%-26s %27s %s | %.3f | %.3f' % ('ideal (true run ids)', '', ' '.join('%.3f' % v for v in r['ideal_run']['by_position']), r['ideal_run']['all'], r['ideal_run']['late']))

def table(done, name, folds=FOLDS, orders=ORDERS):
    out = {}
    for kind, os_ in orders.items():
        per = np.array([[done[jk(f, m, s, name)]['score'] for f in folds] for (m, s) in os_]); b = np.sum([[done[jk(f, m, s, name)]['bins'] for f in folds] for (m, s) in os_], (0, 1))
        out[kind] = dict(mean=float(per.mean()), per=per.mean(0), draws=per.mean(1), bins=100 * b[:, 0] / b[:, 1])
    return out

def show(done, names, ref='v26', folds=FOLDS, per=False):
    R = table(done, ref, folds); kinds = list(ORDERS); res = {}
    print('%-78s %s || gain vs %s: %s || up (random) | sd over draws' % (str(folds[0])[:4] + '..', ' | '.join(k[:6] for k in kinds), ref, ' | '.join(k[:6] for k in kinds)))
    for nme in names:
        try: r = table(done, nme, folds)
        except KeyError: continue
        res[nme] = r; kr_ = 'random permutation'; dp = r[kr_]['per'] - R[kr_]['per']; gd = r[kr_]['draws'] - R[kr_]['draws']
        print('%-78s %s || %s || %2d/%d | %.2f' % (nme[:78], ' | '.join('%5.2f' % r[k]['mean'] for k in kinds), ' | '.join('%+5.2f' % (r[k]['mean'] - R[k]['mean']) for k in kinds), (dp > 0.05).sum(), len(dp), gd.std(ddof=1) if len(gd) > 1 else 0), flush=True)
        if per: print('%78s per person (random) %s' % ('', ' '.join('%+5.1f' % v for v in dp)))
    return res

def nested(done, names, ref='v26', folds=FOLDS, orders=ORDERS, crit='random permutation'):
    """leave-one-person-out selection among `names` and the reference: the variant with the best gain under `crit` ('worst' = worst order) on the other nine."""
    cand = [ref] + [n for n in names if n != ref]; M = np.array([[table(done, n, folds, orders)[k]['per'] for k in orders] for n in cand]); vals = np.zeros((len(orders), len(folds))); picks = []; ko = list(orders)
    for i in range(len(folds)):
        gn = np.delete(M, i, 2).mean(2) - np.delete(M[0], i, 1).mean(1); j = int((gn.min(1) if crit == 'worst' else gn[:, ko.index(crit)]).argmax()); picks.append(cand[j]); vals[:, i] = M[j, :, i]
    return dict(gain=dict(zip(orders, (vals.mean(1) - M[0].mean(1)).round(2).tolist())), picks={n: picks.count(n) for n in sorted(set(picks))})

def register(embs):
    for e in embs: uses('use-' + e, e, hs=(0.1, 0.2, 0.4)); uses('mix-' + e, e, view='SR', tag=e + ' + state', hs=(0.2,), small=True); cen('cen-' + e, e, 'R', e, (0.2,)); cen('cen-' + e, e, 'SR', e + ' + state', (0.2,)); pcov('pcov-' + e, e, 'R', e); pcov('pcov-' + e, e, 'SR', e + ' + state'); kmw('kmw-' + e, e, 'R', e); combo('combo-' + e, e, e)
uses('use-S', None, view='Sn', tag='STATE', hs=(0.1, 0.2))
register([e for e in os.environ.get('RUNID_EMBS', '').split(',') if e])

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        from track2.runid_engine import engine
        from track2.insession_r11_engine import engine as e11
        worst = {}
        for f, m, s in (('LOSO-P09', 'shuffle', 1), ('LOSO-P02', 'chrono', 0), ('S1k2', 'shuffle', 0), ('LOSO-P05', 'task', 0), ('LOSO-P10', 'runshuffle', 2)):
            for x in L.sessions(f, m, s, light=True)[:2]:
                for nm, kw in (('v24', {}), ('v26', V26), ('run centring', dict(V26, centre=('run', 3.0)))): worst[nm] = max(worst.get(nm, 0), float(np.abs(engine(x, **kw)[0] - e11(x, **kw)[0]).max()))
                a = engine(x, **V26, nb={k: ('knn', 'S', 10) for k in 'tpm'})[0]; worst['knn S 10 as weights == v26'] = max(worst.get('knn S 10 as weights == v26', 0), float(np.abs(a - e11(x, **V26)[0]).max()))
            print(f, m, s, {k: '%.1e' % v for k, v in worst.items()}, flush=True)
    elif cmd in ('run', 'known'):
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; folds = KNOWN if cmd == 'known' else FOLDS; done = run(names + ['v26', 'v24'], folds=folds)
        if cmd == 'run': show(done, names, per='PER' in os.environ)
        else:
            for f in KNOWN: show(done, names, folds=[f])
    elif cmd == 'intrinsic':
        T = intrinsic_table(sys.argv[2:], seeds=range(int(os.environ.get('SEEDS', 10)))); print_intrinsic(T); json.dump(T, open(RC + '/intrinsic-%s.json' % os.environ.get('TAG', 'last'), 'w'))
    elif cmd == 'show':
        done = pull() if 'PULL' in os.environ else load_store([STORE] + [RC + '/replay/runid-replay/' + f for f in (os.listdir(RC + '/replay/runid-replay') if os.path.isdir(RC + '/replay/runid-replay') else [])])
        names = [n for g in sys.argv[2:] for n in GROUPS.get(g, [g])]; show(done, names, per='PER' in os.environ)
        if 'KNOWN' in os.environ:
            for f in KNOWN: show(done, names, folds=[f])
