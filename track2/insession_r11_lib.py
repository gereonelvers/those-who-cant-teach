"""Round 11 library: replay of the recorded fold packages (track2/insession_r11_dump_modal.py) on CPU.

Folds: 'LOSO-<Pxx>' (ten strangers; every component fitted without the person) and the recognised-people splits 'S1k2' / 'S1k3'.
Orders: 'chrono', 'task', 'shuffle' (random permutation, seeds 0-9), 'runshuffle' (seeds 0-4): the orders and seeds of
reports/track2/loso-order.json.  One recording = one full run of the real package in that delivered order.
  fetch()                      volume pnpl-track2-known:/R11/dump -> .cache/track2/r11/dump
  sessions(fold, mode, seed)   list of engine inputs (track2/insession_r11_engine), one per session, plus the package's own output 'P'
Views (Gram matrices): O D A E S | osc sh slow (teacher features as the package normalises them) | fS fF fI fR (deep-branch features, as they
are) | zS zF zI zR (the same with the running z-score) | L (shared-head logits of every deep seed).
Teachers (raw posteriors): t3 (tri3 fused), osc / sh / slow (tri3 streams), bS bF bI bR (deep terms of the blend), pkg (the blend)."""
import json, os, subprocess, sys
import numpy as np
ROOT = '/tmp/pnpl-track2/eeg-foundation-challenge'; C11 = ROOT + '/.cache/track2/r11'; DUMP = C11 + '/dump'; os.makedirs(DUMP, exist_ok=True)
MODAL = os.path.expanduser('~/.local/bin/modal')
PEOPLE = ['P01', 'P02', 'P03', 'P04', 'P05', 'P06', 'P07', 'P08', 'P09', 'P10']; FOLDS = [f'LOSO-{p}' for p in PEOPLE]; KNOWN = ['S1k2', 'S1k3']
SEEDS = {'chrono': [0], 'task': [0], 'shuffle': list(range(10)), 'runshuffle': list(range(5))}
ORDERS = {'chronological': [('chrono', 0)], 'grouped by task': [('task', 0)], 'random permutation': [('shuffle', s) for s in range(10)], 'runs shuffled': [('runshuffle', s) for s in range(5)]}
ALL = [o for v in ORDERS.values() for o in v]
BINS = [(0, 12), (12, 30), (30, 60), (60, 90), (90, 130), (130, 400)]
_M = {}

def meta():
    if not _M:
        from track2.deep_common import load
        _M.update(load(ROOT + '/data/track2/official/proteus_windows_uv.npz')[1])
    return _M

def fetch(folds=None):
    for f in folds or FOLDS + KNOWN:
        subprocess.run([MODAL, 'volume', 'get', '--force', 'pnpl-track2-known', f'/R11/dump/{f}', DUMP + '/'], cwd=ROOT, capture_output=True, text=True)
    return {f: len(os.listdir(f'{DUMP}/{f}')) if os.path.isdir(f'{DUMP}/{f}') else 0 for f in folds or FOLDS + KNOWN}

def have(fold, mode, seed): return os.path.exists(f'{DUMP}/{fold}/{mode}-{seed}.npz')

_C = {}
def sessions(fold, mode, seed, light=False):
    key = (fold, mode, seed)
    if key in _C: return _C[key]
    M = meta(); z = np.load(f'{DUMP}/{fold}/{mode}-{seed}.npz'); out = []
    for j in range(int(z['n_sessions'])):
        g = lambda k: z[f's{j}_{k}']
        rows = g('rows'); n = len(rows); G = {v: g('G' + v) for v in 'ODAES'}
        G.update({v: g('Gx_' + v) for v in ('osc', 'sh', 'slow')})
        if not light:
            for k in 'SFIR': G['f' + k] = g(f'Gf_{k}_raw').astype(np.float64); G['z' + k] = g(f'Gf_{k}_cz').astype(np.float64)
            G['L'] = g('GL_raw').astype(np.float64)
        pop = g('pop').astype(np.float64); T = dict(t3=g('t3'), osc=pop[:, 0], sh=pop[:, 1], slow=pop[:, 2], pkg=g('p'))
        for k in 'SFIR': T['b' + k] = np.maximum(g('br_' + k), 1e-9)
        out.append(dict(rows=rows, G=G, nS=int(g('nS')), nD=int(g('nD')), p=g('p'), gate=g('gate'), y=M['y'][rows], run=np.asarray(M['run'][rows]).astype(int), task=np.unique(M['task'][rows], return_inverse=True)[1], ctx=np.unique(M['context'][rows], return_inverse=True)[1], teachers=T, P=g('P'),
                        popz=g('popz').astype(np.float64), known=g('known'), g_sf=g('g_sf'), agree=g('agree'), router_max=g('router_max'), L={k: g('L_' + k).astype(np.float64) for k in 'SFIR'},
                        dims={k: int(g('dim_' + k)) for k in 'SFIR'}))
    _C[key] = out
    if len(_C) > 40: _C.pop(next(iter(_C)))
    return out

def score(rows, prob):
    """official metric: balanced accuracy per person x session x interface cell, mean over the cells of the fold (%)."""
    from sklearn.metrics import balanced_accuracy_score as bas
    M = meta(); rows = np.asarray(rows); key = np.array([f'{s}|{e}|{c}' for s, e, c in zip(M['subject'][rows], M['session'][rows], M['context'][rows])]); y = M['y'][rows]; pred = prob.argmax(1)
    cl = {k: 100 * bas(y[key == k], pred[key == k]) for k in np.unique(key)}
    return float(np.mean(list(cl.values()))), {p: float(np.mean([v for k, v in cl.items() if k.startswith(p + '|')])) for p in sorted({k.split('|')[0] for k in cl})}

if __name__ == '__main__':
    print(fetch(sys.argv[1:] or None))
