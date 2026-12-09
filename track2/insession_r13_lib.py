"""Round 13 library: the slow start of the in-session learner, on the exact replay of the real fold packages (track2/insession_r11_lib:
recordings of the ten stranger folds and the two recognised-people splits, full deep base) plus POPULATION inputs that a fold's recording does
not contain.  Those come from the classical fit of the same fold in the round-12 bed (track2/insession_r12_pop: head inputs of the other nine
people and of the held-out person under the fold's own references, fitted without the person):
  the held-out person's bed head inputs reproduce the recorded Gram matrices of the real fold package with correlation 0.99999 (the per-coordinate
  scaling differs by about 1 %), so the population terms below are what the package would compute up to that scaling.
prep(fold, mode, seed, need) -> the sessions of insession_r11_lib with extra entries
  G['U']    source-person read-outs: logits of the nine per-person classifiers of the classical decoder on its ten views (270 numbers per window)
  G['pz']   logits of the teacher's members (6 seeds x 3 streams x 3 classes), G['L'] deep-seed logits (recorded)
  G['S0']   the population read-outs below, O / D / E side by side (9 numbers)
  Gw, Gb    {view: (n, n)} Gram matrices of O / D / E from the bed features: under the population-learned metric of round 12
            (K = Z (S_w + c t I)^-1 Z', S_w = within-class within-session scatter of the other nine people) and plain (control)
  S0        {view: (n, 3)} population read-out of every window for the views O, D, E: kernel ridge on the other nine people's head inputs
            (each training session centred on its own mean, targets one-hot - 1/3, ridge lam_p x mean eigenvalue), applied to the window's head
            input; a (d x 3) matrix per view in a package"""
import os, json
import numpy as np
from track2.insession_r11_lib import *
from track2.insession_r13_engine import engine13, REC, XV, V22, X24
C13 = ROOT + '/.cache/track2/r13'; os.makedirs(C13, exist_ok=True)
STRANGERS = FOLDS
_B = {}

def _loc(P, rows):
    from track2.insession_r6_bed import rows_of
    if ('rows', P) not in _B: _B[('rows', P)] = {g: i for i, g in enumerate(rows_of(P))}
    return np.array([_B[('rows', P)][g] for g in rows])

def src_gram(P):
    from track2.insession_r12_run import src_gram as sg
    if ('U', P) not in _B: _B[('U', P)] = sg(P)
    return _B[('U', P)]

def prior_readout(P, lam_p=1.0):
    """{view: (n_P, 3)} population read-out of every window of the held-out person P (canonical row order), views O, D, E; and its dual size."""
    fp = f'{C13}/prior-{P}-{lam_p:g}.npz'
    if not os.path.exists(fp):
        from track2.insession_r12_pop import pop, own
        z = pop(P); Zo = own(P); g = np.unique(np.array([f'{a}|{b}' for a, b in zip(z['subj'], z['sess'])]), return_inverse=True)[1]; Y = np.eye(3)[z['y']] - 1.0 / 3; out = {}
        for v in 'ODE':
            R = z[v].astype(np.float64)
            for k in np.unique(g): R[g == k] -= R[g == k].mean(0)
            Kr = R @ R.T; sc = np.trace(Kr) / len(Kr); W0 = R.T @ np.linalg.solve(Kr / sc + lam_p * np.eye(len(Kr)), Y) / sc; out[v] = Zo[v] @ W0
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    if (P, lam_p) not in _B: _B[(P, lam_p)] = dict(np.load(fp))
    return _B[(P, lam_p)]

def prep(fold, mode, seed, need=(), lam_p=1.0, wc=10.0, wrank=0):
    ss = [dict(s, G=dict(s['G'])) for s in sessions(fold, mode, seed)]
    if not need: return ss
    P = fold[5:] if fold.startswith('LOSO-') else None
    for s in ss:
        n = len(s['rows'])
        if 'pz' in need: z = s['popz'].reshape(n, -1); s['G']['pz'] = z @ z.T
        if P is None: continue
        loc = _loc(P, s['rows'])
        if 'W' in need:            # head kernels of O / D / E from the bed features: plain ('Gb', control) and under the population-learned metric of round 12 ('Gw')
            from track2.insession_r12_run import white, _W
            Gw = white(P, wc); ix = np.ix_(loc, loc); s['Gb'] = {v: _W[P][f'{v}_ZZ'][ix] for v in 'ODE'}
            if wrank:              # LOW-RANK form: only the top `wrank` eigen-directions of the within-class scatter are kept (what a package would store: a (d x wrank) matrix per view)
                z = _W[P]; Gw = {v: z[f'{v}_ZZ'] - (z[f'{v}_ZRU'][:, -wrank:] / (z[f'{v}_ev'][-wrank:] + wc * z[f'{v}_tau'])) @ z[f'{v}_ZRU'][:, -wrank:].T for v in 'ODE'}
            s['Gw'] = {v: Gw[v][ix] for v in 'ODE'}
        if 'U' in need: s['G']['U'] = src_gram(P)[np.ix_(loc, loc)]
        if 'S0' in need:
            pr = prior_readout(P, lam_p); s['S0'] = {v: pr[v][loc] for v in 'ODE'}; z = np.concatenate([s['S0'][v] for v in 'ODE'], 1); s['G']['S0'] = z @ z.T
    return ss
