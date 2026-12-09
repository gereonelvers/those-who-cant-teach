"""Shared loader / scorer for the in-session label-free search (imports nothing that prints)."""
import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
R = '/tmp/pnpl-track2/eeg-foundation-challenge'
C = R + '/.cache/track2/insession'
sys.path.insert(0, R)
from sklearn.metrics import balanced_accuracy_score
from track2.deep_common import balance
EASY = ['P01', 'P02', 'P06', 'P07', 'P08', 'P09']
S3 = [f'S3-P{i:02d}' for i in range(1, 11)]
FOLDS = S3 + ['SCH', 'S1k2', 'S1k3']
VIEWS = ('le', 'tsg', 'erp')
_base, _views = {}, {}

def base(k):
    if k not in _base:
        _base[k] = dict(np.load(f'{C}/base-{k}.npz'))
    return _base[k]

def views(k):
    if k not in _views:
        z = np.load(f'{C}/views3-{k}.npz')
        _views[k] = {v: z[v].astype(np.float64) for v in VIEWS}
    return _views[k]

def streams(k):
    seg = base(k)['seg']
    return [np.flatnonzero(seg == s) for s in dict.fromkeys(seg.tolist())]

def cells(P, d):
    return {cl: 100 * balanced_accuracy_score(d['y'][d['cell'] == cl], P[d['cell'] == cl].argmax(1)) for cl in np.unique(d['cell'])}

def fold_score(k, P):
    return float(np.mean(list(cells(P, base(k)).values())))

def per_fold(outs):
    return {k: fold_score(k, outs[k]) for k in outs}

def proxies_from_per(per):
    easy = np.mean([per[f'S3-{p}'] for p in EASY]); allp = np.mean([per[k] for k in S3])
    return np.array([easy, allp, per['SCH'], (per['S1k2'] + per['S1k3']) / 2])

def proxies(outs):
    return proxies_from_per(per_fold(outs))

def mix(k, H, alpha):
    d = base(k)
    p = d['p_AB'] * np.maximum(H, 1e-9) ** (alpha[:, None] if isinstance(alpha, np.ndarray) else alpha)
    return balance(p / p.sum(1, keepdims=True), d['seg'], float(d['bal_step']))

def ref_per():
    return per_fold({k: base(k)['P_AB'] for k in FOLDS})

def run_ids(k):
    """True run ids (PROTEUS folds only) - diagnostics only."""
    w = np.load(R + '/data/track2/official/proteus_windows_uv.npz')
    return w['run'][base(k)['ite']]
