"""Round 13: POPULATION METRIC for the in-session heads' covariance views (what a package would store).
For each of the head views O (tangent-space off-diagonal), D (diagonal), E (slow potentials), from the head inputs of the TRAINING people:
    R   = head inputs, each (person, session, class) group centred on its own mean          (within-class, within-session variation: N x d)
    S_w = R'R = V diag(ev) V'                                                               (only the top `rank` eigen-pairs are kept)
    lam = c x trace(RR') / N                                                                 (c = 10)
    a   = 1 - sqrt(lam / (ev + lam))                                                         (shrink factor of each kept direction)
    z'  = z - V (a * (V'z))                                                                  the head input the kernel-ridge heads see
so that z1'.z2' = z1 (S_w,rank + lam I)^-1 z2 x lam: directions in which windows of the SAME class and session differ most across the training
people (run / state variation) are shrunk before the head kernels are formed.  The order detector keeps the un-mapped D vector.
Storage: V (d x rank, float32) and a (rank) per view: (5740 + 287 + 3280) x 32 x 4 B = 1.19 MB for rank 32, independent of the number of people.
metric(P, rank, c) -> {view: (V, a)} fitted WITHOUT person P (the other nine people; track2/insession_r12_pop)."""
import os
import numpy as np
C13 = '/tmp/pnpl-track2/eeg-foundation-challenge/.cache/track2/r13'

def fit_metric(Rv, groups, rank=32, c=10.0):
    """Rv {view: (N, d)}, groups (N,) group id (person | session | class) -> {view: (V (d, rank) float32, a (rank,) float64)}"""
    out = {}
    for v, R in Rv.items():
        R = np.asarray(R, np.float64).copy()
        for k in np.unique(groups): R[groups == k] -= R[groups == k].mean(0)
        G = R @ R.T; ev, U = np.linalg.eigh(G); ev, U = ev[-rank:], U[:, -rank:]; lam = c * np.trace(G) / len(G); out[v] = ((R.T @ U / np.sqrt(ev)).astype(np.float32), 1.0 - np.sqrt(lam / (ev + lam)))
    return out

def apply_metric(z, Va):
    V, a = Va; z = np.asarray(z, np.float64); return z - V.astype(np.float64) @ (a * (V.T.astype(np.float64) @ z))

def metric(P, rank=32, c=10.0):
    fp = f'{C13}/metric-{P}-{rank}-{c:g}.npz'
    if not os.path.exists(fp):
        from track2.insession_r12_pop import pop
        z = pop(P); g = np.unique(np.array([f'{a}|{b}|{y}' for a, b, y in zip(z['subj'], z['sess'], z['y'])]), return_inverse=True)[1]; m = fit_metric({v: z[v] for v in 'ODE'}, g, rank, c)
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **{f'V_{v}': m[v][0] for v in m}, **{f'a_{v}': m[v][1] for v in m}); os.replace(tmp, fp)
    z = np.load(fp); return {v: (z[f'V_{v}'], z[f'a_{v}']) for v in 'ODE'}
