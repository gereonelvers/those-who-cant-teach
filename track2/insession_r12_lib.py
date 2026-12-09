"""Round 12 library: OFFLINE semi-supervised / noisy-label benchmark on the decomposed ten-stranger bed of round 10 (track2/insession_r10_lib,
insession_r10_run.inputs).  One stream = one person x session: Gram matrices of the seven head views in the delivered order (covariance views
O / D / A / E, teacher-network views osc / sh / slow under the causal alignment and running z-score), the package blend p before balancing, the
causal tri3 teacher posterior t3, labels y (scoring and clearly marked bounds only).  Nothing here is fitted on the held-out person.
Helpers: centred kernels, closed-form leave-one-out kernel ridge, Sinkhorn balancing, scoring by cell-mean balanced accuracy."""
import os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
from track2 import insession_r10_run as rr
from track2.insession_r10_lib import PEOPLE, data, cells, base_out, ORDERS, BINS, C10, BAL_STEP
from track2.insession_r10_engine import engine, V22, XS
HARD = ['P10', 'P04', 'P03', 'P05', 'P01']; EASY5 = ['P02', 'P06', 'P07', 'P08', 'P09']
CV = ['O', 'D', 'A', 'E']; XV = ['osc', 'sh', 'slow']; VIEWS7 = CV + XV
XH = {k: (l, a / 2) for k, (l, a) in XS.items()}                                   # x heads of the v24 design: ridge 0.3, exponents 0.3 / 0.15 / 0.15
SPEC7 = {**V22, **XH}                                                               # view: (ridge, exponent)
F8 = dict(xspec=XH, xteach='swapT', xco='loo', nbset='allg', state='unscaled')      # the current design on this bed (round 10 "F8" = v24 / v25 heads)
ORACLE = dict(teacher='oracle', xspec=XS, xteach='T', state='unscaled')             # true-label bound, heads on all seven views
ORACLE4 = dict(teacher='oracle', state='unscaled')                                  # true-label bound, covariance heads only
ORDERS15 = {**ORDERS, 'random permutation': [f'random:{s}' for s in range(1, 16)]}
C12 = C10.replace('/r10', '/r12'); os.makedirs(C12, exist_ok=True)

def streams(P, order, tset='a'):
    """per-session inputs of round 10 with the teacher-feature Gram matrices (causal alignment, running z-score)."""
    return rr.inputs(P, order, tset, 'causal', None)

def cen(G):
    """double-centred Gram, scaled to unit mean diagonal (as the heads do on the earlier windows)."""
    m0 = G.mean(0); K = G - m0 - m0[:, None] + G.mean(); return K / (np.trace(K) / len(K))

def nrm(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def lsm(s, beta=3.0):
    z = beta * s; z = z - z.max(-1, keepdims=True); return z - np.log(np.exp(z).sum(-1, keepdims=True))

def sinkhorn(q, it=8):
    n = len(q)
    for _ in range(it): q = q / q.sum(0, keepdims=True) * (n / 3); q = q / q.sum(1, keepdims=True)
    return q

def targets(P, gamma=4.0):
    q = sinkhorn(np.maximum(P, 1e-6) ** gamma / (np.maximum(P, 1e-6) ** gamma).sum(1, keepdims=True)); return q - q.mean(0)

def loo(K, Q, lam):
    """leave-one-out kernel-ridge predictions of the rows of Q (closed form)."""
    M = np.linalg.inv(K + lam * np.eye(len(K))); return Q - (M @ Q) / np.maximum(np.diag(M), 1e-9)[:, None]

def bal_session(P):
    """whole-stream balance of a posterior (divide by the stream mean): transductive counterpart of the package's balancing."""
    r = P / np.maximum(P.mean(0), 1e-9); return r / r.sum(1, keepdims=True)

def person_score(ss, outs):
    rows = np.concatenate([s['rows'] for s in ss]); return float(np.mean(list(cells(rows, np.concatenate(outs)).values())))

def acc(P, y): return float((np.asarray(P).argmax(1) == y).mean())
