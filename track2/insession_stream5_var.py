"""Extra co-taught heads for strangers only: per-head shrink for recognised people (O / D keep 0.75; extra heads
E = erp view, A = delay-embedded tangent space, L = le view are switched off as the gate closes).

  OMP_NUM_THREADS=1 .venv/bin/python -m track2.insession_stream5_var
"""
import json, warnings
warnings.filterwarnings('ignore')
import numpy as np
from multiprocessing import Pool
from track2.insession_lib import *
from track2.insession_teacher_full import T as TT
from track2.insession_fam import xview

IU = np.triu_indices(41); DG = np.tile(IU[0] == IU[1], 7); IU2 = np.triu_indices(82); DG2 = np.tile(IU2[0] == IU2[1], 3)
GAMMA, BETA_H, MIN_N, T_FULL = 4.0, 3.0, 12, 90.0
def nrm(P): return P / P.sum(1, keepdims=True)

def _sink(P):
    q = np.maximum(P, 1e-6) ** GAMMA; q /= q.sum(1, keepdims=True); t = len(q)
    for _ in range(8): q = q / q.sum(0, keepdims=True) * (t / 3); q = q / q.sum(1, keepdims=True)
    return q - q.mean(0)

class Heads:
    """insession_stream3.CoTaughtHeads with a per-head shrink: spec = {view: (ridge, exponent, shrink)}; the head's
    exponent is a * r * (1 - shrink * g), in the output AND in what it teaches the other heads."""
    def __init__(self, spec, cap=256):
        self.spec = spec; self.Z = {v: [] for v in spec}; self.G = {v: np.zeros((cap, cap)) for v in spec}
        self.T = []; self.T2 = {v: [] for v in spec}; self.t = 0; self.gsum = 0.0
    def step(self, feats, p_pkg, P_pkg, t3, gate_raw):
        t = self.t; self.gsum += gate_raw; g = float(np.clip((self.gsum / (t + 1) - 0.3) / 0.4, 0, 1))
        Tt = (1 - g) * t3 + g * P_pkg; r = min(1.0, t / T_FULL); H1, H2 = {}, {}
        if t >= MIN_N: q1 = _sink(np.array(self.T))
        for v, (lam, a, sh) in self.spec.items():
            z = np.asarray(feats[v], np.float64); Gv = self.G[v]
            gk = np.array([zz @ z for zz in self.Z[v]]) if t else np.zeros(0); H1[v] = H2[v] = np.full(3, 1 / 3)
            if t >= MIN_N:
                Gp = Gv[:t, :t]; m0 = Gp.mean(0); mm = Gp.mean(); Kc = Gp - m0 - m0[:, None] + mm; sc = np.trace(Kc) / t; Kc = Kc / sc
                A = np.linalg.solve(Kc + lam * np.eye(t), np.hstack([q1, _sink(np.array(self.T2[v]))]))
                s = ((gk - m0 - gk.mean() + mm) / sc) @ A
                for H, ss in ((H1, s[:3]), (H2, s[3:])):
                    e = np.exp(BETA_H * (ss - ss.max())); H[v] = e / e.sum()
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2); G2[:t, :t] = Gv[:t, :t]; self.G[v] = Gv = G2
            Gv[t, :t] = gk; Gv[:t, t] = gk; Gv[t, t] = z @ z; self.Z[v].append(z)
        # teaching weights: O / D teach at full strength as in v18 (shrink only applies to the output there); extra heads
        # teach in proportion to (1 - g) when their shrink is 1
        L1 = {v: a * r * (1. if sh < 1. else (1. - g)) * np.log(np.maximum(H1[v], 1e-9)) for v, (lam, a, sh) in self.spec.items()}; tot = sum(L1.values())
        for v in self.spec:
            lp = np.log(Tt) + tot - L1[v]; e = np.exp(lp - lp.max()); self.T2[v].append(e / e.sum())
        self.T.append(Tt); self.t += 1
        lp = np.log(np.maximum(p_pkg, 1e-300)) + sum(a * r * (1 - sh * g) * np.log(np.maximum(H2[v], 1e-9)) for v, (lam, a, sh) in self.spec.items())
        e = np.exp(lp - lp.max()); return e / e.sum()

SPECS = {
    'v18: O D': {'O': (0.1, 1.0, .75), 'D': (0.3, 0.3, .75)},
    'O D + E 0.15 (strangers only)': {'O': (0.1, 1.0, .75), 'D': (0.3, 0.3, .75), 'E': (1.0, 0.15, 1.)},
    'O D + E 0.3 (strangers only)': {'O': (0.1, 1.0, .75), 'D': (0.3, 0.3, .75), 'E': (1.0, 0.3, 1.)},
    'O D + A 0.3 (strangers only)': {'O': (0.1, 1.0, .75), 'D': (0.3, 0.3, .75), 'A': (0.3, 0.3, 1.)},
    'O 0.75 D + A 0.3 + E 0.15 (strangers only)': {'O': (0.1, 0.75, .75), 'D': (0.3, 0.3, .75), 'A': (0.3, 0.3, 1.), 'E': (1.0, 0.15, 1.)},
    'O 1.0 D + A 0.3 + E 0.15 (strangers only)': {'O': (0.1, 1.0, .75), 'D': (0.3, 0.3, .75), 'A': (0.3, 0.3, 1.), 'E': (1.0, 0.15, 1.)},
    'O 0.75 D + A + E, all shrink 0.75 (round 3)': {'O': (0.1, 0.75, .75), 'D': (0.3, 0.3, .75), 'A': (0.3, 0.3, .75), 'E': (1.0, 0.15, .75)},
    'O D + L 0.15 (strangers only)': {'O': (0.1, 1.0, .75), 'D': (0.3, 0.3, .75), 'L': (0.3, 0.15, 1.)},
}

def run(name):
    spec = SPECS[name]; z = np.load(C + '/gate-deep2.npz'); outs = {}
    for k in FOLDS:
        d = base(k); seg, stp, ite = d['seg'], float(d['bal_step']), d['ite']; V = views(k)
        F = {'O': V['tsg'][:, ~DG], 'D': V['tsg'][:, DG], 'E': V['erp'], 'L': V['le']}
        if 'A' in spec: F['A'] = xview('aug', 'g', k, build=False).astype(np.float64)[:, ~DG2]
        t3 = nrm(balance(TT(k, 'power' if k == 'SCH' else 'fused')[ite], seg, stp)); Pb = nrm(balance(d['p_AB'], seg, stp))
        graw = np.maximum(z['g_' + k], z['s_' + k]) * z['a_' + k]; pm = np.empty((len(ite), 3))
        for idx in streams(k):
            h = Heads(spec)
            for i in idx: pm[i] = h.step({v: F[v][i] for v in spec}, d['p_AB'][i], Pb[i], t3[i], graw[i])
        outs[k] = balance(pm, seg, stp)
    return name, per_fold(outs)

if __name__ == '__main__':
    ref = ref_per(); R0 = proxies_from_per(ref); res = {}
    with Pool(4) as pool:
        for name, per in pool.imap(run, list(SPECS)):
            pr = proxies_from_per(per) - R0; sim = 0.6 * pr[1] + 0.4 * (9 * pr[2] + 2 * pr[3]) / 11
            res[name] = dict(d=pr.tolist(), sim40=sim, per={k: per[k] - ref[k] for k in FOLDS})
            print(f'{name:46s} easy {pr[0]:+.2f} allLOSO {pr[1]:+.2f} SCH {pr[2]:+.2f} PK {pr[3]:+.2f} | sim40 {sim:+.2f} | S3 ' + ' '.join(f'{per[k]-ref[k]:+.0f}' for k in S3), flush=True)
    json.dump(res, open('reports/track2/insession-stream5-var.json', 'w'), indent=1)
