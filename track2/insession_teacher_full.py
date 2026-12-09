"""All simulator folds (S3 strangers; Scherer day 2, P04/P10 later sessions as known people): in-session head with
the three-stream population model (tri3) as teacher; v15's own output is the base. Proxies as in insession_lib,
plus the mixed simulator at 40% represented: 0.6 * allLOSO + 0.4 * (9 * SCH + 2 * PK) / 11.

  OMP_NUM_THREADS=1 .venv/bin/python -m track2.insession_teacher_full
"""
import json, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
from multiprocessing import Pool
from track2.insession_lib import *
from track2 import insession_stream2 as s2
from track2.deep_round3 import mean
from track2.v7_reference import P as PR

def _known(split, key):
    out = None
    for k in (0, 3, 6, 9):
        d = json.load(open(f'reports/track2/deep-probs-pop-tri3-{split}-s{k}.json'))
        rows = np.array(d['test_rows']); A = np.zeros((max(rows) + 1, 3))
        A[rows] = np.array([d['P'][key][r] for r in rows], float)
        out = A if out is None else out + A
    return out / 4

def teacher_probs(fold, key="120"):
    if fold.startswith('S3-'):
        return mean(*[PR(f"pop-tri3-s{k}", key) for k in (0, 3, 6, 9)])
    return _known(fold, key)

_T = {}
def T(fold, kind):
    if (fold, kind) not in _T:
        if kind == 'fused': v = teacher_probs(fold)
        else: v = (teacher_probs(fold, "120:osc") + teacher_probs(fold, "120:sh")) / 2
        _T[(fold, kind)] = v
    return _T[(fold, kind)]

def run(cfg):
    name, aO, aD, gam, tfull, kind, wbase = cfg
    s2.ALPHA = {'O': aO, 'D': aD}; s2.GAMMA = gam; s2.T_FULL = tfull
    outs = {}
    for k in FOLDS:
        d = base(k); step = float(d['bal_step']); p = d['p_AB']
        if kind == 'v15': t = p
        else:
            tk = 'power' if (kind == 'auto' and k == 'SCH') else ('fused' if kind == 'auto' else kind)
            t = T(k, tk)[d['ite']]
        pb = p + wbase * (T(k, 'fused')[d['ite']] if wbase else 0.)
        Tb = balance(t, d['seg'], step); Zt = views(k)['tsg']; pm = np.empty_like(p)
        for idx in streams(k):
            h = s2.InSessionHead2()
            for i in idx: pm[i] = h.step(Zt[i], pb[i], Tb[i])
        outs[k] = balance(pm, d['seg'], step)
    return name, per_fold(outs)

if __name__ == '__main__':
    ref = ref_per(); R0 = proxies_from_per(ref)
    print('gated-v15-cal reference: easy %.2f allLOSO %.2f SCH %.2f PK %.2f' % tuple(R0))
    for k in ('SCH', 'S1k2', 'S1k3'):
        d = base(k)
        for kind in ('fused', 'power'):
            print(f'  tri3 {kind} alone on {k}: %.2f' % fold_score(k, balance(T(k, kind)[d['ite']], d['seg'], float(d['bal_step']))))
    grid = [('v16: teacher v15, shipped head (0.75/0.15, g4)', 0.75, 0.15, 4., 90., 'v15', 0.),
            ('teacher tri3 fused, shipped head', 0.75, 0.15, 4., 90., 'fused', 0.),
            ('teacher tri3 power (osc+sh), shipped head', 0.75, 0.15, 4., 90., 'power', 0.),
            ('teacher tri3 (power on SCH), shipped head', 0.75, 0.15, 4., 90., 'auto', 0.)]
    for aO in (0.75, 1.0, 1.5):
        for aD in (0.15, 0.3, 0.5):
            for gam in (4., 8.):
                grid.append((f'teacher tri3 auto, aO {aO} aD {aD} gamma {gam:g}', aO, aD, gam, 90., 'auto', 0.))
    grid += [('teacher tri3 auto, 1.0/0.3 g4, base + 0.5 tri3', 1.0, 0.3, 4., 90., 'auto', 0.5),
             ('teacher tri3 auto, 1.0/0.3 g4, base + 1.0 tri3', 1.0, 0.3, 4., 90., 'auto', 1.0),
             ('teacher tri3 auto, 1.0/0.3 g4, ramp 45', 1.0, 0.3, 4., 45., 'auto', 0.)]
    res = {}
    with Pool(6) as pool:
        for name, per in pool.imap(run, grid):
            pr = proxies_from_per(per) - R0; sim = 0.6 * pr[1] + 0.4 * (9 * pr[2] + 2 * pr[3]) / 11
            res[name] = dict(d=pr.tolist(), sim40=sim, per={k: per[k] - ref[k] for k in FOLDS})
            print(f'{name:52s} easy {pr[0]:+.2f} allLOSO {pr[1]:+.2f} SCH {pr[2]:+.2f} PK {pr[3]:+.2f} (S1k2 {per["S1k2"]-ref["S1k2"]:+.1f} S1k3 {per["S1k3"]-ref["S1k3"]:+.1f}) | sim40 {sim:+.2f}', flush=True)
    json.dump(res, open('reports/track2/insession-teacher-full.json', 'w'), indent=1)
