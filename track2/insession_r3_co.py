"""Round 3: student-refined teachers without the package ("co-teaching").
round 0: teacher T0 = tri3.  round r: head j is taught by  T0 x prod_{i in S_j} H^{r-1}_i ^ (c * a_i * ramp)   (S_j = other views: 'co'; all views: 'all')
output = deployed_balance(p_pkg x prod_j H^{R}_j ^ (a_j * ramp)).   All heads are causal; the same kernels are reused in every round."""
import numpy as np, sys, itertools
from multiprocessing import Pool
from track2.insession_r3_lib import *
B = dict(gamma=4.0, beta_h=3.0, min_n=12, step=1, bl=0, folds='S3')
VIEW = {'O': ('tsgO', 0.1), 'D': ('tsgD', 0.3), 'A': ('x:aug-g|O', 0.3), 'E': ('erp', 1.0), 'P': ('p:osc', 0.3), 'W': ('x:wide-g', 1.0)}

def build(spec, rounds, mode='co', c=1.0, gamma2=None, base=B, tname='tri3'):
    """spec: {'O': 1.0, 'D': 0.3, ...} -> list of final-round head cfgs (same order)."""
    names = list(spec); cf = {n: dict(base, vw={VIEW[n][0]: 1}, lam=VIEW[n][1], teacher=tname) for n in names}
    for r in range(1, rounds):
        new = {}
        for n in names:
            src = [m for m in names if m != n] if mode == 'co' else names
            t = {'stage': [[cf[m], c * spec[m]] for m in src], 'base': tname}
            new[n] = dict(base, vw={VIEW[n][0]: 1}, lam=VIEW[n][1], teacher=t, **({'gamma': gamma2} if gamma2 else {}))
        cf = new
    return [cf[n] for n in names]

def _h(c): head(c); return 0
def uniq(cs):
    import json
    return list({json.dumps(c, sort_keys=True): c for c in cs}.values())
def ev(tag, spec, rounds, **kw):
    cs = build(spec, rounds, **kw); r = ramp()
    return line(tag, score([head(c) for c in cs], list(spec.values()), [r] * len(cs), S3), s3_only=True)

if __name__ == '__main__':
    specs = {'OD': {'O': 1.0, 'D': 0.3}, 'ODA': {'O': 0.75, 'D': 0.3, 'A': 0.5}, 'ODAE': {'O': 0.75, 'D': 0.3, 'A': 0.3, 'E': 0.15},
             'ODAEP': {'O': 0.75, 'D': 0.3, 'A': 0.3, 'E': 0.15, 'P': 0.3}, 'ODP': {'O': 1.0, 'D': 0.3, 'P': 0.3}}
    with Pool(6) as pool:
        for rounds in (1, 2, 3):          # rounds in order so that each round finds its teachers cached
            pool.map(_h, [c for sp in specs.values() for mode in ('co', 'all') for cc in (1.0, 0.5) for c in build(sp, rounds, mode=mode, c=cc)], chunksize=1)
    for name, sp in specs.items():
        ev(f'{name} {sp} round 1 (teacher tri3)', sp, 1)
        for rounds, mode, cc in itertools.product((2, 3), ('co', 'all'), (1.0, 0.5)):
            ev(f'   rounds {rounds}, {mode}, teacher exponents x {cc}', sp, rounds, mode=mode, c=cc)
