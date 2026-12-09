"""Round 10 diagnostic: what does RE-ALIGNING earlier windows buy the teacher?  tri3 posteriors of every delivered window under
  causal   the whitener of its arrival step (what v22 stores)
  final    the whitener after the whole session (NOT causal: the upper limit of any retrospective re-alignment)
  at(t)    the whitener of step t, for a few t (what a retrospective pass at step t would see)
Accuracy by delivered position, raw and after state-local balancing, random permutation and chronological.
  python -m track2.insession_r10_align"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
from track2.insession_r10_lib import *

def final_post(P, order, tset='a'):
    """per session (n, 4, 3): tri3 posteriors under the whole-session whitener (non-causal)."""
    fp = f'{C10}/tfinal-{P}-{order.replace(":", "")}{"" if tset == "a" else "-" + tset}.npz'
    if not os.path.exists(fp):
        import torch
        from track2.pop_plain import PopBranch
        torch.set_num_threads(1); X, meta, ch, sf = data(); pop = PopBranch(teacher_path(P, tset), 'cpu'); out = {}
        for j, o in enumerate(session_orders(P, order)):
            Xs = np.asarray(X[o], np.float64); Wt = whiteners(pop, Xs); out[f'F{j}'] = tri3_batch(pop, np.einsum('ab,nbt->nat', Wt[-1], Xs).astype(np.float32))
            out[f'C{j}'] = tri3_batch(pop, np.einsum('nab,nbt->nat', Wt, Xs).astype(np.float32))
            for t in (12, 24, 48, 96):
                if t < len(o): out[f'A{t}_{j}'] = tri3_batch(pop, np.einsum('ab,nbt->nat', Wt[t], Xs[:t + 1]).astype(np.float32))
        tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    return np.load(fp)

def _job(a):
    P, order = a; X, meta, ch, sf = data(); z = final_post(P, order); res = []
    for j, o in enumerate(session_orders(P, order)):
        y = meta['y'][o]; res.append(dict(y=y, C=z[f'C{j}'], F=z[f'F{j}'], A={t: z[f'A{t}_{j}'] for t in (12, 24, 48, 96) if f'A{t}_{j}' in z.files}))
    return a, res

if __name__ == '__main__':
    orders = ['chrono'] + [f'random:{s}' for s in range(1, 6)]
    with Pool(5) as pool: R = dict(pool.map(_job, [(P, o) for o in orders for P in PEOPLE]))
    out = {}
    for kind, os_ in (('chronological', ['chrono']), ('random permutation', orders[1:])):
        acc = {k: {b: [] for b in BINS} for k in ('causal', 'final')}; early = {t: [[], []] for t in (12, 24, 48, 96)}; per = {k: [] for k in acc}; stream_acc = {k: {s: [] for s in range(4)} for k in acc}
        for P in PEOPLE:
            pc = {k: [] for k in acc}
            for o in os_:
                for s in R[(P, o)]:
                    n = len(s['y']); pos = np.arange(n)
                    for k, A in (('causal', s['C']), ('final', s['F'])):
                        ok = A[:, 3].argmax(1) == s['y']; pc[k].append(ok.mean())
                        for a, b in BINS: acc[k][(a, b)].append(ok[(pos >= a) & (pos < b)].mean())
                        for st in range(4): stream_acc[k][st].append((A[:, st].argmax(1) == s['y']).mean())
                    for t, A in s['A'].items(): early[t][0].append((s['C'][:t + 1, 3].argmax(1) == s['y'][:t + 1]).mean()); early[t][1].append((A[:, 3].argmax(1) == s['y'][:t + 1]).mean())
            for k in acc: per[k].append(100 * np.mean(pc[k]))
        out[kind] = dict(by_position={k: [round(100 * float(np.mean(acc[k][b])), 1) for b in BINS] for k in acc}, per_person={k: np.round(per[k], 1).tolist() for k in acc}, mean={k: round(float(np.mean(per[k])), 2) for k in acc},
                         streams_osc_sh_slow_fused={k: [round(100 * float(np.mean(stream_acc[k][s])), 1) for s in range(4)] for k in acc},
                         first_windows_at_step={t: dict(causal=round(100 * float(np.mean(v[0])), 1), realigned=round(100 * float(np.mean(v[1])), 1)) for t, v in early.items()})
        print(kind, json.dumps(out[kind], indent=None), flush=True)
    json.dump(out, open(C10 + '/align-diag.json', 'w'), indent=1)
