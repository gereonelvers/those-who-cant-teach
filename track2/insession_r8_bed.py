"""Round 8: SELF-REFINED TEACHER in the package-level beds (strangers: round-6 folds; known people: round-7 splits), everything recomputed in the
delivered order.  The teacher object attached to the package (model.pop) is replaced by RefinedPop: track2.pop_plain.PopBranch (causal alignment,
forward pass with step_features) + track2.insession_stream6.SelfRefinedTeacher; its "fused" output is the refined posterior, which the package's
RobustHeads (with detector) consumes in place of tri3's posterior.  Classical heads: the head_perm 2 fit (v22 design) for strangers and known people.
Variants (VAR): in-session design, refiner settings, and the side check 'add' = refined posterior added to the package blend, weight x (1 - gate).
  python -m track2.insession_r8_bed check | main | grid | seeds2 | add"""
import json, os, sys, time, io, contextlib
import numpy as np
from multiprocessing import Pool
from track2.insession_r6_bed import ROOT, BED, VIEWS, PEOPLE, EASY, V19_INS, SETTINGS, data, cell_scores, view_feats, rows_of, pop_path
from track2.insession_r6_bed import session_orders as stranger_orders
from track2 import insession_r7_bed as kb
from track2.insession_r7_fit import variant_weights
from track2.insession_stream6 import SelfRefinedTeacher, SPEC
ORDERS = kb.ORDERS; STORE = BED + '/results-r8.jsonl'
ROBA = {**V19_INS, 'robust': True, 'state_k': 10, 'auto': True, 'z0': 2.0, 'z1': 4.0}

def state_vec(x, W):
    from track2 import proteus_submission as sub
    cs = sub.band_covs(x[None], 120.0, sub.STATE_BAND)[0, 0]; isq = W['state_ref_isqrt']; cu, wts = sub._upper(cs.shape[-1]); return sub.spd_fn(isq @ cs @ isq, np.log)[cu[0], cu[1]] * wts / W['state_sd']

class RefinedPop:
    def __init__(self, path, W, refine=None, model=None):
        from track2.pop_plain import PopBranch
        from track2 import proteus_submission as sub
        self.pop = PopBranch(path, 'cpu'); self.W, self.refine, self.model = W, refine, model; self.Dm = sub._tri_mask(W['tsg_prior'].size, len(sub.TS_BANDS), 'diag'); self.reset_state()
    def reset_state(self):
        self.pop.reset_state(); self.memo = None; self.log = []
        self.gate_w = bool(self.refine and self.refine.get('gate_w')); self.ref = SelfRefinedTeacher(**{k: v for k, v in self.refine.items() if k != 'gate_w'}) if self.refine is not None else None
    def new_window(self): self.memo = None
    def step_raw(self, x):
        if self.memo is not None: return self.memo
        x = np.asarray(x); probs, feats = self.pop.step_features(self.pop.ea.step(x)); plain = np.asarray(probs['fused'], np.float64); s = state_vec(np.asarray(x, np.float64), self.W); out = probs; refined = plain
        if self.ref is not None:
            dfeat = None
            if self.ref.mode == 'auto' and self.model is not None and 'tsg' in getattr(self.model, '_ins_feats', {}): dfeat = self.model._ins_feats['tsg'][self.Dm]
            refined = self.ref.step({v: feats[v] for v in self.ref.spec}, s, plain, dfeat)
            if self.gate_w:      # detector-gated refinement: the heads' exponents are scaled by the detector weight w (time-coherent delivery -> refined, exchangeable -> plain)
                l = np.log(np.maximum(plain, 1e-300)) + self.ref.w * (np.log(np.maximum(refined, 1e-300)) - np.log(np.maximum(plain, 1e-300))); e = np.exp(l - l.max()); refined = e / e.sum()
            out = dict(probs, fused=refined)
        self.log.append((plain, refined, s)); self.memo = out; return out

def _cls():
    from track2 import proteus_submission as sub
    class Model8(sub.StreamModel):
        _add = 0.0
        def step(self, feats, raw=None):
            if getattr(self, 'pop', None) is not None and hasattr(self.pop, 'new_window'): self.pop.new_window()
            return super().step(feats, raw)
        def _finish(self, p):
            if self._add and getattr(self, 'pop', None) is not None:
                p = p + self._add * (1.0 - self._known) * np.asarray(self.pop.step_raw(self._raw)['fused'], np.float64)
            return super()._finish(p)
    return Model8

VAR = {}
def V(name, ins='auto', refine=None, add=0.0): VAR[name] = dict(ins=ins, refine=refine, add=add)
def R(**kw): return dict(dict(spec=SPEC, balance='state'), **kw)
def scaled(f, keys=('osc', 'sh', 'slow'), lam=None): return {v: ((lam or SPEC[v][0]), SPEC[v][1] * f, SPEC[v][2]) for v in keys}
V('v22 (plain teacher)'); V('v22 + refined teacher', refine=R())
V('refined, balance auto', refine=R(balance='auto')); V('refined, exponents x0.5', refine=R(spec=scaled(0.5))); V('refined, exponents x1.67', refine=R(spec=scaled(1.67)))
V('refined, osc + sh', refine=R(spec=scaled(1.0, ('osc', 'sh')))); V('refined, osc only', refine=R(spec=scaled(1.0, ('osc',)))); V('refined, ridge 0.1', refine=R(spec=scaled(1.0, lam=0.1)))
V('refined, ridge 1.0', refine=R(spec=scaled(1.0, lam=1.0))); V('refined, one round (no co-teaching)', refine=R(rounds=1)); V('refined, sharpening 8', refine=R(sharpen=8.0))
V('refined, detector-gated', refine=R(balance='auto', gate_w=True))
V('base', ins=None); V('base + 0.5 refined', ins=None, refine=R(), add=0.5); V('base + 1.0 refined', ins=None, refine=R(), add=1.0); V('base + 1.0 plain', ins=None, add=1.0)
V('v22 + refined teacher + 0.5 refined added', refine=R(), add=0.5); V('v22 + refined teacher + 1.0 refined added', refine=R(), add=1.0); V('v22 + 1.0 plain added', add=1.0)

def teacher_path(fold, tset):
    if fold in kb.SPLITS: return f'{BED}/popb-{fold}.pt' if tset == 'b' else kb.pop_split(fold)      # second split teacher (seeds 3-5): exported by hand from /runs/tri3-<split>-s3
    if tset == 'a': return pop_path(fold)
    dst = f'{BED}/popb-{fold}.pt'
    if not os.path.exists(dst):
        from track2 import pop_plain
        import shutil
        d = f'{BED}/tri3b-export-{fold}'; os.makedirs(d, exist_ok=True); shutil.copy(f'{BED}/tri3b/{fold}.pt', f'{d}/{fold}.pt'); info = pop_plain.export(d, dst); assert fold not in info['people'] and info['seeds'] == [3, 4, 5], info
    return dst

def make8(fold, setting, name, tset='a'):
    v = VAR[name]; X, meta, ch, sf = data(); W = variant_weights(fold, 'perm2'); M = _cls(); M._add = v['add']; ov = dict(max_threads=1, budget_off=True)
    if fold not in kb.SPLITS: ov.update(SETTINGS[setting])
    bal = float(ov.get('bal_step', json.loads(str(W['config_json']))['bal_step'])); ov['insession'] = dict(ROBA, auto_bal_step=bal) if v['ins'] == 'auto' else None
    with contextlib.redirect_stdout(io.StringIO()):
        m = M(W, dict(sfreq=sf, n_chans=len(ch), n_times=X.shape[-1], n_classes=3, device='cpu'), ov)
    refine = dict(v['refine'], bal_step=bal) if v['refine'] is not None else None
    m.pop = RefinedPop(teacher_path(fold, tset), W, refine, m); m.reset_state(); return m

def bal_state(P, S, K=10):
    out = np.empty_like(P); ss = (S * S).sum(1)
    for i in range(len(P)):
        nb = np.arange(i) if i <= K else np.argpartition(ss[:i] - 2 * S[:i] @ S[i], K - 1)[:K]; q = (1.0 + P[i] + P[nb].sum(0)) / (4 + len(nb)); out[i] = P[i] / np.maximum(q, 1e-6)
    return out

def jkey(j): return json.dumps([j['fold'], j['setting'], j['name'], j['order'], j.get('tset', 'a')])
def _job(j):
    X, meta, ch, sf = data(); fold = j['fold']; m = make8(fold, j['setting'], j['name'], j.get('tset', 'a'))
    if fold in kb.SPLITS: F = kb.feats_split(fold); r = kb.test_rows(fold); sess = [o for _, _, o in kb.session_orders(fold, j['order'])]
    else: F = view_feats(fold); r = rows_of(fold); sess = stranger_orders(fold, j['order'])
    pos = {g: i for i, g in enumerate(r)}; Fv = {v: F[v][:] for v in VIEWS}; rows, out, acc = [], [], []; uses_pop = VAR[j['name']]['ins'] is not None or VAR[j['name']]['add']
    for o in sess:
        m.reset_state()
        for g in o: out.append(m.step({v: Fv[v][pos[g]] for v in VIEWS}, np.asarray(X[g], np.float64))); rows.append(g)
        if uses_pop:
            y = meta['y'][o]; P0 = np.array([l[0] for l in m.pop.log]); P1 = np.array([l[1] for l in m.pop.log]); S = np.array([l[2] for l in m.pop.log])
            acc.append([float((P0.argmax(1) == y).mean()), float((P1.argmax(1) == y).mean()), float((bal_state(P0, S).argmax(1) == y).mean()), float((bal_state(P1, S).argmax(1) == y).mean())])
    return jkey(j), dict(cells=cell_scores(np.array(rows), np.array(out)), teacher=(np.mean(acc, 0).tolist() if acc else None))

def run(jobs, procs=6):
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try: d = json.loads(line); done[d['key']] = d['res']
            except Exception: pass
    todo = [j for j in jobs if jkey(j) not in done]; t0 = time.time()
    if todo:
        todo.sort(key=lambda j: j['fold'] not in ('S1k2', 'P04', 'P10'))
        with Pool(procs) as pool, open(STORE, 'a') as f:
            for i, (k, res) in enumerate(pool.imap_unordered(_job, todo)):
                f.write(json.dumps(dict(key=k, res=res)) + '\n'); f.flush(); done[k] = res
                if (i + 1) % 200 == 0: print(f'[r8] {i + 1}/{len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def jobs_for(name, folds, setting='A', tset='a', orders=ORDERS):
    return [dict(fold=f, setting=setting, name=name, order=o, tset=tset) for f in folds for os_ in orders.values() for o in os_]

def score(done, name, group, setting='A', tset='a', orders=ORDERS):
    """group: 'strangers' (mean over ten people of their cell means; also per person) or a split name (cell mean; P04, P10)."""
    out = {}; folds = PEOPLE if group == 'strangers' else [group]
    for kind, os_ in orders.items():
        v, per, ta = [], [], []
        for o in os_:
            rs = [done[jkey(dict(fold=f, setting=setting, name=name, order=o, tset=tset))] for f in folds]
            if group == 'strangers': pp = [np.mean(list(r['cells'].values())) for r in rs]
            else: c = rs[0]['cells']; pp = [np.mean([x for a, x in c.items() if a.startswith(P)]) for P in ('P04', 'P10')]
            v.append(np.mean(pp) if group == 'strangers' else np.mean(list(rs[0]['cells'].values()))); per.append(pp)
            if rs[0]['teacher'] is not None: ta.append(np.mean([r['teacher'] for r in rs], 0))
        out[kind] = dict(mean=round(float(np.mean(v)), 2), per=np.mean(per, 0).round(1).tolist(), teacher=(100 * np.mean(ta, 0)).round(1).tolist() if ta else None)
    out['worst'] = min(out[k]['mean'] for k in orders); return out

def show(done, names, group, setting='A', tset='a', teacher=True):
    res = {}
    for n in names:
        r = score(done, n, group, setting, tset); res[n] = r
        print('  %-44s' % n[:44] + ' | '.join('%5.2f' % r[k]['mean'] for k in ORDERS) + ' | worst %5.2f' % r['worst'] +
              (' || teacher acc plain>refined: ' + ' '.join('%.1f>%.1f' % (r[k]['teacher'][0], r[k]['teacher'][1]) for k in ORDERS) + ' ; state-balanced ' + ' '.join('%.1f>%.1f' % (r[k]['teacher'][2], r[k]['teacher'][3]) for k in ORDERS) if teacher and r['chronological']['teacher'] else ''), flush=True)
    return res

if __name__ == '__main__':
    cmd = sys.argv[1]; fp = ROOT + '/reports/track2/insession-search-r8.json'; full = json.load(open(fp)) if os.path.exists(fp) else {}
    if cmd == 'check':
        from track2.insession_r7_var import jkey as k7
        d7 = {}
        for line in open(BED + '/results-var.jsonl'):
            try: d = json.loads(line); d7[d['key']] = d['cells']
            except Exception: pass
        for fold in ('P09', 'S1k3'):
            k, res = _job(dict(fold=fold, setting='A', name='v22 (plain teacher)', order='random:1')); ref = d7[k7(dict(fold=fold, fitv='perm2', centre='ema', bal='ema', design='robust+detector', order='random:1'))]
            print(fold, 'v22 through RefinedPop (plain) vs round-7 store: max cell difference %.1e' % max(abs(res['cells'][c] - ref[c]) for c in ref), '| teacher acc', np.round(res['teacher'], 3))
        t0 = time.time(); _job(dict(fold='P09', setting='A', name='v22 + refined teacher', order='chrono')); print('refined: %.1f ms per window' % (1e3 * (time.time() - t0) / 189))
    elif cmd == 'main':
        names = ['v22 (plain teacher)', 'v22 + refined teacher']
        done = run([j for n in names for s in SETTINGS for j in jobs_for(n, PEOPLE, s)] + [j for n in names for j in jobs_for(n, list(kb.SPLITS))]); out = {}
        for s in SETTINGS:
            print(f'\nTEN STRANGERS, {s} settings: chronological | grouped by task | random (5) | runs shuffled (5) | worst'); out[f'strangers {s}'] = show(done, names, 'strangers', s)
            a, b = out[f'strangers {s}'][names[0]], out[f'strangers {s}'][names[1]]
            for k in ORDERS: print('     gain per person, %-18s %s' % (k, ' '.join('%+5.1f' % (y - x) for x, y in zip(a[k]['per'], b[k]['per']))))
        for g in kb.SPLITS:
            print(f'\nKNOWN PEOPLE {g} (cell mean; per = P04, P10):'); out[g] = show(done, names, g)
            for n in names: print('     %-26s' % n[:26] + ' | '.join('(%.1f, %.1f)' % tuple(out[g][n][k]['per']) for k in ORDERS))
        full['2: v22 vs v22 + self-refined teacher (teacher = [raw plain, raw refined, state-balanced plain, state-balanced refined] window accuracy)'] = out; json.dump(full, open(fp, 'w'), indent=1)
    elif cmd in ('grid', 'seeds2'):
        tset = 'a' if cmd == 'grid' else 'b'; names = [n for n in VAR if VAR[n]['ins'] == 'auto' and not VAR[n]['add']]
        if cmd == 'seeds2': names = ['v22 (plain teacher)', 'v22 + refined teacher', 'refined, exponents x0.5', 'refined, exponents x1.67', 'refined, one round (no co-teaching)', 'refined, balance auto']
        done = run([j for n in names for j in jobs_for(n, PEOPLE, 'A', tset)])
        print(f'TEN STRANGERS, "A" settings, teacher seed set {"0-2" if tset == "a" else "3-5"}: chronological | grouped by task | random (5) | runs shuffled (5) | worst'); res = show(done, names, 'strangers', 'A', tset)
        ref = names[1:]; M = np.array([[[np.mean([np.mean(list(done[jkey(dict(fold=P, setting='A', name=n, order=o, tset=tset))]['cells'].values())) for o in os_]) for os_ in ORDERS.values()] for P in PEOPLE] for n in ref])   # cfg x person x order
        base_ = np.array([[np.mean([np.mean(list(done[jkey(dict(fold=P, setting='A', name=names[0], order=o, tset=tset))]['cells'].values())) for o in os_]) for os_ in ORDERS.values()] for P in PEOPLE])
        vals = np.zeros((10, 4)); picks = []
        for i in range(10):
            j = int(np.delete(M, i, 1).mean(1).min(1).argmax()); picks.append(ref[j]); vals[i] = M[j, i]
        nm = vals.mean(0); bm = base_.mean(0); h = int(M.mean(1).min(1).argmax())
        print('  NESTED selection over the refinement grid (by worst order on nine people): ' + ' | '.join('%5.2f' % v for v in nm) + ' | worst %5.2f   (plain teacher: %s | worst %5.2f)' % (nm.min(), ' | '.join('%5.2f' % v for v in bm), bm.min()))
        print('  nested picks:', sorted(set(picks)), '| hindsight best by worst case:', ref[h], '%.2f' % M[h].mean(0).min())
        full[f'3: refinement grid, strangers, A settings, teacher seeds {"0-2" if tset == "a" else "3-5"}'] = dict(table=res, nested=dict(orders=dict(zip(ORDERS, nm.round(2).tolist())), worst=round(float(nm.min()), 2), picks=sorted(set(picks))),
                                                                                                    plain=dict(orders=dict(zip(ORDERS, bm.round(2).tolist())), worst=round(float(bm.min()), 2)), hindsight=ref[h])
        json.dump(full, open(fp, 'w'), indent=1)
    elif cmd == 'gated':
        names = ['v22 (plain teacher)', 'v22 + refined teacher', 'refined, detector-gated']; out = {}
        done = run([j for n in names for s_ in SETTINGS for j in jobs_for(n, PEOPLE, s_)] + [j for n in names for j in jobs_for(n, PEOPLE, 'A', 'b')] + [j for n in names for j in jobs_for(n, list(kb.SPLITS))] + [j for n in names for j in jobs_for(n, ['S1k2'], 'A', 'b')])
        for tag, g, s_, t in (('strangers A, seeds 0-2', 'strangers', 'A', 'a'), ('strangers B-like, seeds 0-2', 'strangers', 'B-like', 'a'), ('strangers A, seeds 3-5', 'strangers', 'A', 'b'), ('S1k2, seeds 0-2', 'S1k2', 'A', 'a'), ('S1k2, seeds 3-5', 'S1k2', 'A', 'b'), ('S1k3, seeds 0-2', 'S1k3', 'A', 'a')):
            print(f'{tag}: chronological | grouped by task | random (5) | runs shuffled (5) | worst'); out[tag] = show(done, names, g, s_, t, teacher=False)
        full['4: plain / refined / detector-gated refined teacher under the v22 design'] = out; json.dump(full, open(fp, 'w'), indent=1)
    elif cmd == 'known2':
        names = ['v22 (plain teacher)', 'v22 + refined teacher', 'refined, one round (no co-teaching)']; done = run([j for n in names for t in ('a', 'b') for j in jobs_for(n, ['S1k2'], 'A', t)]); out = {}
        for t in ('a', 'b'):
            print(f'KNOWN PEOPLE S1k2, teacher seed set {"0-2" if t == "a" else "3-5"} (cell mean): chronological | grouped by task | random (5) | runs shuffled (5) | worst'); out[t] = show(done, names, 'S1k2', 'A', t)
            for n in names: print('     %-36s' % n[:36] + ' | '.join('(%.1f, %.1f)' % tuple(out[t][n][k]['per']) for k in ORDERS))
        full['2: known people S1k2 on two teacher seed sets'] = out; json.dump(full, open(fp, 'w'), indent=1)
    elif cmd == 'add':
        names = ['base', 'base + 1.0 plain', 'base + 0.5 refined', 'base + 1.0 refined', 'v22 (plain teacher)', 'v22 + 1.0 plain added', 'v22 + refined teacher', 'v22 + refined teacher + 0.5 refined added', 'v22 + refined teacher + 1.0 refined added']
        done = run([j for n in names for j in jobs_for(n, PEOPLE, 'A')] + [j for n in names for j in jobs_for(n, list(kb.SPLITS))]); out = {}
        print('SIDE CHECK, teacher posterior added to the package blend, weight x (1 - gate).  TEN STRANGERS, "A": chronological | grouped by task | random (5) | runs shuffled (5) | worst'); out['strangers'] = show(done, names, 'strangers', 'A', teacher=False)
        for g in kb.SPLITS: print(f'KNOWN PEOPLE {g}:'); out[g] = show(done, names, g, teacher=False)
        full['side check: teacher posterior added to the base output'] = out; json.dump(full, open(fp, 'w'), indent=1)
