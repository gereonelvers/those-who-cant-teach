"""Round 7, items 3-4: run-time centring / balancing modes of the BASE (StreamModel subclass, no package edits) combined with the fit variants of
track2/insession_r7_fit.py, on the known-people bed (S1k2, S1k3) and on the ten strangers of the round-6 bed.

Run-time options (Model7._o):
  centre   'ema' (package: running mean, k0 / min_step) | 'cum' (cumulative mean of the delivered windows, k0 pseudo-windows of the prior)
           | 'state:K' (window minus the mean of its K nearest delivered windows in state space + k0 prior pseudo-windows) | 'auto:<cum|state:K>'
  bal      'ema' (package: running mean, bal_step) | 'cum' | 'state:K' | 'auto:<cum|state:K>'      (final balance of the base; in-session robust heads balance themselves)
  'auto:X' = w * ema + (1 - w) * X with w from the order detector of RobustHeadsAuto (rank statistic on the state vector + un-centred tsg diagonal, z 2-4),
  computed at model level so that it also exists without in-session heads.
A combo = (fit variant, centre, bal).   python -m track2.insession_r7_var known1 | ..."""
import json, os, sys, time, io, contextlib
import numpy as np
from multiprocessing import Pool
from track2.insession_r6_bed import ROOT, BED, VIEWS, PEOPLE, EASY, V19_INS, data, cell_scores, view_feats, rows_of, pop_path
from track2.insession_r6_bed import session_orders as stranger_orders
from track2 import insession_r7_bed as kb
from track2.insession_r7_fit import variant_weights
ORDERS = kb.ORDERS; STORE = BED + '/results-var.jsonl'
ROB = {**V19_INS, 'robust': True, 'state_k': 10}

def _model_cls():
    from track2 import proteus_submission as sub
    class Model7(sub.StreamModel):
        _o = dict(centre='ema', bal='ema')
        def _init7(self):
            self._t = 0; self._hist = {b: np.zeros((256, self.w[f'{b}_prior'].size)) for b in self.views} if 'state' in self._o['centre'] else None
            self._cm = {b: self.w[f'{b}_prior'].astype(np.float64).copy() for b in self.views}; self._S = np.zeros((256, self.w['state_sd'].size)); self._ss = np.zeros(256)
            self._Dm = sub._tri_mask(self.w['tsg_prior'].size, len(sub.TS_BANDS), 'diag'); self._Dh = np.zeros((256, int(self._Dm.sum()))); self._dd = np.zeros(256)
            self._Sd = 0.0; self._m = 0; self._w = 0.0; self._P = np.zeros((256, self.K)); self._qc = np.full(self.K, 1. / self.K); self._xalt = None
        def reset_state(self):
            super().reset_state(); self._init7()
        def step(self, feats, raw=None):
            if not hasattr(self, '_t'): self._init7()
            o = self._o; t = self._t; c = self.cfg; need = any(('state' in o[k]) or ('auto' in o[k]) for k in ('centre', 'bal')); self._nb = None
            if need and t < 256:
                cs = sub.band_covs(raw[None], self.sfreq, sub.STATE_BAND)[0, 0]; isq = self.w['state_ref_isqrt']; cu, wts = sub._upper(cs.shape[-1])
                s = sub.spd_fn(isq @ cs @ isq, np.log)[cu[0], cu[1]] * wts / self.w['state_sd']; d2 = self._ss[:t] + s @ s - 2.0 * (self._S[:t] @ s)
                d = feats['tsg'][self._Dm] / self.w['tsg_pool_sd'][0][self._Dm]
                if t >= 3:
                    D = d2 / s.size + (self._dd[:t] + d @ d - 2.0 * (self._Dh[:t] @ d)) / d.size
                    self._Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); self._m += 1; z = self._Sd / np.sqrt(self._m / 12.0); self._w = float(np.clip((z - 2.0) / 2.0, 0, 1))
                self._d2 = d2; self._S[t] = s; self._ss[t] = s @ s; self._Dh[t] = d; self._dd[t] = d @ d
            self._xalt = None
            if o['centre'] != 'ema':
                alt = o['centre'].replace('auto:', ''); self._wc = self._w if o['centre'].startswith('auto') else 0.0; xa = {}
                if alt == 'cum':
                    a = 1. / (c['k0'] + t + 1)
                    for b in self.views: self._cm[b] += a * (feats[b] - self._cm[b]); xa[b] = feats[b] - self._cm[b]
                else:
                    K = int(alt.split(':')[1]); nb = np.arange(t) if t <= K else np.argpartition(self._d2, K - 1)[:K]
                    for b in self.views:
                        xa[b] = feats[b] - (c['k0'] * self.w[f'{b}_prior'] + feats[b] + self._hist[b][nb].sum(0)) / (c['k0'] + 1 + len(nb)); self._hist[b][t] = feats[b]
                self._xalt = xa
            out = super().step(feats, raw); self._t += 1; return out
        def _lin(self, prefix, F):
            if self._xalt is not None:
                view, kind = prefix.rsplit('_', 1)
                if kind in ('head', 'pool'): F = np.broadcast_to(self._wc * F[0] + (1 - self._wc) * self._xalt[view], F.shape)
            return super()._lin(prefix, F)
        def _finish(self, p):
            o = self._o; c = self.cfg
            if self.ins is None and o['bal'] != 'ema':
                t = self._t; alt = o['bal'].replace('auto:', ''); w = self._w if o['bal'].startswith('auto') else 0.0; u = np.full(self.K, 1. / self.K)
                self.q += max(1. / (3. + self.n), c['bal_step']) * (p - self.q)
                if alt == 'cum': self._qc += (p - self._qc) / (3. + t + 1); qa = self._qc
                else:
                    K = int(alt.split(':')[1]); nb = np.arange(t) if t <= K else np.argpartition(self._d2, K - 1)[:K]; qa = (3. * u + p + self._P[nb].sum(0)) / (3. + 1 + len(nb))
                self._P[t] = p; q = w * self.q + (1 - w) * qa; r = p / np.maximum(q, 1e-6); return r / r.sum()
            return super()._finish(p)
    return Model7

def make7(fold, fitv, centre, bal, ins=None, extra=None):
    from track2 import proteus_submission as sub
    X, meta, ch, sf = data(); W = variant_weights(fold, fitv); M = _model_cls(); M._o = dict(centre=centre, bal=bal); ov = dict(insession=ins, max_threads=1, budget_off=True, **(extra or {}))
    if ins is not None and ins.get('auto'): ins = dict(ins, auto_bal_step=float(json.loads(str(W['config_json']))['bal_step'])); ov['insession'] = ins
    with contextlib.redirect_stdout(io.StringIO()):
        m = M(W, dict(sfreq=sf, n_chans=len(ch), n_times=X.shape[-1], n_classes=3, device='cpu'), ov)
    if ins is not None: m.pop = sub.PopBranch(kb.pop_split(fold) if fold in kb.SPLITS else pop_path(fold), 'cpu')
    m.reset_state(); return m

INS = {'base': None, 'robust': ROB, 'robust+detector': {**ROB, 'auto': True, 'z0': 2.0, 'z1': 4.0}, 'v19': V19_INS}
def _job(j):
    X, meta, ch, sf = data(); fold = j['fold']; m = make7(fold, j['fitv'], j['centre'], j['bal'], INS[j['design']])
    if fold in kb.SPLITS: F = kb.feats_split(fold); r = kb.test_rows(fold); sess = [o for _, _, o in kb.session_orders(fold, j['order'])]
    else: F = view_feats(fold); r = rows_of(fold); sess = stranger_orders(fold, j['order'])
    pos = {g: i for i, g in enumerate(r)}; Fv = {v: F[v] for v in VIEWS}; rows, out = [], []
    for o in sess:
        m.reset_state()
        for g in o: out.append(m.step({v: Fv[v][pos[g]] for v in VIEWS}, np.asarray(X[g], np.float64))); rows.append(g)
    return jkey(j), cell_scores(np.array(rows), np.array(out))

def jkey(j): return json.dumps([j['fold'], j['fitv'], j['centre'], j['bal'], j['design'], j['order']])
def run(jobs, procs=6):
    done = {}
    if os.path.exists(STORE):
        for line in open(STORE):
            try: d = json.loads(line); done[d['key']] = d['cells']
            except Exception: pass
    todo = [j for j in jobs if jkey(j) not in done]; t0 = time.time()
    if todo:
        todo.sort(key=lambda j: (j['design'] == 'base', j['fold'] not in ('S1k2', 'P04', 'P10')))
        with Pool(procs) as pool, open(STORE, 'a') as f:
            for i, (k, cells) in enumerate(pool.imap_unordered(_job, todo)):
                f.write(json.dumps(dict(key=k, cells=cells)) + '\n'); f.flush(); done[k] = cells
                if (i + 1) % 200 == 0: print(f'[var] {i + 1}/{len(todo)} jobs, {time.time() - t0:.0f}s', flush=True)
    return done

def jobs_for(combo, design, folds, orders=ORDERS):
    fitv, centre, bal = combo; return [dict(fold=f, fitv=fitv, centre=centre, bal=bal, design=design, order=o) for f in folds for os_ in orders.values() for o in os_]

def score(done, combo, design, group, orders=ORDERS):
    """group 'S1k2' / 'S1k3': cell mean; 'strangers': mean over ten people of their cell means.  -> {order kind: mean over draws}, worst"""
    fitv, centre, bal = combo; out = {}
    for kind, os_ in orders.items():
        v = []
        for o in os_:
            if group == 'strangers': v.append(np.mean([np.mean(list(done[jkey(dict(fold=P, fitv=fitv, centre=centre, bal=bal, design=design, order=o))].values())) for P in PEOPLE]))
            else: v.append(np.mean(list(done[jkey(dict(fold=group, fitv=fitv, centre=centre, bal=bal, design=design, order=o))].values())))
        out[kind] = round(float(np.mean(v)), 2)
    out['worst'] = min(out[k] for k in orders); return out

def show(done, combos, design, groups, orders=ORDERS):
    res = {}
    for name, combo in combos.items():
        r = {g: score(done, combo, design, g, orders) for g in groups}; res[name] = r
        print('  %-46s' % name[:46] + ' || '.join('%s: ' % g[:5] + ' '.join('%5.2f' % r[g][k] for k in orders) + ' worst %5.2f' % r[g]['worst'] for g in groups), flush=True)
    return res

SCREEN1 = {'package (fit ema, centre ema, balance ema)': ('pkg', 'ema', 'ema'),
           'centre cum (package heads)': ('pkg', 'cum', 'ema'), 'fit cum + centre cum': ('cum', 'cum', 'ema'), 'fit session-mean + centre cum': ('sess', 'cum', 'ema'),
           'fit perm2 (centre ema)': ('perm2', 'ema', 'ema'), 'fit mix (centre ema)': ('mix', 'ema', 'ema'), 'fit cummix + centre cum': ('cummix', 'cum', 'ema'),
           'fit state30 + centre state:30': ('state30', 'state:30', 'ema'), 'fit statemix + centre state:30': ('statemix', 'state:30', 'ema'), 'centre state:30 (package heads)': ('pkg', 'state:30', 'ema'),
           'balance cum': ('pkg', 'ema', 'cum'), 'balance state:20': ('pkg', 'ema', 'state:20'), 'balance state:40': ('pkg', 'ema', 'state:40'),
           'balance auto:cum': ('pkg', 'ema', 'auto:cum'), 'balance auto:state:20': ('pkg', 'ema', 'auto:state:20')}

A30, B20 = 'auto:state:30', 'auto:state:20'
SCREEN2 = {'package': ('pkg', 'ema', 'ema'), 'centre auto:state:30 (package heads)': ('pkg', A30, 'ema'), 'balance auto:state:20': ('pkg', 'ema', B20),
           'centre state:30 + balance state:20 (package heads)': ('pkg', 'state:30', 'state:20'), 'AUTO centre + AUTO balance (package heads)': ('pkg', A30, B20),
           'fit statemix: state centre + state balance': ('statemix', 'state:30', 'state:20'), 'fit statemix: AUTO centre + AUTO balance': ('statemix', A30, B20),
           'fit emastate: AUTO centre + AUTO balance': ('emastate', A30, B20), 'fit emastate: state centre + state balance': ('emastate', 'state:30', 'state:20'),
           'fit perm2: AUTO centre + AUTO balance': ('perm2', A30, B20), 'fit perm2: centre ema + AUTO balance': ('perm2', 'ema', B20),
           'AUTO centre state:50 + AUTO balance state:20': ('pkg', 'auto:state:50', B20), 'AUTO centre state:15 + AUTO balance state:20': ('pkg', 'auto:state:15', B20),
           'AUTO centre state:30 + AUTO balance state:10': ('pkg', A30, 'auto:state:10'), 'AUTO centre state:30 + AUTO balance state:40': ('pkg', A30, 'auto:state:40')}

B40 = 'auto:state:40'
SCREEN3 = {'package': ('pkg', 'ema', 'ema'), 'fit perm2': ('perm2', 'ema', 'ema'), 'fit perm4': ('perm4', 'ema', 'ema'), 'fit ema2 (control: rows doubled, no permutation)': ('ema2', 'ema', 'ema'),
           'AUTO balance 20 (package heads)': ('pkg', 'ema', B20), 'fit perm2 + AUTO balance 20': ('perm2', 'ema', B20), 'fit perm2 + AUTO balance 40': ('perm2', 'ema', B40),
           'fit perm4 + AUTO balance 20': ('perm4', 'ema', B20), 'fit perm4 + AUTO balance 40': ('perm4', 'ema', B40), 'fit ema2 + AUTO balance 20': ('ema2', 'ema', B20),
           'fit perm2 + state balance 20 (no detector)': ('perm2', 'ema', 'state:20')}
INSC = {'package heads': ('pkg', 'ema', 'ema'), 'fit perm2': ('perm2', 'ema', 'ema'), 'fit perm4': ('perm4', 'ema', 'ema'), 'AUTO centre state:30 (package heads)': ('pkg', A30, 'ema')}
STRB = {'package': ('pkg', 'ema', 'ema'), 'AUTO balance 20 (package heads)': ('pkg', 'ema', B20), 'fit perm2': ('perm2', 'ema', 'ema'), 'fit perm2 + AUTO balance 20': ('perm2', 'ema', B20),
        'fit perm4 + AUTO balance 20': ('perm4', 'ema', B20), 'fit perm4 + AUTO balance 40': ('perm4', 'ema', B40)}

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'known3':
        done = run([j for c in SCREEN3.values() for j in jobs_for(c, 'base', list(kb.SPLITS))])
        print('BASE, known people: chronological / grouped by task / random (5) / runs shuffled (5); worst'); res = show(done, SCREEN3, 'base', list(kb.SPLITS)); json.dump(res, open(BED + '/r7-screen3.json', 'w'), indent=1); sys.exit()
    if cmd == 'ins':
        done = run([j for c in INSC.values() for d in ('robust', 'robust+detector') for j in jobs_for(c, d, list(kb.SPLITS))]); res = {}
        for d in ('robust', 'robust+detector'):
            print(f'{d} heads, known people: chronological / grouped by task / random (5) / runs shuffled (5); worst'); res[d] = show(done, INSC, d, list(kb.SPLITS))
        json.dump(res, open(BED + '/r7-ins.json', 'w'), indent=1); sys.exit()
    if cmd == 'strangers':
        jobs = [j for c in STRB.values() for j in jobs_for(c, 'base', PEOPLE)] + [j for n in ('package heads', 'fit perm2', 'fit perm4') for d in ('robust', 'robust+detector') for j in jobs_for(INSC[n], d, PEOPLE)]
        done = run(jobs); res = {}
        print('BASE, ten strangers (ten-person mean): chronological / grouped by task / random (5) / runs shuffled (5); worst'); res['base'] = show(done, STRB, 'base', ['strangers'])
        for d in ('robust', 'robust+detector'):
            print(f'{d} heads, ten strangers:'); res[d] = show(done, {n: INSC[n] for n in ('package heads', 'fit perm2', 'fit perm4')}, d, ['strangers'])
        json.dump(res, open(BED + '/r7-strangers.json', 'w'), indent=1); sys.exit()
    if cmd == 'known2':
        done = run([j for c in SCREEN2.values() for j in jobs_for(c, 'base', list(kb.SPLITS))])
        print('BASE, known people: order = chronological / grouped by task / random permutation (5) / runs shuffled (5); worst'); res = show(done, SCREEN2, 'base', list(kb.SPLITS))
        json.dump(res, open(BED + '/r7-screen2.json', 'w'), indent=1); sys.exit()
    if cmd == 'known1':
        done = run([j for c in SCREEN1.values() for j in jobs_for(c, 'base', list(kb.SPLITS))])
        print('BASE, known people: order = chronological / grouped by task / random permutation (5) / runs shuffled (5); worst'); res = show(done, SCREEN1, 'base', list(kb.SPLITS))
        json.dump(res, open(BED + '/r7-screen1.json', 'w'), indent=1)
