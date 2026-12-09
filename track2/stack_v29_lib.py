"""v29 micro-stack (14 Nov): ONE engine and the inputs for the joint test of small pieces on top of the gated-v28 heads.

Baseline = the v28 head set on the exact replay of the recorded real fold packages: insession_r16_lib._inputs(..., 'm2') (v26 heads + ocw 0.25 +
population metric rank 32 + the two rank-20 heads of round 15; recognised splits with the sf_recognise inputs) + the recognised-stream stack
(product teacher, known_shrink 0.6, teacher-feature heads half open).  This is what track2/fresh3_budget_run.py checks against the real v28 runs.

engine = track2/insession_r18_engine.engine (v28 options + the time-coherent mode tc_z / tc_T) with textual additions applied to a copy of its source at
import (the file is not edited; every pattern must occur exactly once).  With the new options off it is the round-18 engine (`stack_v29_run check`).
New options (g = the heads' recognition gate, z = the order detector's statistic, both of the current window):
  tmix    dict(w, t_hold, t_end, floor=1e-3, det=None | 'soft' | z0): EARLY TEACHER TERM (round 13).  log product += u_t log(max(T_t, floor)),
          u_t = w clip((t_end - t) / (t_end - t_hold), 0, 1) (1 - g) x [1 | (1 - detector weight) | z < z0];  T_t = the window's teacher target
  sched   dict(head, pkg, teach: values at the knots 0, 12, 30, 60, 90, 130, 200; det=None | z0): PRODUCT SCHEDULE (round 16, form b).  In the product
          only, every head's ramp min(1, t / 90) is replaced by head(t), the package enters with exponent pkg(t) and the teacher target with teach(t);
          the result is mixed with the design product in proportion (1 - g) : g (recognised streams keep the current rule); det z0: only while z >= z0
  rid     name of a second state kernel in inp['G'] (state + run-identity embedding, 'SR').  It replaces the state kernel in the balancing
          neighbourhoods (teacher at arrival and in the retrospective re-balancing, package, final output) and, with rid_part, in the state
          partialling of the teacher-feature views (rid_nb / rid_part False: only the other use).  The ORDER DETECTOR keeps the plain state and D kernels.
  rid_z   z0: while z >= z0 the plain state kernel is used (time-coherent streams keep the v28 rule); None = the embedding always
  rid_known_off   True: the second state kernel only while the stream is unrecognised (g = 0, i.e. the running mean of the raw gate is below gate_lo)
  rid_part_known_off   True: in the state PARTIALLING the second kernel only while g = 0 (the balancing neighbourhoods use it for every stream)
  guard   dict(td, u0, u1, t_min, min_n): the teacher-coherence guard of round 19 (insession_stream19), applied to the final product
  lamsel  factors, e.g. (1/3, 1, 3): LABEL-FREE RIDGE SELECTION inside the unchanged teaching path: per head and step the ridge among design value x
          factor with the smallest leave-one-out error on the teacher targets of the earlier windows (a reduced form of round 12's learner)
  the second return value also holds 'z', 'tcm', 'g' (n,)
Inputs: prep(fold, mode, seed, emb=None, readout=None) -> (sessions, engine options of v28)
  emb      run-identity encoder(s) (.cache/track2/runid/<emb>/<Pxx>.npz, trained without the person): adds G['SR'] = S / 500 + E E'
  readout  'sc' | 'm:net+sc' (strangers only; .cache/track2/t2/pass/tri3-6): the fused teacher posterior from read-outs refitted on session-centred
           stream features [mean with the network's own read-out]; the x-head views are unchanged
  teacher  '<name>:<read-out>' (strangers only; .cache/track2/t2/pass/<name>): ANOTHER teacher, as track2/pop_t2_replay.substituted: its three feature
           views replace the x-head kernels and the posterior of the named read-out replaces the teacher posterior
cycle(out, fold, mode, seed, z, g, z0)   the cue-cycle output filter of round 18 with the release's constants (TC_18), applied while z >= z0 and g < 0.5"""
import inspect, os
import numpy as np
from track2 import insession_r18_engine as _e18
from track2.insession_r11_lib import ROOT, FOLDS, KNOWN, ORDERS, ALL, BINS, PEOPLE, meta
C29 = ROOT + '/.cache/track2/stack-v29'; os.makedirs(C29, exist_ok=True)
KNOTS = np.array([0.0, 12.0, 30.0, 60.0, 90.0, 130.0, 200.0]); CS = 500.0
KNOWN_KW = dict(kteach='prod', shrink_od=0.6, xsh=0.5)
ZG = 5.0
TC = dict(tc_z=ZG, tc_T=45.0)
CYCLE = dict(h=0.5618, pG=0.5, gamma=2.0, rho=0.9, eps=0.01, b1=1.6169, b0=-4.6972)          # insession_stream18.TC_18
TMIX = dict(w=0.5, t_hold=12.0, t_end=30.0)                                                   # insession_stream11.TESTED11
# round 16, form b, configuration m2, lam 1: mean over the ten leave-one-person-out fits (sd over the fits at most 0.011) and over the nine heads
SCHED_B = dict(head=[-0.027, 0.192, 0.437, 0.698, 0.906, 1.010, 1.059], pkg=[1.126, 1.104, 1.055, 1.012, 1.000, 0.994, 0.986], teach=[0.050, 0.137, 0.174, 0.156, 0.128, 0.082, 0.022])
GUARD = dict(td=0.18, u0=0.10, u1=0.30, t_min=30, min_n=12)                                   # insession_stream19.GUARD_19


class _Kappa:
    def __init__(self): self.n, self.agree, self.a, self.b = 0, 0, np.zeros(3), np.zeros(3)
    def add(self, i, j):
        self.n += 1; self.agree += int(i == j); self.a[i] += 1; self.b[j] += 1; pe = float((self.a / self.n) @ (self.b / self.n)); return (self.agree / self.n - pe) / max(1.0 - pe, 1e-9)


class _Guard:
    """insession_stream19.RobustHeadsG._bal, on log products."""
    def __init__(self, g): self.g = g; self._sum = np.zeros((5, 3)); self._k = [_Kappa() for _ in range(5)]; self.t = 0; self.c = 1.0; self.d = self.u = 0.0; self.C = []
    def _rb(self, i, P):
        P = np.maximum(np.asarray(P, np.float64), 1e-9); P = P / P.sum(); self._sum[i] += P; return int(np.argmax(P / self._sum[i]))
    def apply(self, lp, lpk, t3, ts):
        g = self.g; P = np.exp(lp - lp.max()); P = P / P.sum(); H = np.log(np.maximum(P, 1e-300)) - lpk; H = H - H.mean(); t = self.t; self.t += 1
        ta, ba = self._rb(0, t3), self._rb(1, np.exp(lpk)); oa, sa, la = (self._rb(2 + i, ts[i]) for i in range(3))
        self.d = (self._k[0].add(oa, sa) + self._k[1].add(oa, la) + self._k[2].add(sa, la)) / 3.0
        if t >= g['min_n']: ha = int(np.argmax(H)) if np.ptp(H) > 1e-9 else 0; self.u = 0.5 * (self._k[3].add(ha, ba) + self._k[4].add(ha, ta))
        self.c = 1.0 if (t < g['t_min'] or self.d >= g['td']) else float(np.clip((self.u - g['u0']) / max(g['u1'] - g['u0'], 1e-9), 0.0, 1.0)); self.C.append(self.c)
        return lpk + self.c * H if self.c < 1.0 else lp


def _extra(c, t, lp, LLS, r, g, w, zc, p_t, T_t):
    """sched and tmix on the log product of window t."""
    sc = c['sched']
    if sc is not None and (sc.get('det') is None or zc >= sc['det']):
        fh, fp, fT = (float(np.interp(t, KNOTS, sc[k])) for k in ('head', 'pkg', 'teach'))
        lps = fp * np.log(p_t) + ((max(fh, 0.0) / r) if r > 0 else 0.0) * LLS + fT * np.log(np.maximum(T_t, 1e-12)); lp = (1.0 - g) * lps + g * lp
    tm = c['tmix']
    if tm is not None:
        d = tm.get('det'); f = 1.0 if d is None else (1.0 - w) if d == 'soft' else float(zc < d)
        u = tm['w'] * float(np.clip((tm['t_end'] - t) / max(tm['t_end'] - tm['t_hold'], 1e-9), 0, 1)) * (1.0 - g) * f
        if u > 0: lp = lp + u * np.log(np.maximum(T_t, tm.get('floor', 1e-3)))
    return lp


def _lamsel(fits, q1, grid):
    """label-free ridge selection: per view and step the ridge (design value x a factor of `grid`) with the smallest leave-one-out error on the
    teacher targets q1 of the earlier windows."""
    if not grid: return
    for v, f in fits.items():
        if not isinstance(f, list): continue
        (ev, U), l0 = f[3], f[4]; UQ = U.T @ q1; U2 = U * U; ls = [l0 * x for x in grid]
        err = [(((U * (l / (ev + l))) @ UQ / np.maximum(U2 @ (l / (ev + l)), 1e-9)[:, None]) ** 2).sum() for l in ls]; l = ls[int(np.argmin(err))]
        Mi = (U / (ev + l)) @ U.T; fits[v] = (f[0], Mi, np.maximum(np.diag(Mi), 1e-9))


_PATCHES = [
    ("def engine(inp, **kw):\n    c = dict(DEF, **kw)\n",
     "def engine(inp, **kw):\n    c = dict(DEF, **dict(dict(tmix=None, sched=None, rid=None, rid_z=None, rid_part=True, rid_nb=True, rid_known_off=False, rid_part_known_off=False, guard=None, lamsel=None), **kw))\n"),
    ("    GN = G[c['nbview']]; snd = np.diag(GN).copy(); Dfull = snd[:, None] + snd[None] - 2.0 * GN\n",
     "    GN = G[c['nbview']]; snd = np.diag(GN).copy(); Dfull = snd[:, None] + snd[None] - 2.0 * GN; RID = c['rid']; GN0, snd0, Dfull0 = GN, snd, Dfull; GDS = _Guard(c['guard']) if c['guard'] else None\n"
     "    if RID: GN2 = G[RID]; snd2 = np.diag(GN2).copy(); Dfull2 = snd2[:, None] + snd2[None] - 2.0 * GN2\n"),
    ("        W[t] = w; nb = np.arange(t) if t <= K else",
     "        if RID:\n"
     "            gq = float(np.clip(((gsum + gate[t]) / (t + 1) - c['gate_lo']) / c['gate_width'], 0, 1)) if gate is not None else 0.0      # this window's recognition gate\n"
     "            ua = not (c['rid_z'] is not None and zc >= c['rid_z']) and not (c['rid_known_off'] and gq > 0); GNp = GN2 if (ua and not (c['rid_part_known_off'] and gq > 0)) else GN0\n"
     "            if c['rid_nb']: GN, snd, Dfull = (GN2, snd2, Dfull2) if ua else (GN0, snd0, Dfull0)\n"
     "        W[t] = w; nb = np.arange(t) if t <= K else"),
    ("                Gs_ = G[c['cview']]; Sp = Gs_[:t, :t]", "                Gs_ = GNp if (RID and c['rid_part']) else G[c['cview']]; Sp = Gs_[:t, :t]"),
    ("        lp = np.log(p[t]) * c['pw'] * (1.0 - c['pwr'] *", "        LLS = 0.0; lp = np.log(p[t]) * c['pw'] * (1.0 - c['pwr'] *"),
    ("            lp = lp + tw[ti] * ll\n", "            lp = lp + tw[ti] * ll; LLS = LLS + tw[ti] * ll\n"),
    ("        pm = _nrm(lp); out[t] = bal(pm, mixed, nbo, 'm', t); mixed[t] = pm; raw_p[t] = p[t]\n",
     "        if c['sched'] is not None or c['tmix'] is not None: lp = _extra(c, t, lp, LLS, r, g, w, zc, p[t], TS[TN[0]]['T'][t])\n"
     "        if GDS is not None: lp = GDS.apply(lp, np.log(p[t]), TS[TN[0]]['raw'][t], [np.asarray(inp['teachers'][k_][t], float) for k_ in ('osc', 'sh', 'slow')])\n"
     "        pm = _nrm(lp); out[t] = bal(pm, mixed, nbo, 'm', t); mixed[t] = pm; raw_p[t] = p[t]\n"),
    ("                Mi = np.linalg.inv(Kc / sc + lam[v] * np.eye(t)); fits[v] = (kq / sc, Mi, np.maximum(np.diag(Mi), 1e-9))\n",
     "                if c['lamsel']: fits[v] = [kq / sc, None, None, np.linalg.eigh(Kc / sc), lam[v]]\n"
     "                else: Mi = np.linalg.inv(Kc / sc + lam[v] * np.eye(t)); fits[v] = (kq / sc, Mi, np.maximum(np.diag(Mi), 1e-9))\n"),
    ("            lT = np.log(Tp); q1 = _targets(Tp, gamma); a = {v:", "            lT = np.log(Tp); q1 = _targets(Tp, gamma); _lamsel(fits, q1, c['lamsel']); a = {v:"),
    ("    if CP is not None: CP['z'] = ZC; CP['tcm'] = TCM\n", "    if CP is not None: CP['z'] = ZC; CP['tcm'] = TCM\n    diag['z'] = ZC; diag['tcm'] = TCM; diag['g'] = Gt; diag['guard'] = np.array(GDS.C) if GDS is not None else None\n"),
]


def _build():
    src = inspect.getsource(_e18)
    for a, b in _PATCHES:
        assert src.count(a) == 1, f'pattern not found exactly once in insession_r18_engine: {a[:70]!r} ({src.count(a)})'
        src = src.replace(a, b)
    ns = {'_Guard': _Guard, '_extra': _extra, '_lamsel': _lamsel, '__name__': 'track2.stack_v29_engine_patched'}
    exec(compile(src, 'insession_r18_engine(patched by stack_v29_lib)', 'exec'), ns); return ns['engine']


engine = _build()
_E = {}


def _emb(emb, person):
    if (emb, person) not in _E:
        parts = [np.load(f'{ROOT}/.cache/track2/runid/{e}/{person}.npz')['emb'].astype(np.float64) for e in emb.split('+')]; _E[(emb, person)] = np.concatenate(parts, 1) / np.sqrt(len(parts))
    return _E[(emb, person)]


def prep(fold, mode, seed, emb=None, readout=None, teacher=None):
    from track2.insession_r16_lib import _inputs
    ss, kw = _inputs(fold, mode, seed, 'm2'); kw = dict(kw, **KNOWN_KW); M = meta(); out = []
    z = np.load(f'{ROOT}/.cache/track2/t2/pass/tri3-6/{fold}/{mode}-{seed}.npz') if (readout and fold in FOLDS) else None
    zt = np.load(f'{ROOT}/.cache/track2/t2/pass/{teacher.split(":")[0]}/{fold}/{mode}-{seed}.npz') if (teacher and fold in FOLDS) else None
    for j, s in enumerate(ss):
        s = dict(s, G=dict(s['G']), teachers=dict(s['teachers']))
        if zt is not None:        # another teacher (strangers only): its three feature views and the fused posterior of the named read-out
            assert (zt[f's{j}_rows'] == s['rows']).all(); ro = teacher.split(':')[1]
            for v in ('osc', 'sh', 'slow'): s['G'][v] = zt[f's{j}_G_{v}']
            T = zt[f's{j}_t_{ro}']; s['teachers']['t3'] = T / T.sum(1, keepdims=True); pp = zt[f's{j}_pop']; s['teachers'].update(osc=pp[:, 0], sh=pp[:, 1], slow=pp[:, 2])
        if emb:
            E = _emb(emb, str(M['subject'][s['rows'][0]]))[s['rows']]; s['G']['SR'] = s['G']['S'] / CS + E @ E.T
        if z is not None:
            assert (z[f's{j}_rows'] == s['rows']).all(); T = [z[f's{j}_t_{r}'] / z[f's{j}_t_{r}'].sum(1, keepdims=True) for r in (readout[2:].split('+') if readout.startswith('m:') else [readout])]; s['teachers']['t3'] = np.mean(T, 0)
        out.append(s)
    return out, kw


def cycle(out, fold, mode, seed, j, z, g, z0=ZG, cyc=CYCLE):
    """the cue-cycle filter on the final posteriors of session j of a pass (insession_r18_lib.cycle_filter, boundary probability from the state jump)."""
    from track2.insession_r18_lib import aux, cycle_filter
    a = aux(fold, mode, seed)[j]; pb = 1 / (1 + np.exp(-(cyc['b1'] * a['jump'] + cyc['b0']))); pb[:6] = 1 / 33.0; pb[0] = 1.0; pb = np.clip(pb, 0.002, 0.98)
    return cycle_filter(out, pb, (z >= z0) & (g < 0.5), h=cyc['h'], gamma=cyc['gamma'], pG=cyc['pG'], rho=cyc['rho'], eps=cyc['eps'])
