"""Round 18 library: a TIME-COHERENT MODE on top of v27m, evaluated on the exact replay (recorded real fold packages).

aux(fold, mode, seed)   per session, from the recorded state / D kernels (label-free, causal):
    z    the order detector's statistic (as RobustHeads: z_t = sum_j (0.5 - r_j) / sqrt(n / 12); the heads' weight is w = clip((z - 2) / 2, 0, 1))
    jump run-boundary statistic of window t: log( median state distance to the 5 previous windows / median distance between consecutive windows
         over the last 30 ), 0 before window 6
cycle_filter(...)       causal filter on the final posteriors: a hidden state per window, B (no cue structure) or G with one of three phases
    (the Graz cue sequence is an under-shuffled W, S, M cycle: the cue at position p of a run is CYC[p % 3] with probability h, 0.56 in the release).
    The state is re-drawn at a run boundary, whose probability per window comes from the jump statistic.  The filter's prior multiplies the
    sharpened posterior; it is applied only while the gate is on (z >= z_gate), and its state is tracked from the first window either way.
Scores: official metric; passes and folds as track2/insession_r16_lib."""
import json, os
import numpy as np
from track2.insession_r16_lib import ROOT, FOLDS, KNOWN, ORDERS, ALL, BINS, PEOPLE, meta, load, cell_scores
from track2.insession_r11_lib import sessions
C18 = ROOT + '/.cache/track2/r18'; os.makedirs(C18, exist_ok=True)
CYC = np.array([2, 1, 0])           # class at position 0, 1, 2 of the cycle (W, S, M in the release's label coding)

def aux(fold, mode, seed):
    fp = f'{C18}/aux/{fold}/{mode}-{seed}.npz'
    if not os.path.exists(fp):
        out = {}
        for j, s in enumerate(sessions(fold, mode, seed, light=True)):
            GS, GD = s['G']['S'], s['G']['D']; ssd, ddd = np.diag(GS), np.diag(GD); n = len(ssd); nS, nD = s['nS'], s['nD']; z = np.zeros(n); Sd = 0.0; m = 0; jump = np.zeros(n); cons = np.zeros(n)
            for t in range(n):
                if t >= 1: cons[t] = ssd[t] + ssd[t - 1] - 2 * GS[t, t - 1]
                if t >= 3:
                    D = (ssd[:t] + ssd[t] - 2.0 * GS[:t, t]) / nS + (ddd[:t] + ddd[t] - 2.0 * GD[:t, t]) / nD; Sd += 0.5 - (D < D[-1]).sum() / (t - 1.0); m += 1; z[t] = Sd / np.sqrt(m / 12.0)
                if t >= 6: jump[t] = np.log(max(np.median(ssd[t] + ssd[t - 5:t] - 2 * GS[t, t - 5:t]), 1e-12) / max(np.median(cons[max(1, t - 30):t]), 1e-12))
            out[f'z{j}'] = z; out[f'jump{j}'] = jump
        os.makedirs(os.path.dirname(fp), exist_ok=True); tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    a = np.load(fp); return [dict(z=a[f'z{j}'], jump=a[f'jump{j}']) for j in range(len(a.files) // 2)]

def release_stats(exclude=()):
    """label statistics of the released runs of everyone except `exclude`: cycle hit rate in Graz runs, share of Graz runs."""
    M = meta(); rid = np.array([f"{a}|{b}|{c}" for a, b, c in zip(M['subject'], M['session'], M['run'])]); hit = []; ng = 0; nr = 0
    for r in np.unique(rid):
        if r.split('|')[0] in exclude: continue
        i = np.flatnonzero(rid == r); i = i[np.argsort(M['start'][i])]; nr += 1
        if str(M['context'][i[0]]) == 'Graz': ng += 1; hit.append(M['y'][i] == CYC[np.arange(len(i)) % 3])
    return float(np.concatenate(hit).mean()), ng / nr

def cycle_filter(out, pb, gate, h=0.56, gamma=2.0, pG=0.5, rho=0.9, eps=0.01, ret_state=False):
    """out (n, 3) final posteriors in delivered order; pb (n,) probability that window t starts a new run; gate (n,) bool: apply the prior.
    Hidden state: [B, G with offset 0, 1, 2]; under G with offset o the cue of window t is CYC[(t + o) % 3] with probability h.
    At a boundary the state is re-drawn: B with 1 - pG, else G whose cycle starts at this window with probability rho (other offsets share 1 - rho).
    eps: probability per window that the cycle slips by one position (a missing trial)."""
    n = len(out); lo = gamma * np.log(np.maximum(out, 1e-12)); ev = np.exp(lo - lo.max(1, keepdims=True)); f = out.copy(); b = np.array([1 - pG, pG / 3, pG / 3, pG / 3]); PG = np.zeros(n)
    for t in range(n):
        o0 = (-t) % 3; init = np.array([1 - pG] + [pG * (rho if o == o0 else (1 - rho) / 2) for o in range(3)])
        slip = np.array([b[0], (1 - eps) * b[1] + eps * b[3], (1 - eps) * b[2] + eps * b[1], (1 - eps) * b[3] + eps * b[2]])       # offset o -> o + 1
        b = pb[t] * init + (1 - pb[t]) * slip
        E = np.full((4, 3), 1 / 3)
        for o in range(3): E[1 + o] = (1 - h) / 2; E[1 + o, CYC[(t + o) % 3]] = h
        prior = b @ E; PG[t] = 1 - b[0]
        if gate[t]: q = ev[t] * prior; f[t] = q / q.sum()
        b = b * (E @ ev[t]); b = b / b.sum()
    return (f, PG) if ret_state else f

# ---------------------------------------------------------------- engine-side pieces of the mode: dumps in the format of insession_r16_lib
ZG = 5.0
CFG = {'tcR45': dict(tc_z=ZG, tc_T=45.0), 'tcR60': dict(tc_z=ZG, tc_T=60.0), 'tcR30': dict(tc_z=ZG, tc_T=30.0), 'tcZ': dict(tc_z=ZG, tc_heads={'zR': (0.3, 0.3)}), 'tcR45Z': dict(tc_z=ZG, tc_T=45.0, tc_heads={'zR': (0.3, 0.3)}),
       'ungR45': dict(tc_z=-1e9, tc_T=45.0), 'ungZ': dict(tc_z=-1e9, tc_heads={'zR': (0.3, 0.3)})}      # 'ung...': the same pieces with the gate always open (what the gate costs / protects)

def dump18(fold, mode, seed, cfg):
    fp = f'{C18}/dump-{cfg}/{fold}/{mode}-{seed}.npz'
    if not os.path.exists(fp):
        from track2.insession_r18_engine import engine
        from track2.insession_r16_lib import _inputs
        from track2.insession_r11_lib import DUMP
        M = meta(); ss, kw = _inputs(fold, mode, seed, 'm'); rec = np.load(f'{DUMP}/{fold}/{mode}-{seed}.npz'); out = {}
        for j, s in enumerate(ss):
            assert (np.asarray(s['rows']) == rec[f's{j}_rows']).all(); s = dict(s, G=dict(s['G'], zR=rec[f's{j}_Gf_R_cz'].astype(np.float64))); o, cp = engine(s, comp=True, **kw, **CFG[cfg]); rows = np.asarray(s['rows'])
            out[f's{j}_out'] = o; out[f's{j}_rows'] = rows; out[f's{j}_y'] = s['y']; out[f's{j}_run'] = s['run']; out[f's{j}_z'] = cp['z']; out[f's{j}_tcm'] = cp['tcm']; out[f's{j}_g'] = cp['g']
            out[f's{j}_cell'] = np.array([f"{M['subject'][r]}|{M['session'][r]}|{M['context'][r]}" for r in rows])
        out['n_sessions'] = np.array(len(ss)); os.makedirs(os.path.dirname(fp), exist_ok=True); tmp = f'{fp}.{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, fp)
    return fp

def load18(fold, mode, seed, cfg):
    if cfg == 'm': return load(fold, mode, seed, 'm')
    z = np.load(dump18(fold, mode, seed, cfg)); return [{k: z[f's{j}_{k}'] for k in ('out', 'rows', 'y', 'run', 'z', 'tcm', 'g', 'cell')} for j in range(int(z['n_sessions']))]
