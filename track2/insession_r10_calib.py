"""Round 10: SESSION CALIBRATION OF THE TEACHER (label-free).  tri3 = 3 seeds x 3 streams (osc, sh, slow); on a stranger each member's class bias
is off (for some people a class is almost never predicted), and the members are fused as probabilities BEFORE any correction.
shift_bias: per member, the logit offset b with  mean_i softmax(z_i + b) = uniform  over the delivered windows (EM for label shift; the class mix
of a delivered prefix is close to uniform under any order with balanced runs).  Fusions of the corrected members:
  'mem'  (p_osc + p_sh + 0.5 p_slow) / 2.5 per seed, mean over seeds, every member corrected first
  'fus'  the offset applied to the fused posterior only (one b for the fused output)
  'geo'  geometric fusion (weighted mean of corrected log-probabilities), renormalised
  python -m track2.insession_r10_calib diag      NON-causal diagnostic (whole-session offsets): teacher accuracy per person"""
import json, os, sys
import numpy as np
from track2.insession_r10_lib import *
SW = np.array([1.0, 1.0, 0.5])

def _sm(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def shift_bias(Z, b=None, iters=30, n0=0.0):
    """Z (n, ..., 3) logits -> b (..., 3): mean over windows of softmax(Z + b) = uniform; n0 pseudo-windows that are already uniform (shrinkage)."""
    b = np.zeros(Z.shape[1:]) if b is None else b; n = len(Z)
    for _ in range(iters):
        m = (_sm(Z + b).sum(0) + n0 / 3) / (n + n0); b = b - np.log(m * 3); b = b - b.mean(-1, keepdims=True)
    return b

def fuse(Z, b=None, kind='mem'):
    """Z (n, S, 3 streams, 3) member logits, b (S, 3, 3) offsets -> (n, 3)."""
    Zb = Z if b is None else Z + b
    if kind == 'geo':
        l = (np.log(_sm(Zb)) * SW[None, None, :, None]).sum(2).mean(1) / SW.sum(); return _sm(l)
    return (_sm(Zb) * SW[None, None, :, None]).sum(2).mean(1) / SW.sum()

def calibrated(Z, kind='mem', n0=0.0, b=None, iters=30, temp=1.0):
    """-> (posterior (n, 3) of all rows under the offsets fitted on these rows, offsets)"""
    if kind == 'fus':
        L = np.log(np.maximum(fuse(Z), 1e-12)); b = shift_bias(L, b, iters, n0); return _sm(L + b), b
    b = shift_bias(Z * temp, b, iters, n0); return fuse(Z * temp, b, 'geo' if kind == 'geo' else 'mem'), b

def group_em(Z, lab, t, n0=3.0, state=None, kind='fus'):
    """causal group-wise calibration at step t: windows 0..t, groups lab[:t + 1] (true run ids = ORACLE diagnostic, or label-free cluster ids);
    every group gets its own offsets fitted on its delivered windows (n0 uniform pseudo-windows), warm-started from the previous step."""
    st = state if state is not None else {}; L = np.log(np.maximum(fuse(Z[:t + 1]), 1e-12)); out = np.empty((t + 1, 3)); g = lab[:t + 1]
    for u in np.unique(g):
        m = g == u; b = shift_bias(L[m], st.get(u), 8 if u in st else 30, n0); st[u] = b; out[m] = _sm(L[m] + b)
    return out

def state_clusters(GS, t, k=6, iters=10, state=None):
    """label-free run proxy: kernel k-means (k clusters) on the state Gram matrix of the delivered windows 0..t, warm-started (labels of the previous
    step; a new window joins the cluster of its nearest delivered window).  Returns labels (t + 1,)."""
    st = state if state is not None else {}; n = t + 1; G = GS[:n, :n]; lab = st.get('lab')
    if lab is None or n <= k: lab = np.arange(n) % k
    else:
        d = np.diag(G)[:n - 1] - 2.0 * G[n - 1, :n - 1]; lab = np.append(lab, lab[int(np.argmin(d))])
    if n > 2 * k:
        dg = np.diag(G)
        for _ in range(iters):
            M = np.zeros((n, k)); M[np.arange(n), lab] = 1.0; cnt = np.maximum(M.sum(0), 1.0); GM = G @ M / cnt; D = dg[:, None] - 2.0 * GM + (M * GM).sum(0) / cnt
            new = D.argmin(1)
            if (new == lab).all(): break
            lab = new
    st['lab'] = lab; return lab

if __name__ == '__main__':
    X, meta, ch, sf = data(); res = {}
    for order in ('chrono', 'random:1'):
        tab = {}
        for P in PEOPLE:
            d = dyn(P, order); k = 0; acc = {}
            for (o, loc), Z in zip(stream_index(P, order), tri3_logits(P, order)):
                n = len(o); y = meta['y'][o]; t3 = d['t3'][k:k + n]; k += n; assert np.abs(fuse(Z) - t3).max() < 1e-4, np.abs(fuse(Z) - t3).max()
                cands = {'raw fused': t3, 'fused / session mean': t3 / t3.mean(0), 'offset on fused (EM)': calibrated(Z, 'fus')[0], 'offsets per member': calibrated(Z, 'mem')[0], 'offsets per member, geometric fusion': calibrated(Z, 'geo')[0],
                         'offsets per member, temp 0.5': calibrated(Z, 'mem', temp=0.5)[0], 'offsets per member, temp 2': calibrated(Z, 'mem', temp=2.0)[0]}
                for st, nm in enumerate(('osc', 'sh', 'slow')):
                    cands[f'{nm} raw'] = _sm(Z[:, :, st]).mean(1); cands[f'{nm} offsets per member'] = _sm(Z[:, :, st] + shift_bias(Z[:, :, st])).mean(1)
                for c, p in cands.items(): acc.setdefault(c, []).append((p.argmax(1) == y).mean())
            for c in acc: tab.setdefault(c, []).append(100 * np.mean(acc[c]))
        print(order, '(whole-session offsets, NON-causal diagnostic): accuracy per person P01..P10 | mean')
        for c, v in tab.items(): print('  %-40s %s | %.2f' % (c, ' '.join('%5.1f' % x for x in v), np.mean(v)))
        res[order] = {c: dict(per=np.round(v, 1).tolist(), mean=round(float(np.mean(v)), 2)) for c, v in tab.items()}
    json.dump(res, open(C10 + '/calib-diag.json', 'w'), indent=1)
