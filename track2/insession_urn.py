"""Exact per-run balance as a causal Bayesian filter ("urn filter").
Within a run the class sequence is a uniformly random arrangement of m windows per class (sampling without replacement), so
P(y_t = c | counts so far) = (m - n_c) / (3m - t).  Forward algorithm over the count lattice with per-window likelihoods
lik_t(c) = p_t(c)^tau (p = any causal posterior with a flat prior).  Output for window t uses windows <= t only. No labels.
Run boundaries are NOT observed at test time: `edges` come from counting windows (see run_edges)."""
import numpy as np

def urn_filter(p, m, tau=1.0, eps=0.02):
    """p: (L,3) posteriors of one run in order; m: per-class quota (run length 3m; shorter runs = truncated).
    eps: probability mass mixed in from the unconstrained (uniform) prior, for robustness to quota violations."""
    L = len(p); out = np.empty((L, 3)); lik = np.maximum(p, 1e-9) ** tau
    a = np.zeros((m + 2, m + 2, m + 2)); a[0, 0, 0] = 1.0
    idx = np.arange(m + 2)
    rem = [np.maximum(m - idx, 0)[:, None, None], np.maximum(m - idx, 0)[None, :, None], np.maximum(m - idx, 0)[None, None, :]]
    for t in range(L):
        left = max(3 * m - t, 1)
        pri = [(a * rem[c]).sum() / left for c in range(3)]
        pri = np.array(pri); pri = (1 - eps) * pri / max(pri.sum(), 1e-12) + eps / 3
        post = pri * lik[t]; out[t] = post / post.sum()
        new = np.zeros_like(a)
        w = [((1 - eps) * rem[c] / left + eps / 3) * lik[t, c] for c in range(3)]
        new[1:, :, :] += (a * w[0])[:-1, :, :]
        new[:, 1:, :] += (a * w[1])[:, :-1, :]
        new[:, :, 1:] += (a * w[2])[:, :, :-1]
        s = new.sum(); a = new / s if s > 0 else new
    return out

def run_edges(n, kind='proteus'):
    """Run boundaries by counting windows. PROTEUS streams: two acquisition runs (about 36 + 33) then online runs of 30.
    'proteus': edges at 0, 35, 70, 100, 130, ... (the last acquisition/online boundary is the uncertain one)."""
    if kind == 'proteus':
        e = [0, 35, 70]
        while e[-1] + 30 < n: e.append(e[-1] + 30)
        return [x for x in e if x < n] + [n]
    return [0, n]

def apply(p, edges, quotas, tau=1.0, eps=0.02):
    out = np.empty_like(p)
    for (a, b), m in zip(zip(edges[:-1], edges[1:]), quotas):
        out[a:b] = urn_filter(p[a:b], m, tau, eps)
    return out
