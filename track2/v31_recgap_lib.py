"""v31-recgap: does the recognition of returning people decay with the session gap?  Shared functions (numpy; CPU).

Bed: Stieger 2021 `stg6` of track2/retbed_lib.py (62 people x sessions 1 to 6 x 200 windows; features from
track2/v31_recgap_feats.py).  A GALLERY is a set of people known from their session 1; the recogniser is fitted on those
windows exactly as track2/known4_fit.rec_weights does (the 287 log band powers of the router view `le_car`, standardised,
100 principal components, whitened by the pooled within-run covariance, person means, R = median squared distance to the
nearest other person); the stream side is the package's arithmetic (track2/proteus_submission.StreamModel.step, key `rec`;
reference track2/known4_rec.GaussRec.stream_nn): running mean of the delivered windows, own-noise correction, nearest
person, ratio = d2_best / R, gate = clip((0.5 - ratio) / 0.1, 0, 1), 0 on the first window.
The classical router is the package's recipe as the bed has it (track2/fresh3_known_proxy.fit_router on `le_car`,
calibrated; evidence decay 0.8, gate = clip((max - 0.95) / 0.05, 0, 1) ** 3).
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vendor/competition"))
CV = ROOT + "/.cache/track2/v31-recgap"
TAU = (0.4, 0.5)
CHECK = (12, 30, 60, 100, 200)
PASSES = ("chrono", "perm1", "perm2", "runs")
ROUTER = dict(decay=0.8, g0=0.95, g_pow=3.0)


def load(le=True):
    m = np.load(f"{CV}/meta-stg6.npz")
    B = {k: m[k].astype(int) for k in ("y", "subj", "sess", "order", "run", "rtype")}
    B["sid"] = B["subj"] * 100 + B["sess"]
    B["rows_of"] = {int(q): (lambda r: r[np.argsort(B["order"][r], kind="stable")])(np.flatnonzero(B["sid"] == q)) for q in np.unique(B["sid"])}
    B["people"] = sorted(int(p) for p in np.unique(B["subj"]))
    B["pow"] = np.load(f"{CV}/feat-stg6-pow.npy", mmap_mode="r")
    if le:
        B["le_car"] = np.load(f"{CV}/feat-stg6-le_car.npy", mmap_mode="r")
    return B


def passes(sid, r0, run):
    """delivery orders of one stream, with the seeds of track2/retbed_lib.passes (so perm1 / perm2 / runs are the bed's own passes)"""
    out = {"chrono": r0}
    for k in (1, 2):
        out[f"perm{k}"] = np.random.default_rng(1000 * int(sid) + k).permutation(r0)
    ru = np.random.default_rng(7000 + int(sid)).permutation(np.unique(run[r0]))
    out["runs"] = np.concatenate([r0[run[r0] == r] for r in ru])
    return out


def bed_groups(people):
    """the six groups of the bed (track2/retbed_lib.plan, partition g, seed 2026)"""
    perm = np.random.default_rng(2026).permutation(np.asarray(people))
    return [np.sort(perm[i::6]).tolist() for i in range(6)]


def galleries(people):
    """[(tag, G, people)]: the bed's six groups; 30 random groups of 10 (five random partitions); 4 of 30 (two random halvings, 31 / 31 cut to 30); all 62"""
    out = [(f"bed-g{i}", 10, g) for i, g in enumerate(bed_groups(people))]
    P = np.asarray(people)
    for r in range(5):
        perm = np.random.default_rng(31000 + r).permutation(P)
        out += [(f"r{r}-{i}", 10, np.sort(perm[10 * i:10 * i + 10]).tolist()) for i in range(6)]
    for r in range(2):
        perm = np.random.default_rng(31100 + r).permutation(P)
        out += [(f"h{r}-{i}", 30, np.sort(perm[31 * i:31 * i + 30]).tolist()) for i in range(2)]
    out.append(("all", 62, list(people)))
    return out


def nn_stream(Y, M, R):
    """the package's recogniser on projected windows Y (n, k) in delivered order -> top (n,), ratio (n,), d2 (n, G)"""
    n = len(Y)
    m = np.arange(1, n + 1.0)
    cs = np.cumsum(Y, 0) / m[:, None]
    ss = np.cumsum((Y * Y).sum(1))
    corr = np.zeros(n)
    corr[1:] = (ss[1:] / m[1:] - (cs[1:] * cs[1:]).sum(1)) / (m[1:] - 1.0)
    d2 = np.maximum(((cs[:, None, :] - M[None]) ** 2).sum(-1) - corr[:, None], 1e-9)
    top = d2.argmin(1)
    return top, d2[np.arange(n), top] / R, d2


def rec_gate(ratio, tau=TAU):
    g = np.clip((tau[1] - ratio) / (tau[1] - tau[0]), 0.0, 1.0)
    g = np.array(g, dtype=float)
    g[..., 0] = 0.0
    return g


def router_stream(F, router):
    """the package's classical router on the un-centred view F (n, d) in delivered order -> top (n,), max posterior (n,), gate (n,)"""
    z = ((F - router["mu"]) / router["sd"]) @ router["coef"].T + router["b"]
    lp = z - z.max(1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True)) + router["bias"]
    E = np.zeros(lp.shape[1])
    top, conf = np.empty(len(F), int), np.empty(len(F))
    for t in range(len(F)):
        E = ROUTER["decay"] * E + lp[t]
        q = np.exp(E - E.max())
        q /= q.sum()
        top[t], conf[t] = q.argmax(), q.max()
    return top, conf, np.clip((conf - ROUTER["g0"]) / (1 - ROUTER["g0"]), 0, 1) ** ROUTER["g_pow"]


def fit_rec(B, rows, people):
    """known4_fit.rec_weights on the gallery windows' le_car view (the literal package fit); people in sorted order"""
    from track2.known4_fit import rec_weights
    w, ppl = rec_weights(np.asarray(B["le_car"][rows], np.float64), B["subj"][rows], B["sess"][rows], B["run"][rows])
    assert [int(p) for p in ppl] == sorted(people)
    return w
