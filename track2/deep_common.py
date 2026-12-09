"""Shared pieces for the Track 2 deep-model pilot (LOSO on PROTEUS microvolt windows).

- load():          windows + metadata (row order of proteus_windows_uv.npz)
- causal_ea():     running Euclidean alignment per subject|session stream, worker order
- score():         LOSO cell mean (proteus_eval.cell_score) after causal balancing
- report():        alone + combined-with-classical table, per person
"""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/track2/official/proteus_windows_uv.npz"
CLASSICAL = ROOT / "data/track2/official/loso/classical_v10_v4.npz"
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]


def load(path=DATA):
    d = np.load(path)
    meta = {k: d[k] for k in ("subject", "session", "task", "run", "start", "y")}
    meta["subject"] = np.array([s.split("/")[-1] for s in meta["subject"]])
    meta["run"] = meta["run"].astype(int)
    meta["context"] = np.array(["BH" if t.endswith("BH") else "Graz" for t in meta["task"]])
    return d["X"], meta, [str(c) for c in d["ch_names"]], float(d["sfreq"])


def order_key(meta, order="run"):
    """Worker order: runs by run number within a session. order="task" is the order used before
    15 Oct (runs grouped by task name within a session); the shipped ShallowNet, FBCNet and REVE
    weights and the committed LOSO deep probabilities were trained with it (cfg "ea_order")."""
    if order == "task":
        return np.lexsort((meta["start"], np.asarray(meta["run"]).astype(int), meta["task"], meta["session"], meta["subject"]))
    return np.lexsort((meta["start"], np.asarray(meta["run"]).astype(int), meta["session"], meta["subject"]))  # official run order


def seg_session(meta):
    return np.char.add(np.char.add(meta["subject"].astype(str), "|"), meta["session"].astype(str))


# Represented-people splits: test = these (subject, session) pairs, train = everything else.
KNOWN_SPLITS = {
    "S1k2": [("P04", "2"), ("P04", "3"), ("P10", "2"), ("P10", "3")],
    "S1k3": [("P04", "3"), ("P10", "3")],
}


def train_mask(meta, held_out):
    """None -> all rows; "SPLIT:<name>" -> complement of KNOWN_SPLITS[name]; else person id (LOSO)."""
    if held_out is None:
        return np.ones(len(meta["y"]), bool)
    if str(held_out).startswith("SPLIT:"):
        te = np.zeros(len(meta["y"]), bool)
        for s, e in KNOWN_SPLITS[held_out[6:]]:
            te |= (meta["subject"] == s) & (meta["session"].astype(str) == e)
        return ~te
    return meta["subject"] != held_out


def score_rows(meta, P, rows, step=0.02):
    """Cell mean (%) over `rows` after causal balancing per session stream in worker order."""
    sub = {k: v[rows] for k, v in meta.items()}
    o = order_key(sub)
    seg = seg_session(sub)
    Pb = P[rows].copy()
    Pb[o] = balance(Pb[o], seg[o], step)
    s, cells = cell_score(sub, np.ones(len(rows), bool), Pb.argmax(1))
    return 100 * s, {k: 100 * v for k, v in cells.items()}


# ---------------------------------------------------------------- alignment
def covs(X):
    X = np.asarray(X, np.float64)
    return np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]


def inv_sqrt(R, eps=1e-3):
    R = R + eps * np.trace(R) / len(R) * np.eye(len(R))
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


def causal_ea(X, C, meta, idx, prior, k0=2., order="run"):
    """Whiten window n by (k0*prior + sum_{j<=n} C_j)/(k0+n) over its session stream.

    idx: rows to align (any order); the stream order is the worker order within idx.
    Returns aligned windows for idx in the given idx order (float32)."""
    idx = np.asarray(idx)
    sub = {k: v[idx] for k, v in meta.items()}
    o = order_key(sub, order)
    seg = seg_session(sub)
    out = np.empty((len(idx),) + X.shape[1:], np.float32)
    last, S, n = None, None, 0.
    for j in o:
        if seg[j] != last:
            S, n, last = k0 * prior, k0, seg[j]
        S = S + C[idx[j]]
        n += 1
        out[j] = (inv_sqrt(S / n) @ X[idx[j]]).astype(np.float32)
    return out


# ---------------------------------------------------------------- scoring
def balance(P, seg, step, k0=3.):
    out = np.empty_like(P)
    q, n, last = None, 0, None
    for i in range(len(P)):
        if seg[i] != last:
            q, n, last = np.full(P.shape[1], 1. / P.shape[1]), 0, seg[i]
        n += 1
        a = max(1. / (k0 + n), step)
        q = q + a * (P[i] - q)
        r = P[i] / np.maximum(q, 1e-6)
        out[i] = r / r.sum()
    return out


def cell_score(meta, m, pred):
    from sklearn.metrics import balanced_accuracy_score
    keys = np.array([f"{s}|{e}|{c}" for s, e, c in
                     zip(meta["subject"][m], meta["session"][m], meta["context"][m])])
    y = meta["y"][m]
    cells = {k: balanced_accuracy_score(y[keys == k], pred[keys == k]) for k in np.unique(keys)}
    return float(np.mean(list(cells.values()))), cells


def score(meta, P, step=0.02, balanced=True):
    """LOSO cell mean (%) and per-person cell means after causal balancing."""
    o = order_key(meta)
    seg = seg_session(meta)
    Pb = P.copy()
    if balanced:
        Pb[o] = balance(P[o], seg[o], step)
    pred = Pb.argmax(1)
    allm = np.ones(len(pred), bool)
    mean, cells = cell_score(meta, allm, pred)
    per = {}
    for p in PEOPLE:
        v = [s for k, s in cells.items() if k.startswith(p + "|")]
        per[p] = 100 * float(np.mean(v))
    return 100 * mean, per


def classical():
    return np.load(CLASSICAL)["P"]


def report(meta, P_deep, name, ws=(0.25, 0.5, 1.0)):
    Pc = classical()
    base, base_per = score(meta, Pc)
    rows = []
    s, per = score(meta, P_deep)
    rows.append(dict(model=name, variant="alone", score=s, per=per,
                     delta=s - base, n_up=sum(per[p] > base_per[p] for p in PEOPLE)))
    for w in ws:
        s, per = score(meta, Pc + w * P_deep)
        rows.append(dict(model=name, variant=f"classical+{w}*deep", score=s, per=per,
                         delta=s - base, n_up=sum(per[p] > base_per[p] for p in PEOPLE)))
    return dict(baseline=dict(score=base, per=base_per), rows=rows)


def fmt(rep):
    lines = [f"baseline classical {rep['baseline']['score']:.1f}  " +
             " ".join(f"{p}:{v:.0f}" for p, v in rep["baseline"]["per"].items())]
    for r in rep["rows"]:
        lines.append(f"{r['model']:>22s} {r['variant']:>20s} {r['score']:.1f} ({r['delta']:+.1f}, up {r['n_up']}/10)  " +
                     " ".join(f"{p}:{v:.0f}" for p, v in r["per"].items()))
    return "\n".join(lines)


if __name__ == "__main__":
    X, meta, ch, sf = load()
    d = np.load(CLASSICAL)
    assert (d["y"] == meta["y"]).all() and (d["start"] == meta["start"]).all()
    s, per = score(meta, d["P"])
    print(f"classical {s:.2f}", per)
