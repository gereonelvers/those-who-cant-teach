"""Shared helpers of the recognised-people failure analysis (track2/known2_*.py).

Reads the per-window outputs of the honest runs (.cache/track2/known/<split>/stream, .cache/track2/loso/LOSO-<P>/stream)
and scores them per person x session x interface cell. Nothing here touches the shared tooling.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KNOWN = ROOT / ".cache/track2/known"
LOSO = ROOT / ".cache/track2/loso"
ORDERS = ("chrono", "task", "shuffle", "runshuffle")
BR_W = 0.25
_META = None


def meta():
    global _META
    if _META is None:
        from track2.deep_common import load
        _, m, _, _ = load(ROOT / "data/track2/official/proteus_windows_uv.npz")
        _META = m
    return _META


def stream(split, variant, mode, tag=""):
    d = (LOSO / split / "stream") if split.startswith("LOSO") else (KNOWN / split / "stream")
    return json.loads((d / (f"{variant}__{mode}" + (f"__{tag}" if tag else "") + ".json")).read_text())


def branches(p):
    """Per-branch outputs of one pass: S F I R (probabilities), classical (blend minus the deep terms), deep4,
    blend (the package output before balancing, un-normalised), final."""
    br = {k: np.asarray(v, np.float64) for k, v in p["br"].items()}
    deep = [k for k in "SFIR" if k in br]
    b = {k: br[k] for k in deep}
    b["classical"] = np.clip(br["blend"] - BR_W * sum(br[k] for k in deep), 1e-9, None)
    b["deep4"] = sum(br[k] for k in deep) / len(deep)
    b["blend"] = br["blend"]
    b["final"] = np.asarray(p["P"], np.float64)
    return b


def bacc(y, pred, K=3):
    r = [np.mean(pred[y == k] == k) for k in range(K) if (y == k).any()]
    return 100. * float(np.mean(r))


def cell_scores(rows, pred):
    """{(person, session, interface): balanced accuracy %} on the given rows."""
    m = meta()
    rows = np.asarray(rows)
    out = {}
    key = np.array([f"{s}|{e}|{c}" for s, e, c in zip(m["subject"][rows], m["session"][rows], m["context"][rows])])
    for k in np.unique(key):
        out[tuple(k.split("|"))] = bacc(m["y"][rows][key == k], pred[key == k])
    return out


def seg_of(rows):
    m = meta()
    rows = np.asarray(rows)
    return np.char.add(np.char.add(m["subject"][rows].astype(str), "|"), m["session"][rows].astype(str))


def balance(P, seg, step=0.05, k0=3.):
    """The package's causal class balancing (v15 rule), in the order given; one state per value of seg."""
    out = np.empty_like(P)
    st = {}
    for i in range(len(P)):
        q, n = st.get(seg[i], (np.full(P.shape[1], 1. / P.shape[1]), 0))
        n += 1
        q = q + max(1. / (k0 + n), step) * (P[i] - q)
        st[seg[i]] = (q, n)
        r = P[i] / np.maximum(q, 1e-6)
        out[i] = r / r.sum()
    return out


def group_mean_balance(P, grp):
    """Non-causal reference: divide by the group's mean output."""
    out = np.empty_like(P)
    for g in np.unique(grp):
        mk = grp == g
        r = P[mk] / np.maximum(P[mk].mean(0), 1e-9)
        out[mk] = r / r.sum(1, keepdims=True)
    return out
