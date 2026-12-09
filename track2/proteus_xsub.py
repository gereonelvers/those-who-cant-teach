"""Cross-subject (unseen person) PROTEUS evaluation with causal test-time adaptation.

Primary split (declared before fitting): leave one person out over the ten
released people. Fit on nine people (all sessions), stream the held-out
person's windows in worker order, score its subject x session x context cells;
report the mean over all cells of all ten folds. Two worker regimes:
"reset" (state reset per run) and "stream" (no resets; the held-out person's
runs follow each other).

Causal adaptation options:
  recentering: per-block running mean (k0, min_step), as in proteus_stream;
  balance: online label-shift correction. Every PROTEUS run presents the three
    cues equally often, so the classifier's average posterior on a new person
    should be uniform; divide each window's posterior by a causal running
    average of recent posteriors (memory ~ 1/bal_step), then renormalise;
  head: "pool" (one LR on nine people), "experts" (mean of nine per-person
    LRs), or "both" (average).
"""

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/competition"))
sys.path.insert(0, str(ROOT))
from track2.proteus_eval import FEATS, cell_score, features, load, riemann_mean  # noqa: E402
from track2.proteus_stream import causal_center, order_key, ts_global  # noqa: E402



def seg_ids(meta, idx, how):
    s, e, r = meta["subject"][idx], meta["session"][idx], meta["run"][idx]
    if how == "run":
        return np.array([f"{a}|{b}|{c}" for a, b, c in zip(s, e, r)])
    if how == "session":
        return np.array([f"{a}|{b}" for a, b in zip(s, e)])
    if how == "subject":
        return s.copy()
    return np.zeros(len(idx))


def causal_scale(F, seg, prior_mu, prior_var, k0, min_step):
    """Causal running mean and variance standardisation per segment."""
    out = np.empty_like(F)
    m, v, n, last = None, None, 0, None
    for i in range(len(F)):
        if seg[i] != last:
            m, v, n, last = prior_mu.copy(), prior_var.copy(), 0, seg[i]
        n += 1
        a = max(1. / (k0 + n), min_step)
        d = F[i] - m
        m = m + a * d
        v = (1 - a) * (v + a * d * d)
        out[i] = (F[i] - m) / np.sqrt(v + 1e-8)
    return out


def within_var(F, seg):
    return np.mean([F[seg == g].var(0) for g in np.unique(seg)], 0)


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_clf(F, y, kind, C):
    sc = StandardScaler().fit(F)
    sd = np.where(sc.scale_ > 0, sc.scale_, 1.)
    Z = (F - sc.mean_) / sd
    if kind == "lr":
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Z, y)
    elif kind == "ncm":
        mus = np.stack([Z[y == k].mean(0) for k in range(3)])
        temp = Z.shape[1] * 0.02
        return lambda G: _softmax(-((((G - sc.mean_) / sd)[:, None, :] - mus[None]) ** 2).sum(-1) / temp)
    elif kind == "lda":
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z, y)
    else:
        raise ValueError(kind)
    return lambda G: clf.predict_proba((G - sc.mean_) / sd)


def agree_weights(E, seg, temp, step=0.05):
    """Weight experts by causal running agreement with the ensemble's prediction."""
    out = np.empty((E.shape[0], E.shape[2]))
    acc, last = None, None
    for i in range(len(E)):
        if seg[i] != last:
            acc, last = np.zeros(E.shape[1]), seg[i]
        w = np.exp(temp * (acc - acc.max()))
        w /= w.sum()
        out[i] = w @ E[i]
        ens = E[i].mean(0)
        acc = (1 - step) * acc + step * E[i] @ ens  # expected agreement of each expert
    return out


def balance(P, seg, step, k0=3.):
    """Causal online label-shift correction towards uniform class marginals."""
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


def fold_probs(meta, blocks, h, cfg):
    """Class probabilities for held-out person h, in worker order."""
    order = order_key(meta)
    tr = meta["subject"] != h
    itr, ite = order[tr[order]], order[~tr[order]]
    ytr, str_ = meta["y"][itr], meta["subject"][itr]
    test_seg = seg_ids(meta, ite, {"reset": "run", "session": "session"}.get(cfg["regime"], "none"))
    P = 0.
    for name, F in blocks.items():
        prior = F[itr].mean(0)
        if cfg.get("scale"):
            sg = seg_ids(meta, itr, cfg["train_seg"])
            pv = within_var(F[itr], sg)
            Ftr = causal_scale(F[itr], sg, prior, pv, cfg["k0"], cfg["min_step"])
            Fte = causal_scale(F[ite], test_seg, prior, pv, cfg["k0"], cfg["min_step"])
        elif cfg["recenter"]:
            Ftr = causal_center(F[itr], seg_ids(meta, itr, cfg["train_seg"]), prior, cfg["k0"], cfg["min_step"])
            Fte = causal_center(F[ite], test_seg, prior, cfg["k0"], cfg["min_step"])
        else:
            Ftr, Fte = F[itr], F[ite]
        p = 0.
        if cfg["head"] in ("pool", "both"):
            p = p + fit_clf(Ftr, ytr, cfg["clf"], cfg["C"])(Fte)
        if cfg["head"] in ("experts", "both", "sexperts"):
            grp = (np.char.add(np.char.add(str_, "|"), meta["session"][itr]) if cfg["head"] == "sexperts"
                   else str_)
            E = np.stack([fit_clf(Ftr[grp == s], ytr[grp == s], cfg["clf"], cfg["C"])(Fte)
                          for s in np.unique(grp)], 1)  # (n, S, K)
            p = p + (agree_weights(E, test_seg, cfg.get("agree_temp", 0.)) if cfg.get("agree_temp") else E.mean(1))
        P = P + p / (2 if cfg["head"] == "both" else 1)
    P = P / len(blocks)
    return ite, test_seg, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="le+tsg+erp")
    ap.add_argument("--grid", default='{}', help="JSON dict of lists overriding the default grid")
    ap.add_argument("--bal-steps", default="0,0.02,0.05,0.1")
    ap.add_argument("--out", default=str(ROOT / "reports/track2/proteus-xsub-v1.json"))
    ap.add_argument("--save-probs", default="",
                    help="npz path: per-window LOSO probabilities (before balancing) of the first config")
    args = ap.parse_args()

    X, meta, ch, sfreq = load()
    F_all = {k: features(X, sfreq, k) for k in ("le", "covs", "erp", "pow")}
    for b in args.blocks.split("+"):
        if b.startswith("tsg"):
            continue
        if b in ("le_car", "erp_car", "le_lap", "erp_lap", "len", "len_car", "le_ea", "erp_ea", "tf", "tf_car", "coh", "coh_car") or "@" in b:
            F_all[b] = features(X, sfreq, b)
        elif b in ("erp3", "erp10"):
            F_all[b] = features(X, sfreq, b)
        elif b not in F_all and not b.startswith("tsg"):
            A = np.load(FEATS / f"{b.split(':')[0]}.npy").astype(np.float32)
            if b.endswith(":tmean"):
                A = A.mean(1)
            F_all[b] = A.reshape(len(A), -1)
    people = np.unique(meta["subject"])
    grid = dict(regime=["reset", "stream"], recenter=[True], train_seg=["run"], k0=[5.], min_step=[0.03],
                head=["pool"], clf=["lr"], C=[0.01])
    grid.update(json.loads(args.grid))
    bal_steps = [float(v) for v in args.bal_steps.split(",")]
    # tangent space at each fold's training Riemannian mean (cached per fold)
    tsg = {}
    for h in people:
        path = FEATS / f"tsg_loso_{h}.npy"
        if not path.exists():
            ref = riemann_mean(F_all["covs"][meta["subject"] != h].astype(np.float64))
            np.save(path, ts_global(F_all["covs"].astype(np.float64), ref))
        tsg[h] = np.load(path, mmap_mode="r")
    for b in args.blocks.split("+"):
        if not b.startswith("tsg") or b == "tsg":
            continue
        suffix = b[3:]
        covc = features(X, sfreq, f"covs{suffix}").astype(np.float64)
        F_all[b] = {}
        for h in people:
            path = FEATS / f"tsg{suffix}_loso_{h}.npy"
            if not path.exists():
                np.save(path, ts_global(covc, riemann_mean(covc[meta["subject"] != h])))
            F_all[b][h] = np.load(path, mmap_mode="r")
    results = []
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(zip(keys, vals))
        t0 = time.time()
        folds = []
        for h in people:
            blocks = {b: (tsg[h] if b == "tsg" else F_all[b][h] if b.startswith("tsg") else F_all[b])
                      for b in args.blocks.split("+")}
            folds.append((h, *fold_probs(meta, blocks, h, cfg)))
        if args.save_probs and not results:
            P_all = np.full((len(meta["y"]), 3), np.nan)
            for h, ite, seg, P in folds:
                P_all[ite] = P
            np.savez(args.save_probs, P=P_all, y=meta["y"], subject=meta["subject"], session=meta["session"],
                     task=meta["task"], run=meta["run"], start=meta["start"], cfg=json.dumps(cfg), blocks=args.blocks)
        for bs in bal_steps:
            cells = {}
            for h, ite, seg, P in folds:
                Pb = balance(P, seg, bs) if bs > 0 else P
                full = np.zeros(len(meta["y"]), int)
                full[ite] = Pb.argmax(1)
                m = np.zeros(len(meta["y"]), bool)
                m[ite] = True
                cells.update(cell_score(meta, m, full[m])[1])
            score = float(np.mean(list(cells.values())))
            per_person = {h: float(np.mean([v for k, v in cells.items() if k.startswith(h + "|")]))
                          for h in people}
            results.append(dict(blocks=args.blocks, bal_step=bs, score=score, per_person=per_person,
                                cells=cells, **cfg))
            print(f"{args.blocks:12s} {json.dumps(cfg)} bal={bs:<5} {100 * score:5.1f}  "
                  f"[{' '.join(f'{100 * v:.0f}' for v in per_person.values())}] ({time.time() - t0:.0f}s)",
                  flush=True)
    prev = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else []
    Path(args.out).write_text(json.dumps(prev + results, indent=1))


if __name__ == "__main__":
    main()
