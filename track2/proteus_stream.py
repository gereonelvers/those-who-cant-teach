"""Causal (deployable) re-centring for PROTEUS, scored under both worker regimes.

The worker gives predict(X) no subject/session metadata. Test windows arrive
in timeline (run) order, then time order. Two regimes are scored:

  "reset"  : neuralbench stream semantics (reset_per_timeline): the model state
             is reset at every run; batch size 1.
  "stream" : the current Codabench worker: one ordered stream, no resets, so
             state carries across runs, sessions and people.

Each feature block is re-centred by subtracting a causal running mean:
    m_0 = prior (training global mean),  m_n = m_{n-1} + a_n (x_n - m_{n-1}),
    a_n = max(1 / (k0 + n), min_step)
Window n is predicted with m_{n-1} updated by x_n first ("include current"),
because the current window is unlabelled and legitimately available.

Classifiers are trained on windows re-centred per (subject, session) with the
same causal estimator replayed over each training run sequence, so train and
test statistics match ("causal" training) or with the exact group mean
("oracle" training).

Splits are those of proteus_eval.py (S1k2, S1k3, S2). Persons are pooled: no
router, one subject-agnostic model, optionally plus per-person heads.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/competition"))
sys.path.insert(0, str(ROOT))
from track2 import final_submission as fs  # noqa: E402
from track2.proteus_eval import cell_score, features, load, riemann_mean, splits  # noqa: E402


def order_key(meta):
    """Worker order: subject, session, run number, onset (the official streaming order:
    runs by BIDS run number, so Graz and BrainHero runs interleave; Scientific FAQ)."""
    return np.lexsort((meta["start"], np.asarray(meta["run"]).astype(int), meta["session"], meta["subject"]))


def causal_center(F, seg, prior, k0, min_step, include_current=True):
    """Subtract a causal running mean; state resets when `seg` changes."""
    out = np.empty_like(F)
    m, n, last = prior.copy(), 0, None
    for i in range(len(F)):
        if seg[i] != last:
            m, n, last = prior.copy(), 0, seg[i]
        if include_current:
            n += 1
            m += max(1. / (k0 + n), min_step) * (F[i] - m)
            out[i] = F[i] - m
        else:
            out[i] = F[i] - m
            n += 1
            m += max(1. / (k0 + n), min_step) * (F[i] - m)
    return out


def ts_global(covs, ref):
    return fs.ts_features(covs, fs.spd_fn(ref, lambda w: 1. / np.sqrt(w))).astype(np.float32)


def build_blocks(F_all, kinds, tr):
    out = {}
    for k in kinds:
        if k == "tsg":
            ref = riemann_mean(F_all["covs"][tr])
            out[k] = ts_global(F_all["covs"], ref)
        else:
            out[k] = F_all[k].astype(np.float32)
    return out


def run(meta, F_all, tr, te, kinds, C, k0, min_step, train_mode, regime, per_subject):
    blocks = build_blocks(F_all, kinds, tr)
    order = order_key(meta)
    sub, ses, run_ = meta["subject"], meta["session"], meta["run"]
    groups_ses = np.char.add(np.char.add(sub, "|"), ses)
    groups_run = np.array([f"{a}|{b}|{c}" for a, b, c in zip(sub, ses, run_)])
    P = 0.
    for k, F in blocks.items():
        prior = F[tr].mean(0)
        Fc = np.empty_like(F)
        # training windows: per (subject, session)
        idx = order[tr[order]]
        if train_mode == "oracle":
            for g in np.unique(groups_ses[tr]):
                m = tr & (groups_ses == g)
                Fc[m] = F[m] - F[m].mean(0)
        else:
            seg = groups_run[idx] if regime == "reset" else groups_ses[idx]
            Fc[idx] = causal_center(F[idx], seg, prior, k0, min_step)
        # test windows: worker order
        idx = order[te[order]]
        seg = groups_run[idx] if regime == "reset" else np.zeros(len(idx))
        Fc[idx] = causal_center(F[idx], seg, prior, k0, min_step)
        if per_subject:
            p = np.zeros((te.sum(), 3))
            for s in np.unique(sub[te]):
                mtr, mte = tr & (sub == s), sub[te] == s
                p[mte] = _lr(Fc[mtr], meta["y"][mtr], C)(Fc[te][mte])
        else:
            p = _lr(Fc[tr], meta["y"][tr], C)(Fc[te])
        P = P + p
    return cell_score(meta, te, np.argmax(P, 1))


def _lr(F, y, C):
    sc = StandardScaler().fit(F)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(F), y)
    return lambda G: clf.predict_proba(sc.transform(G))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="S1k2,S1k3,S2")
    ap.add_argument("--models", default="le+tsg+erp,le+erp,tsg")
    ap.add_argument("--C", default="0.01")
    ap.add_argument("--k0", default="5,20")
    ap.add_argument("--min-step", default="0,0.03")
    ap.add_argument("--train-mode", default="causal,oracle")
    ap.add_argument("--regime", default="reset,stream")
    ap.add_argument("--per-subject", default="0,1")
    ap.add_argument("--out", default=str(ROOT / "reports/track2/proteus-stream-v1.json"))
    args = ap.parse_args()

    X, meta, ch, sfreq = load()
    F_all = {k: features(X, sfreq, k) for k in ("le", "covs", "erp", "pow")}
    F_all["covs"] = F_all["covs"].astype(np.float64)
    results = []
    for sp in args.splits.split(","):
        for name, tr, te in splits(meta, sp):
            if name.startswith("S1") and "+pool" not in name:
                continue
            for model in args.models.split(","):
                for ps in [bool(int(v)) for v in args.per_subject.split(",")]:
                    for regime in args.regime.split(","):
                        for tm in args.train_mode.split(","):
                            for k0 in [float(v) for v in args.k0.split(",")]:
                                for ms in [float(v) for v in args.min_step.split(",")]:
                                    for C in [float(v) for v in args.C.split(",")]:
                                        t0 = time.time()
                                        score, cells = run(meta, F_all, tr, te, model.split("+"), C,
                                                           k0, ms, tm, regime, ps)
                                        r = dict(split=name, model=model, per_subject=ps, regime=regime,
                                                 train_mode=tm, k0=k0, min_step=ms, C=C, score=score,
                                                 cells=cells)
                                        results.append(r)
                                        print(f"{name:10s} {model:11s} ps={int(ps)} {regime:6s} {tm:6s} "
                                              f"k0={k0:<4} ms={ms:<4} C={C:<5} {100 * score:5.1f} "
                                              f"({time.time() - t0:.0f}s)", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
