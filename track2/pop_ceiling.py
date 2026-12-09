"""ORACLE ceiling of in-session heads on a feature space (job F): how separable are a person's classes
within one session, causally, when the heads are fitted on the TRUE labels of the earlier windows.

Metric (an oracle, not a deployable number): on the simulator's S3 folds (each person as a stranger,
session 1, about 190 windows), the cached gated-v15-cal posterior p_pkg is multiplied by kernel-ridge
heads (track2/insession_stream3.CoTaughtHeads, unchanged) whose "teacher" is the one-hot true label
of each earlier window (1e-3 on the other classes) with gate 0; the result goes through the deployed
balancing. Reported: mean change of the fold score against gated-v15-cal over the ten folds ("all"),
per person, and the accuracy by stream position (0-12 / 12-30 / 30-60 / 60-90 / 90-130 / 130+).
Reference: the O x D heads on the package's tsg view, O (ridge 0.1, exponent 1.0), D (0.3, 0.3).

Views (strings):
  "O", "D"                      off-diagonal / diagonal entries of the cached tsg view
  "E", "A", "L"                 the other cached views of the shipped heads (erp, delay-embedded tangent space, le)
  "<stem>:<key>[@seed][|norm]"  .cache/track2/pop-feats/<stem>-<Pxx>.npz, array <key> (seeds, n, d)
                                or (n, d), rows `idx` of proteus_windows_uv.npz; @k = seed k, default:
                                all seeds concatenated. norm: "raw" (default), "cz" = causal z-score
                                (running mean and variance over the stream's windows so far), "cc" / "cc1" = the package's causal
                                re-centring (running mean with ~33 windows of memory; prior 0 / first window), "tz" =
                                divide by the training std stored in the file as <key>_sd
A candidate X is scored on a fixed grid, ridge in {0.1, 0.3, 1.0} x exponent in {0.3, 0.6, 1.0}:
alone ({X}) and added to the reference ({O, D, X}); the whole grid is stored.

  OMP_NUM_THREADS=1 .venv/bin/python -m track2.pop_ceiling ref                 # the O x D reference
  OMP_NUM_THREADS=1 .venv/bin/python -m track2.pop_ceiling cand "tri3:osc|cz" "tri3:sh"
  OMP_NUM_THREADS=1 .venv/bin/python -m track2.pop_ceiling spec '{"O": [0.1, 1.0], "tri3:osc": [0.3, 0.6]}'
-> reports/track2/pop-ceiling.json
"""

import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
from track2.deep_common import ROOT  # noqa: E402

REP = ROOT / "reports/track2/pop-ceiling.json"
FE = ROOT / ".cache/track2/pop-feats"
BINS = [(0, 12), (12, 30), (30, 60), (60, 90), (90, 130), (130, 400)]
REF = {"O": (0.1, 1.0), "D": (0.3, 0.3)}
GRID = [(lam, a) for lam in (0.1, 0.3, 1.0) for a in (0.3, 0.6, 1.0)]
_IU = np.triu_indices(41)
_DG = np.tile(_IU[0] == _IU[1], 7)
_cache = {}


def causal_z(F):
    """Running z-score over the stream (rows in stream order): window t uses windows 0..t."""
    n = np.arange(1, len(F) + 1)[:, None]
    m = np.cumsum(F, 0) / n
    v = np.maximum(np.cumsum(F * F, 0) / n - m * m, 0.0)
    sd = np.sqrt(v)
    sd[0] = 1.0
    floor = np.maximum(np.median(sd[min(5, len(F) - 1):], 0), 1e-6) * 0.1
    return (F - m) / np.maximum(sd, floor)


def view(name, k):
    """Features of fold k (rows in the fold's stream order), float64."""
    from track2.insession_lib import base, views
    if (name, k) in _cache:
        return _cache[(name, k)]
    if name in ("O", "D"):
        V = views(k)["tsg"]
        F = V[:, _DG] if name == "D" else V[:, ~_DG]
    elif name in ("E", "L"):          # the package's erp / le views (v19 uses E)
        F = views(k)["erp" if name == "E" else "le"]
    elif name == "A":                 # delay-embedded tangent-space view of v19 (off-diagonal entries)
        from track2.insession_fam import xview
        iu2 = np.triu_indices(82)
        F = xview("aug", "g", k, build=False).astype(np.float64)[:, ~np.tile(iu2[0] == iu2[1], 3)]
    else:
        spec, _, norm = name.partition("|")
        spec, _, seed = spec.partition("@")
        stem, key = spec.split(":")
        z = np.load(FE / f"{stem}-{k[3:]}.npz")
        pos = {int(r): i for i, r in enumerate(z["idx"])}
        rows = np.array([pos[int(r)] for r in base(k)["ite"]])
        A = z[key]
        if A.ndim == 3:
            A = A[int(seed)] if seed else np.concatenate(list(A), 1)
        F = A[rows].astype(np.float64)
        if norm == "tz":
            sd = z[key + "_sd"].astype(np.float64)
            sd = (sd[int(seed)] if seed else np.concatenate(list(sd))) if sd.ndim == 2 else sd
            F = F / np.maximum(sd, 1e-6)
        elif norm == "cz":
            F = causal_z(F)   # one stream per S3 fold
        elif norm.startswith("cc"):
            # the package's causal re-centring of its views (proteus_stream.causal_center, k0 5, min_step 0.03:
            # a running mean with about 33 windows of memory, which also removes slow drift); prior = the
            # training mean, 0 for BatchNorm outputs, the first window otherwise ("cc1"); "ccz": then causal z-score
            from track2.proteus_stream import causal_center
            prior = F[0].copy() if norm.startswith("cc1") else np.zeros(F.shape[1])
            F = causal_center(F, np.zeros(len(F)), prior, 5.0, 0.03)
            if norm.endswith("z"):
                F = causal_z(F)
    _cache[(name, k)] = F
    return F


def oracle(spec):
    """spec {view: (ridge, exponent)} -> dict(all, easy, per person, accuracy by position bin)."""
    from track2 import insession_stream3 as s3
    from track2.insession_lib import EASY, S3, balance, base, fold_score, ref_per, streams
    ref = ref_per()
    per, ok_bins = {}, {b: [] for b in BINS}
    spec = {v: tuple(x) for v, x in spec.items()}
    for k in S3:
        d = base(k)
        seg, stp, y = d["seg"], float(d["bal_step"]), d["y"]
        Pb = balance(d["p_AB"], seg, stp)
        Pb = Pb / Pb.sum(1, keepdims=True)
        F = {v: view(v, k) for v in spec}
        pm = np.empty((len(y), 3))
        posn = np.zeros(len(y), int)
        for idx in streams(k):
            posn[idx] = np.arange(len(idx))
            h = s3.CoTaughtHeads(spec)
            for i in idx:
                oh = np.full(3, 1e-3)
                oh[y[i]] = 1.0
                pm[i] = h.step({v: F[v][i] for v in spec}, d["p_AB"][i], Pb[i], oh / oh.sum(), 0.0)
        out = balance(pm, seg, stp)
        per[k[3:]] = round(fold_score(k, out) - ref[k], 2)
        ok = out.argmax(1) == y
        for a, b in BINS:
            ok_bins[(a, b)].append(ok[(posn >= a) & (posn < b)].mean())
    return dict(all=round(float(np.mean(list(per.values()))), 2), easy=round(float(np.mean([per[p] for p in EASY])), 2),
                per=per, bins={f"{a}-{b if b < 400 else ''}": round(100 * float(np.mean(v)), 1) for (a, b), v in ok_bins.items()})


def _job(args):
    name, spec = args
    return name, spec, oracle(spec)


def fmt(name, r):
    return (f"{name:58s} all {r['all']:+6.2f} easy {r['easy']:+6.2f} | " + " ".join(f"{v:+.0f}" for v in r["per"].values())
            + " | " + " ".join(f"{v:.0f}" for v in r["bins"].values()))


def run(jobs, procs=8):
    """jobs: [(name, spec)] -> {name: result}; stored in reports/track2/pop-ceiling.json."""
    S = json.load(open(REP)) if REP.exists() else {}
    out = {}
    with Pool(min(procs, len(jobs))) as pool:
        for name, spec, r in pool.imap(_job, jobs):
            out[name] = S[name] = dict(spec={v: list(x) for v, x in spec.items()}, **r)
            print(fmt(name, r), flush=True)
    json.dump(S, open(REP, "w"), indent=1)
    return out


def candidate(x, procs=8):
    """Grid for one candidate view: alone and added to the O x D reference; prints the best of each."""
    jobs = [(f"{x} alone [{lam}, {a}]", {x: (lam, a)}) for lam, a in GRID] + \
           [(f"O D + {x} [{lam}, {a}]", {**REF, x: (lam, a)}) for lam, a in GRID]
    res = run(jobs, procs)
    alone = max((n for n in res if " alone " in n), key=lambda n: res[n]["all"])
    added = max((n for n in res if n.startswith("O D + ")), key=lambda n: res[n]["all"])
    S = json.load(open(REP))
    S.setdefault("_summary", {})[x] = dict(best_alone=alone, alone=res[alone]["all"], best_added=added, added=res[added]["all"],
                                           note="best grid point picked in hindsight (oracle metric)")
    json.dump(S, open(REP, "w"), indent=1)
    print(f"== {x}: best alone {res[alone]['all']:+.2f} ({alone.split('[')[1]}  best added to O x D {res[added]['all']:+.2f} ({added.split('[')[1]}")
    return res[alone]["all"], res[added]["all"]


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    print("%-58s %s | per person P01..P10 | accuracy by position %s" % ("ORACLE (true labels of earlier windows)", "gain over gated-v15-cal",
                                                                         " ".join(f"{a}-{b if b < 400 else ''}" for a, b in BINS)))
    if cmd == "ref":
        run([("reference O x D (tsg, true labels)", REF), ("O alone [0.1, 1.0]", {"O": REF["O"]}), ("D alone [0.3, 0.3]", {"D": REF["D"]}),
             ("no heads (gated-v15-cal itself)", {})])
    elif cmd == "cand":
        for x in rest:
            candidate(x)
    elif cmd == "spec":
        run([(f"spec {s}", {v: tuple(x) for v, x in json.loads(s).items()}) for s in rest])
