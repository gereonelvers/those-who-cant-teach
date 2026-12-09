"""Teacher value of population-decoder outputs for the label-free in-session head.

The head (track2/insession_stream2.InSessionHead2) learns, inside a stream, from the balanced
posteriors of a teacher. This module scores a (2655, 3) LOSO probability array as that teacher on
the v15 simulator's S3 folds (each person as a stranger, session 1), exactly as
track2/insession_teacher_sim.run(tag, 0., 'tri3', Tsrc=T): the base output stays the cached v15
package output, only the head's teacher changes. Reported: mean change of the fold score against
the v15 reference over the ten folds ("all"), over the six easy people, and the number of folds up,
for the shipped head exponents (O 0.75, D 0.15) and for (O 1.0, D 0.3); cotaught_value() does the same
for the v18 design (co-taught O x D heads with the gated teacher, track2/insession_stream3.py).
Reference values (coordinator): package as its own teacher +3.85; tri3 (12 seeds) +4.93 / +5.83.

Teachers are built from reports/track2/deep-probs-pop-<run>.json:
  "<variant>"                 fused output, all seed sets of the variant pooled
  "<variant>@0,3"             only the seed sets <variant>-s0 and <variant>-s3
  "<variant>:power"           mean of the osc and sh stream probabilities (slow stream left out)
  "<variant>:osc" / ":sh" / ":slow"   one stream
  "<variant>:slow=<w>"        (p_osc + p_sh + w p_slow) / (2 + w): the fusion with another slow weight
  "a+b+c"                     seed-count weighted pool of several teachers
  "a*1+b*0.5"                 mixture with explicit weights (probabilities averaged with those weights)
  "raw:<name>#<key>"          reports/track2/deep-probs-<name>.json, P[key] (any committed branch); "old-reve"
  "tta:<variant>[:<out>]"     test-time variants of the tri3 fold models (track2/pop_tta.py)
  "refine:<teacher>"          the teacher refined by kernel heads on its own features (self_refine; S3 rows only)
  "<teacher>^<t>"             probabilities raised to the power t and renormalised (sharper for t > 1)

  OMP_NUM_THREADS=1 .venv/bin/python -m track2.pop_teacher tri3 tri3:power "tri3+tri3-rx+tri3f"
writes / updates reports/track2/pop-teacher.json (one entry per teacher: accuracy = standalone LOSO
cell mean with the deployed balancing, easy mean, teacher value).
"""

import glob
import json
import re
import sys

import numpy as np

from track2.deep_common import ROOT, load, score

REP = ROOT / "reports/track2"
EASY = ["P01", "P02", "P06", "P07", "P08", "P09"]
ALPHAS = {"shipped": {"O": 0.75, "D": 0.15}, "a1.0_0.3": {"O": 1.0, "D": 0.3}}
_runs = {}


def _variant_runs(variant):
    names = []
    for f in sorted(glob.glob(str(REP / f"deep-probs-pop-{variant}-s*.json"))):
        n = f.split("deep-probs-pop-")[1][:-5]
        if re.fullmatch(re.escape(variant) + r"-s\d+", n):
            names.append(n)
    assert names, f"no runs for {variant}"
    return names


def _load(run):
    if run not in _runs:
        _runs[run] = json.load(open(REP / f"deep-probs-pop-{run}.json"))
    return _runs[run]


ALIASES = {"old-reve": "raw:reve-lora16-e30-crops#30+raw:reve-lora16-s345#30"}   # the v12 REVE branch, 6 seeds


def build(spec):
    """-> (P (2655, 3) probabilities, number of seeds)."""
    spec = ALIASES.get(spec, spec)
    if "+" in spec:
        items = [s.split("*") for s in spec.split("+")]
        parts = [build(it[0]) for it in items]
        n = sum(k for _, k in parts)
        if any(len(it) > 1 for it in items):   # explicit weights: "tri3@0,3,6,9*1+reve-t*0.5"
            w = [float(it[1]) if len(it) > 1 else 1.0 for it in items]
            return sum(P * wi for (P, _), wi in zip(parts, w)) / sum(w), n
        return sum(P * k for P, k in parts) / n, n
    if spec.startswith("tta:"):                # track2/pop_tta.py: "tta:<variant>[:fused|osc|sh|slow|power]"
        parts = spec.split(":")
        z = np.load(ROOT / f".cache/track2/pop-tta/{parts[1]}.npz")
        out = parts[2] if len(parts) > 2 else "fused"
        return ((z["osc"] + z["sh"]) / 2 if out == "power" else z[out]).astype(np.float64), 3
    if spec.startswith("raw:"):                # any committed probs file: "raw:<name>#<key>"
        name, key = spec[4:].split("#")
        d = json.load(open(REP / f"deep-probs-{name}.json"))
        return np.array(d["P"][key]), len(d["cfg"].get("seeds", [0]))
    power = 1.0
    if "^" in spec:
        spec, t = spec.split("^")
        power = float(t)
    variant, _, out = spec.partition(":")
    variant, _, sets = variant.partition("@")          # "tri3@0,3": only the seed sets tri3-s0 and tri3-s3
    runs = [f"{variant}-s{k}" for k in sets.split(",")] if sets else _variant_runs(variant)
    Ps, ns = [], []
    for run in runs:
        d = _load(run)
        main = sorted((k for k in d["P"] if k.isdigit()), key=int)[-1]
        if out in ("", "fused"):
            P = np.array(d["P"][main])
        elif out == "power":
            P = (np.array(d["P"][main + ":osc"]) + np.array(d["P"][main + ":sh"])) / 2
        elif out.startswith("slow="):   # the fusion with another slow-stream weight
            w = float(out[5:])
            P = (np.array(d["P"][main + ":osc"]) + np.array(d["P"][main + ":sh"]) + w * np.array(d["P"][main + ":slow"])) / (2 + w)
        else:
            P = np.array(d["P"][main + ":" + out])
        Ps.append(P)
        ns.append(len(d["cfg"]["seeds"]))
    P = sum(p * k for p, k in zip(Ps, ns)) / sum(ns)
    if power != 1.0:
        P = P ** power
        P = P / P.sum(1, keepdims=True)
    return P, sum(ns)


def teacher_value(T, alpha=None):
    """Head taught by T on the S3 folds; base output = v15. -> dict(all, easy, up, per fold)."""
    from track2 import insession_stream2 as st
    from track2.insession_lib import S3, balance, base, per_fold, ref_per, streams, views
    old = dict(st.ALPHA)
    if alpha:
        st.ALPHA = dict(alpha)
    try:
        outs = {}
        for k in S3:
            d = base(k)
            step = float(d["bal_step"])
            p = d["p_AB"]
            Tb = balance(T[d["ite"]], d["seg"], step)
            Z = views(k)["tsg"]
            pm = np.empty_like(p)
            for idx in streams(k):
                h = st.InSessionHead2()
                for i in idx:
                    pm[i] = h.step(Z[i], p[i], Tb[i])
            outs[k] = balance(pm, d["seg"], step)
    finally:
        st.ALPHA = old
    per, ref = per_fold(outs), ref_per()
    dl = {k[3:]: round(per[k] - ref[k], 2) for k in S3}
    return dict(all=round(float(np.mean(list(dl.values()))), 2), easy=round(float(np.mean([dl[p] for p in EASY])), 2),
                up=int(sum(v > 0 for v in dl.values())), per=dl)


def cotaught_value(T):
    """The shipped v18 design with T as the teacher for strangers: co-taught O x D heads, gated teacher
    (track2/insession_stream3_var.run, first grid row), on the S3 folds only (T is a LOSO array).
    Reference (coordinator): tri3, 12 seeds, +7.10. -> dict(all, easy, up, per fold)."""
    from track2 import insession_stream3 as s3
    from track2.insession_lib import C, S3, balance, base, per_fold, ref_per, streams, views
    spec = {"O": (0.1, 1.0), "D": (0.3, 0.3)}
    old = (s3.SHRINK, s3.GAMMA, s3.T_FULL)
    s3.SHRINK, s3.GAMMA, s3.T_FULL = 0.75, 4.0, 90.0
    iu = np.triu_indices(41)
    dg = np.tile(iu[0] == iu[1], 7)
    nrm = lambda P: P / P.sum(1, keepdims=True)
    try:
        z = np.load(C + "/gate-deep2.npz")
        outs = {}
        for k in S3:
            d = base(k)
            seg, stp, ite = d["seg"], float(d["bal_step"]), d["ite"]
            V = views(k)["tsg"]
            F = {"O": V[:, ~dg], "D": V[:, dg]}
            traw = T[ite]
            t3 = nrm(balance(traw, seg, stp))
            Pb = nrm(balance(d["p_AB"], seg, stp))
            graw = np.maximum(z["g_" + k], z["s_" + k]) * z["a_" + k]
            pm = np.empty((len(ite), 3))
            for idx in streams(k):
                h = s3.CoTaughtHeads(spec)
                for i in idx:
                    pm[i] = h.step({v: F[v][i] for v in spec}, d["p_AB"][i], Pb[i], t3[i], graw[i])
            outs[k] = balance(pm, seg, stp)
    finally:
        s3.SHRINK, s3.GAMMA, s3.T_FULL = old
    per, ref = per_fold(outs), ref_per()
    dl = {k[3:]: round(per[k] - ref[k], 2) for k in S3}
    return dict(all=round(float(np.mean(list(dl.values()))), 2), easy=round(float(np.mean([dl[p] for p in EASY])), 2),
                up=int(sum(v > 0 for v in dl.values())), per=dl)


def _balanced_pred(meta, P):
    from track2.deep_common import balance, order_key, seg_session
    o, seg = order_key(meta), seg_session(meta)
    Pb = P.copy()
    Pb[o] = balance(P[o], seg[o], 0.02)
    return Pb.argmax(1)


def run_type_accuracy(meta, P):
    """Cell-mean balanced accuracy (deployed balancing over the whole stream) on the windows of the
    acquisition runs and of the online (feedback) runs."""
    from track2.deep_common import cell_score
    pred = _balanced_pred(meta, P)
    on = np.char.startswith(meta["task"].astype(str), "Online")
    return dict(acquisition=round(100 * cell_score(meta, ~on, pred[~on])[0], 2), online=round(100 * cell_score(meta, on, pred[on])[0], 2))


def cov_overlap(meta, P):
    """Error overlap with the covariance classifier's LOSO predictions (track2/pop_cov.py): both-wrong
    rate against the product of the two error rates, and the phi correlation of the error indicators."""
    f = ROOT / ".cache/track2/pop-cov/cov_nested.npz"
    if not f.exists():
        return None
    a = _balanced_pred(meta, P) != meta["y"]
    b = _balanced_pred(meta, np.load(f)["P_loso"].astype(np.float64)) != meta["y"]
    return dict(err=round(float(a.mean()), 4), err_cov=round(float(b.mean()), 4), both_wrong=round(float((a & b).mean()), 4),
                product=round(float(a.mean() * b.mean()), 4), phi=round(float(np.corrcoef(a, b)[0, 1]), 3))


def s3_accuracy(T):
    """Accuracy of the teacher where it teaches: argmax of its balanced posterior on the S3 folds (session 1
    of each person as a stranger), pooled over windows, and the mean of the fold scores (cell means)."""
    from track2.insession_lib import S3, balance, base, fold_score
    ok, fs = [], []
    for k in S3:
        d = base(k)
        Tb = balance(T[d["ite"]], d["seg"], float(d["bal_step"]))
        ok.append(Tb.argmax(1) == d["y"])
        fs.append(fold_score(k, Tb))
    return dict(windows=round(100 * float(np.concatenate(ok).mean()), 2), fold_mean=round(float(np.mean(fs)), 2))


def self_refine(T, spec=None, sharpen=4.0):
    """Teacher refined by its OWN in-session structure, causally and without labels: on every S3 stream
    the co-taught kernel heads (track2/insession_stream3.CoTaughtHeads, gate 0) are fitted on the
    teacher's pre-head features of the earlier windows (.cache/track2/pop-feats/tri3-<Pxx>.npz, views of
    track2/pop_ceiling.py) with the teacher's own balanced posteriors as targets, and multiply the
    teacher's posterior of the current window. Rows outside the S3 folds are left unchanged."""
    from track2 import insession_stream3 as s3
    from track2.insession_lib import S3, balance, base, streams
    from track2.pop_ceiling import view
    spec = spec or {"tri3:osc|cz": (0.3, 0.6), "tri3:sh": (0.3, 0.3), "tri3:slow|cz": (0.3, 0.3)}
    old = s3.GAMMA
    s3.GAMMA = sharpen
    out = T.copy()
    try:
        for k in S3:
            d = base(k)
            ite, seg, stp = d["ite"], d["seg"], float(d["bal_step"])
            Tb = balance(T[ite], seg, stp)
            Tb = Tb / Tb.sum(1, keepdims=True)
            F = {v: view(v, k) for v in spec}
            for idx in streams(k):
                h = s3.CoTaughtHeads({v: tuple(x) for v, x in spec.items()})
                for i in idx:
                    out[ite[i]] = h.step({v: F[v][i] for v in spec}, T[ite[i]], Tb[i], Tb[i], 0.0)
    finally:
        s3.GAMMA = old
    return out


def evaluate(spec, meta):
    if spec.startswith("refine:"):      # "refine:<teacher>": the teacher after self_refine()
        T, n = build(spec[7:])
        T = self_refine(T)
        s, per = score(meta, T)
        r = dict(n_seeds=n, accuracy=round(s, 2), accuracy_easy=round(float(np.mean([per[p] for p in EASY])), 2),
                 confidence=round(float(T.max(1).mean()), 3), run_type=run_type_accuracy(meta, T), cov_overlap=cov_overlap(meta, T),
                 s3_accuracy=s3_accuracy(T))
        for name, a in ALPHAS.items():
            r[f"teacher_{name}"] = teacher_value(T, a)
        r["cotaught_v18"] = cotaught_value(T)
        return r
    T, n = build(spec)
    s, per = score(meta, T)
    r = dict(n_seeds=n, accuracy=round(s, 2), accuracy_easy=round(float(np.mean([per[p] for p in EASY])), 2),
             confidence=round(float(T.max(1).mean()), 3), run_type=run_type_accuracy(meta, T), cov_overlap=cov_overlap(meta, T),
             s3_accuracy=s3_accuracy(T))
    for name, a in ALPHAS.items():
        r[f"teacher_{name}"] = teacher_value(T, a)
    r["cotaught_v18"] = cotaught_value(T)
    return r


if __name__ == "__main__":
    meta = load()[1]
    out_f = REP / "pop-teacher.json"
    S = json.load(open(out_f)) if out_f.exists() else {}
    for spec in sys.argv[1:]:
        S[spec] = evaluate(spec, meta)
        r = S[spec]
        ov = r["cov_overlap"] or {}
        print(f"{spec:44s} n{r['n_seeds']:<3d} S3 acc {r['s3_accuracy']['windows']:.1f} | LOSO acc {r['accuracy']:.2f} (acq {r['run_type']['acquisition']:.1f} / online {r['run_type']['online']:.1f}) "
              f"easy {r['accuracy_easy']:.1f} | cov overlap both {ov.get('both_wrong', float('nan')):.3f} vs {ov.get('product', float('nan')):.3f}, phi {ov.get('phi', float('nan')):.3f} | "
              f"teacher shipped {r['teacher_shipped']['all']:+.2f} (easy {r['teacher_shipped']['easy']:+.2f}, up {r['teacher_shipped']['up']}) | "
              f"1.0/0.3 {r['teacher_a1.0_0.3']['all']:+.2f} (easy {r['teacher_a1.0_0.3']['easy']:+.2f}, up {r['teacher_a1.0_0.3']['up']}) | "
              f"co-taught v18 {r['cotaught_v18']['all']:+.2f} (easy {r['cotaught_v18']['easy']:+.2f}, up {r['cotaught_v18']['up']})  "
              + " ".join(f"{v:+.0f}" for v in r["cotaught_v18"]["per"].values()), flush=True)
        json.dump(S, open(out_f, "w"), indent=1)
