"""Hard new people under v29k: teacher substitution for the cloud replay (track2/cloud_replay.py, option "prep").

The replay calls  prep(sessions, kw, fold, mode, seed) -> (sessions, kw).  Any attribute name of this module is read as a specification, so
a variant needs no code:      {"prep": "track2.fresh4_hard_prep:F=new;P=new.fused"}
  F=<old|new|rec>     whose teacher-feature Gram matrices the x heads get (rec: the recorded ones, = old)
  P=<terms>           the teacher posterior: a weighted arithmetic mean of stream posteriors, terms joined by '+', each [<weight>*]<teacher>.<stream>
                      with teacher old | new and stream osc | sh | slow | fused   (fused = (osc + sh + 0.5 slow) / 2.5, as the package fuses)
  R=<rule>[,<arg>..]  a label-free causal per-stream rule that replaces P (see RULES)
  H=<view>+<view>     adds half-window head views to the Gram matrices (OA, OB, DA, DB from track2/fresh4_half_views_modal.py,
                      <T2_HARD_HALF or /out/hard/half>/<fold>.npz); the heads on them are named in the variant's "spec"
  S=1 | teach | noteach [*f]   the product schedule b of v29k (track2/stack_v29_lib.SCHED_B); "teach": its teacher term alone on the plain ramp
                      (track2/stack_v29_run "B4"); "noteach": the schedule without its teacher term ("B3")
  G=1                 the teacher-coherence guard of round 19 (track2/stack_v29_lib.GUARD)
  E=1                 the run-identity vector of v29k: G['SR'] = state kernel / 500 + embedding kernel (track2/stack_v29_lib.prep), rid = 'SR';
                      encoder outputs from <T2_HARD_RUNID or /known/R11/runid/q-spd1-t05>/<Pxx | SPLIT_<split>>.npz (the fold's own encoder)
  K=<json>            further engine options as JSON without spaces, colons written as '~' (the replay splits the hook name at ':')
Inputs: <T2_HARD_TEACH or /out/hard/teach>/<fold>/<mode>-<seed>.npz written by track2/fresh4_hard_teacher_modal.py (the old and the new
teacher of the fold's real packages on the delivered order of the pass).  old = tri3 (v28), new = the teacher of v29k.
"""
import os

import numpy as np

SRC = os.environ.get("T2_HARD_TEACH", "/out/hard/teach")
HALF = os.environ.get("T2_HARD_HALF", "/out/hard/half"); RUNID = os.environ.get("T2_HARD_RUNID", "/known/R11/runid/q-spd1-t05")
ST = {"osc": 0, "sh": 1, "slow": 2, "fused": 3}


def _terms(spec):
    out = []
    for t in spec.split("+"):
        w, _, name = t.rpartition("*"); teacher, stream = name.split("."); out.append((float(w) if w else 1.0, teacher, ST[stream]))
    return out


def _cum_stats(pop):
    """causal per-window statistics of one teacher's stream posteriors (n, 4, 3): running means over the windows delivered so far"""
    n = len(pop); t = np.arange(1, n + 1)[:, None]
    conf = np.cumsum(pop.max(2), 0) / t                                             # mean top posterior per stream (n, 4)
    am = pop.argmax(2); agree = {(a, b): np.cumsum(am[:, a] == am[:, b]) / t[:, 0] for a, b in ((0, 1), (0, 2), (1, 2))}
    return conf, agree


def rule_weights(rule, args, pop):
    """per-window stream weights (n, 3) for osc, sh, slow from causal label-free statistics of the teacher's own streams"""
    n = len(pop); conf, agree = _cum_stats(pop); base = np.tile(np.array([1.0, 1.0, 0.5]), (n, 1))
    if rule == "slowagree":            # slow stream weight grows with its running agreement with the two oscillatory streams: w = clip((a - lo) / (hi - lo), 0, 1) * wmax
        lo, hi, wmax = (float(a) for a in args); a = 0.5 * (agree[(0, 2)] + agree[(1, 2)]); w = base.copy(); w[:, 2] = np.clip((a - lo) / (hi - lo), 0, 1) * wmax; w[0] = base[0]
        w[1:] = w[:-1].copy(); w[0] = base[0]; return w                             # the weight of window t uses windows before t
    if rule == "slowconf":             # slow weight from its running confidence relative to the oscillatory streams'
        lo, hi, wmax = (float(a) for a in args); a = conf[:, 2] / np.maximum(0.5 * (conf[:, 0] + conf[:, 1]), 1e-6); w = base.copy(); w[:, 2] = np.clip((a - lo) / (hi - lo), 0, 1) * wmax
        w[1:] = w[:-1].copy(); w[0] = base[0]; return w
    raise ValueError(rule)


def make(spec):
    opt = dict(kv.split("=", 1) for kv in spec.split(";")); F = opt.get("F", "rec"); P = opt.get("P"); R = opt.get("R")

    def prep(sessions, kw, fold, mode, seed):
        z = np.load(f"{SRC}/{fold}/{mode}-{seed}.npz"); out = []; H = opt.get("H")
        if H:
            zh = np.load(f"{HALF}/{fold}.npz"); loc = {int(r): i for i, r in enumerate(zh["rows"])}
        ER = None
        if opt.get("E"):
            ER = np.load(f"{RUNID}/{fold[5:] if fold.startswith('LOSO-') else 'SPLIT_' + fold}.npz")["emb"].astype(np.float64); kw = dict(kw, rid="SR")
        if opt.get("K"):
            import json
            kw = dict(kw, **json.loads(opt["K"].replace("~", ":")))
        if opt.get("S") or opt.get("G"):
            from track2.stack_v29_lib import SCHED_B, GUARD
            kind, _, fac = (opt.get("S") or "").partition("*"); tch = [float(fac or 1.0) * x for x in SCHED_B["teach"]]      # S=<kind>[*<factor of the teacher exponents>]
            if kind == "teach":
                from track2.stack_v29_lib import KNOTS
                kw = dict(kw, sched=dict(head=np.minimum(1.0, np.asarray(KNOTS) / 90.0).tolist(), pkg=[1.0] * 7, teach=tch))
            elif kind == "noteach": kw = dict(kw, sched=dict(SCHED_B, teach=[0.0] * 7))
            elif kind: kw = dict(kw, sched=dict(SCHED_B, teach=tch))
            if opt.get("G"): kw = dict(kw, guard=GUARD)
        for j, s in enumerate(sessions):
            assert (z[f"s{j}_rows"] == np.asarray(s["rows"])).all(), (fold, mode, seed, j)
            s = dict(s, G=dict(s["G"]), teachers=dict(s["teachers"])); pops = {k: z[f"s{j}_{k}_pop"].astype(np.float64) for k in ("old", "new")}
            if F in ("old", "new"):
                for v in ("osc", "sh", "slow"): s["G"][v] = z[f"s{j}_{F}_G_{v}"]
                s["teachers"].update(osc=pops[F][:, 0], sh=pops[F][:, 1], slow=pops[F][:, 2])
            if R:
                rule, *args = R.split(","); teacher = args.pop(0); w = rule_weights(rule, args, pops[teacher]); T = (pops[teacher][:, :3] * w[:, :, None]).sum(1)
                s["teachers"]["t3"] = T / T.sum(1, keepdims=True)
            elif P:
                T = sum(w * pops[t][:, k] for w, t, k in _terms(P)); s["teachers"]["t3"] = T / T.sum(1, keepdims=True)
            if ER is not None:
                E_ = ER[np.asarray(s["rows"], int)]; s["G"]["SR"] = s["G"]["S"] / 500.0 + E_ @ E_.T
            if H:
                ix = np.array([loc[int(r)] for r in s["rows"]])
                for v in H.split("+"): s["G"][v] = zh[v][np.ix_(ix, ix)]
            out.append(s)
        return out, kw
    return prep


def __getattr__(name):
    if name.startswith("__"): raise AttributeError(name)
    return make(name)
