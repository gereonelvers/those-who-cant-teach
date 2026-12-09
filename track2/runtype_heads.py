"""Run-type study: RUN-TYPE-SPECIFIC READ-OUTS of a frozen teacher trunk (CPU; the tools of track2/pop_t2_heads.py).

Per fold (trunk and read-outs fitted without the held-out person) the three read-out layers of every seed are refitted on
  all      every training window (control of the refit)        onl   online windows only        acq   acquisition windows only
with the features either standardised as they are (prefix "ro-") or relative to their session mean (prefix "rs-": at test time a causal
running mean of the delivered windows, shrunk to the training mean by k0 = 5 pseudo-windows; the read-out that gained most in
reports/track2/pop-teacher2.json).  A mixture that needs no run type at test time is the mean of two read-outs' posteriors
("m:ro-onl+ro-acq" in track2/pop_t2_replay.substituted).  L2 penalties fixed at the values the earlier study chose on training people
(osc 0.1, sh 0.01, slow 1.0).
  fit(name) -> head files .cache/track2/t2/heads/<name>/<readout>/<Pxx>.npz (format of pop_t2_replay.Readout) and a zero-shot table:
               official metric on the held-out person's acquisition / online windows, chronological features, posterior divided by the session mean"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from track2.insession_r11_lib import PEOPLE, meta, score
L2 = dict(osc=0.1, sh=0.01, slow=1.0); SW = np.array([1.0, 1.0, 0.5]); K0 = 5.0
SUBSETS = ("all", "onl", "acq")


def fit_fold(job):
    import torch
    torch.set_num_threads(3)
    from track2 import pop_t2_heads as H
    from track2.pop_t2_replay import T2, XV
    name, person = job; M = meta(); F, P = H.fold_features(name, person); y = M["y"]; subj = M["subject"]
    seg = np.char.add(np.char.add(subj.astype(str), "|"), M["session"].astype(str)); onl = np.char.startswith(np.asarray(M["task"]).astype(str), "Online")
    tr = subj != person; te = np.flatnonzero(~tr); wp = 1.0 / np.array([(subj[tr] == p).sum() for p in subj[tr]], float); S = F["osc"].shape[1] // 1152
    sub = {"all": np.ones(tr.sum(), bool), "onl": onl[tr], "acq": ~onl[tr]}; rng = np.random.default_rng(0)
    res = {f"{pre}-{k}": dict(kind=np.array("plain" if pre == "ro" else "sc"), k0=np.array(K0), stream_w=SW) for pre in ("ro", "rs") for k in SUBSETS}; probs = {k: 0.0 for k in res}
    for wv, v in zip(SW, XV):
        Fv = F[v].reshape(len(y), S, -1).astype(np.float64); Ftr = Fv[tr]; Fte = Fv[te]
        for pre in ("ro", "rs"):
            if pre == "ro": mu0 = Ftr.mean(0); Ctr = Ftr - mu0; Cte = Fte - mu0
            else:
                mu0 = np.stack([Ftr[seg[tr] == s].mean(0) for s in np.unique(seg[tr])]).mean(0); Ctr = np.empty_like(Ftr); Cte = np.empty_like(Fte)
                for s in np.unique(seg[tr]): m = seg[tr] == s; Ctr[m] = Ftr[m] - Ftr[m].mean(0)
                for s in np.unique(seg[te]):      # zero-shot check: causal running mean in a random order of the session's windows
                    m = np.flatnonzero(seg[te] == s); o = rng.permutation(m); Cte[o] = Fte[o] - (K0 * mu0 + np.cumsum(Fte[o], 0)) / (K0 + np.arange(1, len(o) + 1))[:, None, None]
            sd = np.maximum(Ctr.std(0), 1e-6); Xs = np.transpose(Ctr / sd, (1, 0, 2)).astype(np.float32); Xt = np.transpose(Cte / sd, (1, 0, 2))
            for k in SUBSETS:
                W, b = H._fit(Xs[:, sub[k]], y[tr][sub[k]], wp[sub[k]], L2[v]); r = f"{pre}-{k}"
                res[r].update({"W_" + v: W.astype(np.float32), "b_" + v: b.astype(np.float32), "mu0_" + v: mu0.astype(np.float32), "sd_" + v: sd.astype(np.float32)}); probs[r] = probs[r] + wv * H._probs(Xt, W, b)
    for r, d in res.items():
        os.makedirs(f"{T2}/heads/{name}/{r}", exist_ok=True); np.savez(f"{T2}/heads/{name}/{r}/{person}.npz", **d)
    probs["net"] = P[te].astype(np.float64); probs["mix ro-onl + ro-acq"] = probs["ro-onl"] / probs["ro-onl"].sum(1, keepdims=True) + probs["ro-acq"] / probs["ro-acq"].sum(1, keepdims=True)
    probs["mix rs-onl + rs-acq"] = probs["rs-onl"] / probs["rs-onl"].sum(1, keepdims=True) + probs["rs-acq"] / probs["rs-acq"].sum(1, keepdims=True); out = dict(person=person)
    for r, q in probs.items():
        q = q / q.sum(1, keepdims=True); qb = np.empty_like(q)
        for s in np.unique(seg[te]): m = seg[te] == s; qb[m] = q[m] / q[m].mean(0)
        o = onl[te]; out[r] = [round(score(te[~o], qb[~o])[0], 1), round(score(te[o], qb[o])[0], 1)]
    return out


def fit(name, procs=5):
    t0 = time.time()
    with Pool(procs) as pool: res = pool.map(fit_fold, [(name, p) for p in PEOPLE], chunksize=1)
    T = {r: {x["person"]: x[r] for x in res} for r in res[0] if r != "person"}
    print(f"zero-shot teacher accuracy acquisition / online (official metric, posterior / session mean, chronological features), teacher {name}; {time.time() - t0:.0f}s")
    for r, d in T.items():
        fa = np.mean([d[p] for p in ("P01", "P03", "P04", "P10")], 0); ot = np.mean([d[p] for p in PEOPLE if p not in ("P01", "P03", "P04", "P10")], 0)
        print("%-22s %s | failing four %.1f / %.1f | other six %.1f / %.1f" % (r, " ".join("%2.0f/%-2.0f" % tuple(d[p]) for p in PEOPLE), *fa, *ot), flush=True)
    return T


if __name__ == "__main__":
    json.dump(fit(sys.argv[1]), open(os.path.dirname(os.path.abspath(__file__)) + f"/../.cache/track2/runtype/heads-{sys.argv[1]}.json", "w"), indent=1)
