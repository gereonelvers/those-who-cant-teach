"""Teacher search 2: refitted read-outs of a frozen teacher trunk (CPU).

Question: does the teacher decode a NEW person better if its three read-out layers see the stream features RELATIVE
TO THE SESSION (features minus the session mean; at test time minus a causal running mean of the delivered windows,
shrunk to the training mean by k0 pseudo-windows) instead of the features as they are? The trunk (a plain export,
track2/pop_plain.py) is not touched; per fold the read-outs are fitted on the fold's training people only.

  kind "plain"  features standardised with the training mean and standard deviation (control for the refit itself)
  kind "sc"     features minus the mean of their session (training); causal running mean with shrinkage (test)
  kind "scr"    as "sc", but every training window is centred with the mean of a RANDOM SUBSET of its session's
                windows (1 .. all, shrunk as at test time), four replicas: the read-out is fitted on centring errors
                like those of the first delivered windows

Read-out: per seed and stream a linear map fitted by full-batch gradient descent (cross-entropy with label smoothing
0.1, people weighted equally, L2 penalty `l2` chosen per stream by three-fold cross-validation over the training people
on seed 0); fusion as in the network.

  python -m track2.pop_t2_heads fit <teacher> <kind> [k0]   # -> .cache/track2/t2/heads/<teacher>/<kind>/<Pxx>.npz
                                                            #    and a zero-shot table (chronological features)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from track2.insession_r11_lib import PEOPLE, ROOT, meta
from track2.pop_t2_replay import PROCS, T2, XV, data

SW = np.array([1.0, 1.0, 0.5])
L2 = (1e-2, 1e-1, 1.0, 10.0)


def fold_features(name, person):
    """Head inputs of every released window from the fold's teacher (chronological causal EA per session), cached."""
    import torch
    torch.set_num_threads(2)
    dst = f"{T2}/feat/{name}/{person}.npz"
    if os.path.exists(dst):
        z = np.load(dst)
        return {v: z[v] for v in XV}, z["p"]
    sys.path.insert(0, ROOT + "/vendor/competition-main")
    from track2 import proteus_submission as sub
    from track2.deep_common import order_key, seg_session
    M, X = meta(), data()
    br = sub.PopBranch(f"{T2}/teachers/{name}/{person}.pt")
    o, seg = order_key(M), seg_session(M)
    F = {v: None for v in XV}
    P = np.zeros((len(X), 3), np.float32)
    last = None
    for i in o:
        if seg[i] != last:
            br.reset_state()
            last = seg[i]
        out = br.step_raw(X[i])
        P[i] = out["fused"]
        for v in XV:
            if F[v] is None:
                F[v] = np.zeros((len(X), br.feats[v].size), np.float32)
            F[v][i] = br.feats[v]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez(dst, p=P, **F)
    return F, P


def _fit(Xs, y, w, l2, iters=250):
    """Xs (S, n, d) standardised features, y (n,), w (n,) sample weights -> W (S, 3, d), b (S, 3)."""
    import torch
    X_ = torch.as_tensor(Xs, dtype=torch.float32)
    S, n, d = X_.shape
    Y = torch.nn.functional.one_hot(torch.as_tensor(y), 3).float() * 0.9 + 0.1 / 3
    wt = torch.as_tensor(w / w.sum(), dtype=torch.float32)
    W = torch.zeros(S, 3, d, requires_grad=True)
    b = torch.zeros(S, 3, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = torch.einsum("snd,skd->snk", X_, W) + b[:, None]
        loss = -(torch.log_softmax(z, -1) * Y[None] * wt[None, :, None]).sum() + l2 * (W * W).sum() / 2
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def _probs(Xs, W, b):
    z = np.einsum("snd,skd->snk", Xs, W) + b[:, None]
    e = np.exp(z - z.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True)).mean(0)


def _centre(F, seg, kind, rng, k0, mu0=None, reps=1):
    """Training features relative to their session. F (n, d) -> (reps * n, d)."""
    out = []
    for r in range(reps):
        C = np.empty_like(F)
        for s in np.unique(seg):
            m = np.flatnonzero(seg == s)
            if kind == "sc":
                C[m] = F[m] - F[m].mean(0)
            else:   # "scr": mean of a random subset that contains the window itself, shrunk to mu0
                for i in m:
                    k = int(rng.integers(1, len(m) + 1))
                    sub = rng.choice(m, k, replace=False)
                    if i not in sub:
                        sub[0] = i
                    C[i] = F[i] - (k0 * mu0 + F[sub].sum(0)) / (k0 + k)
        out.append(C)
    return np.concatenate(out)


def fit_fold(job):
    import torch
    torch.set_num_threads(2)
    name, person, kind, k0 = job
    M = meta()
    F, P = fold_features(name, person)
    y = M["y"]
    subj = M["subject"]
    seg = np.char.add(np.char.add(subj.astype(str), "|"), M["session"].astype(str))
    tr = subj != person
    rng = np.random.default_rng(0)
    people = sorted(set(subj[tr].tolist()))
    wp = 1.0 / np.array([(subj[tr] == p).sum() for p in subj[tr]], float)
    reps = 4 if kind == "scr" else 1
    S = F["osc"].shape[1] // 1152
    res = dict(kind=np.array(kind), k0=np.array(float(k0)), stream_w=SW)
    probs_te = {"causal": 0.0, "session": 0.0}
    te = np.flatnonzero(~tr)
    l2s = {}
    for wv, v in zip(SW, XV):
        Fv = F[v].reshape(len(y), S, -1).astype(np.float64)                     # (n, S, d)
        Ftr = Fv[tr]
        mu0 = Ftr.mean(0) if kind == "plain" else np.stack([Ftr[seg[tr] == s].mean(0) for s in np.unique(seg[tr])]).mean(0)   # (S, d)
        if kind == "plain":
            Ctr = Ftr - mu0
        else:
            Ctr = np.stack([_centre(Ftr[:, s], seg[tr], kind, rng, k0, mu0[s], reps) for s in range(S)], 1)
        sd = np.maximum(Ctr.std(0), 1e-6)                                           # (S, d)
        Xs = np.transpose(Ctr / sd, (1, 0, 2)).astype(np.float32)                   # (S, n * reps, d)
        yt, wt, sj = np.tile(y[tr], reps), np.tile(wp, reps), np.tile(subj[tr], reps)
        # l2 by leave-one-person-out inside the training people, seed 0
        nll = {}
        groups = [people[i::3] for i in range(3)]      # three groups of training people
        for l2 in L2:
            tot = 0.0
            for g in groups:
                a = ~np.isin(sj, g)
                W, b = _fit(Xs[:1, a], yt[a], wt[a], l2, iters=80)
                q = _probs(Xs[:1, ~a], W, b)
                tot += -(np.log(np.maximum(q[np.arange((~a).sum()), yt[~a]], 1e-9)) * wt[~a]).sum() / wt[~a].sum()
            nll[l2] = tot / len(groups)
        l2 = min(nll, key=nll.get)
        l2s[v] = (l2, {k: round(x, 4) for k, x in nll.items()})
        W, b = _fit(Xs, yt, wt, l2)
        res.update({"W_" + v: W.astype(np.float32), "b_" + v: b.astype(np.float32), "mu0_" + v: mu0.astype(np.float32), "sd_" + v: sd.astype(np.float32)})
        # zero-shot check on the held-out person (chronological features): causal running mean in a RANDOM order of
        # each session's windows, and the whole-session mean (not causal)
        Fte = Fv[te]
        for mode in probs_te:
            C = np.empty_like(Fte)
            for s in np.unique(seg[te]):
                m = np.flatnonzero(seg[te] == s)
                if kind == "plain":
                    C[m] = Fte[m] - mu0
                elif mode == "session":
                    C[m] = Fte[m] - Fte[m].mean(0)
                else:
                    o = rng.permutation(m)
                    cs = np.cumsum(Fte[o], 0)
                    C[o] = Fte[o] - (k0 * mu0 + cs) / (k0 + np.arange(1, len(o) + 1))[:, None, None]
            probs_te[mode] = probs_te[mode] + wv * _probs(np.transpose(C / sd, (1, 0, 2)), W, b)
    os.makedirs(f"{T2}/heads/{name}/{kind}", exist_ok=True)
    np.savez(f"{T2}/heads/{name}/{kind}/{person}.npz", **res)
    from track2.insession_r11_lib import score
    out = dict(person=person, l2=l2s, net=score(te, P[te])[0])
    for mode, q in probs_te.items():
        out[mode] = score(te, q)[0]
        qb = np.concatenate([q[seg[te] == s] / q[seg[te] == s].mean(0) for s in np.unique(seg[te])])
        out[mode + "_bal"] = score(np.concatenate([te[seg[te] == s] for s in np.unique(seg[te])]), qb)[0]
    Pb = np.concatenate([P[te][seg[te] == s] / P[te][seg[te] == s].mean(0) for s in np.unique(seg[te])])
    out["net_bal"] = score(np.concatenate([te[seg[te] == s] for s in np.unique(seg[te])]), Pb)[0]
    return out


def fit(name, kind, k0=5.0):
    t0 = time.time()
    with Pool(min(PROCS, 5)) as pool:
        res = pool.map(fit_fold, [(name, p, kind, float(k0)) for p in PEOPLE], chunksize=1)
    keys = ("net", "net_bal", "causal", "causal_bal", "session", "session_bal")
    print(f"zero-shot cell-mean balanced accuracy on the held-out person, teacher {name}, read-out {kind} (k0 {k0}); {time.time() - t0:.0f}s")
    print("        " + "  ".join("%11s" % k for k in keys) + "   l2 (osc, sh, slow)")
    for r in res:
        print("  %s   " % r["person"] + "  ".join("%11.1f" % r[k] for k in keys) + "   " + str([r["l2"][v][0] for v in XV]))
    print("  mean  " + "  ".join("%11.1f" % np.mean([r[k] for r in res]) for k in keys))
    json.dump(res, open(f"{T2}/heads/{name}/{kind}/zero-shot.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3], *(float(a) for a in sys.argv[4:]))
