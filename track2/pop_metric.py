"""A learned metric on the student's own features (job F): which tangent-space directions make a
person's classes separable INSIDE a session, learned across people with the episodic kernel-ridge
objective of track2/pop_episodic.py.

Input: the package's tsg view, built exactly as the in-session heads see it
(data/track2/official/feats_uv/tsg_loso_<P>.npy, causal re-centring per session with the training
mean as prior (k0 5, min_step 0.03), division by the training std). For LOSO fold P the map is fitted
on the sessions of the other nine people only.

Maps (cfg kind):
  "diag"     z -> z * exp(g): one learned weight per tangent-space entry (6027), i.e. a diagonal metric
  "lowrank"  z -> [z * exp(g), c * U z]: plus r learned linear combinations
Loss per episode (support = windows before a random cut, query = the following windows, true labels):
cross-entropy of tau * (s_O + a_D * s_D) and of each head alone, s = kernel-ridge scores of the
off-diagonal (O) and diagonal (D) entries as in the heads (ridge 0.1 / 0.3). Regularisation: feature
dropout on the support/query features and weight decay on g.

  OMP_NUM_THREADS=4 .venv/bin/python -m track2.pop_metric --name metric-diag --cfg '{"kind": "diag"}' --seeds 0,1
-> .cache/track2/pop-feats/<name>-<Pxx>.npz (idx, mo (seeds, n, 5740), md (seeds, n, 287)); score with
   track2/pop_ceiling.py (views "<name>:mo@0", "<name>:md@0" in place of O and D).
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from track2.deep_common import ROOT, PEOPLE, load, order_key, seg_session
from track2.pop_episodic import krr_scores, sample_episode

FE = ROOT / "data/track2/official/feats_uv"
OUT = ROOT / ".cache/track2/pop-feats"
DEFAULTS = dict(kind="diag", steps=1500, episodes=8, n_s=(16, 120), n_q=24, lam_o=0.1, lam_d=0.3, a_d=0.3, tau=5.0,
                lr=3e-2, wd=1e-3, drop=0.3, rank=64, noise=0.0)
_IU = np.triu_indices(41)
DG = np.tile(_IU[0] == _IU[1], 7)


def causal_center(F_, seg, prior, k0, min_step):
    """track2/proteus_stream.causal_center (current window included), copied so that this module has
    no dependency on the classical pipeline: subtract a causal running mean, reset when `seg` changes."""
    out = np.empty_like(F_)
    m, n, last = prior.copy(), 0, None
    for i in range(len(F_)):
        if seg[i] != last:
            m, n, last = prior.copy(), 0, seg[i]
        n += 1
        m += max(1.0 / (k0 + n), min_step) * (F_[i] - m)
        out[i] = F_[i] - m
    return out


def tsg_view(p, meta):
    """The tsg view of every row for fold p (what the heads see for the held-out person)."""
    o, seg, subj = order_key(meta), seg_session(meta), meta["subject"]
    T = np.load(FE / f"tsg_loso_{p}.npy").astype(np.float64)
    tr = subj != p
    rank = np.argsort(np.argsort(o))
    tro = np.flatnonzero(tr)[np.argsort(rank[tr])]
    teo = np.flatnonzero(~tr)[np.argsort(rank[~tr])]
    prior = T[tr].mean(0)
    Ztr = causal_center(T[tro], seg[tro], prior, 5.0, 0.03)
    sd = Ztr.std(0)
    sd[sd == 0] = 1.0
    Z = np.zeros_like(T)
    Z[tro] = Ztr / sd
    Z[teo] = causal_center(T[teo], seg[teo], prior, 5.0, 0.03) / sd
    return Z.astype(np.float32)


def fit(cfg, Z, meta, p, seed):
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    o, seg = order_key(meta), seg_session(meta)
    streams = []
    for s in dict.fromkeys(seg[o].tolist()):
        rows = o[seg[o] == s]
        if meta["subject"][rows[0]] != p:
            streams.append(dict(rows=rows, y=meta["y"][rows], n_cls=3))
    Zt = torch.as_tensor(Z)
    d = Z.shape[1]
    dg = torch.as_tensor(DG)
    g = torch.zeros(d, requires_grad=True)
    params = [g]
    if cfg["kind"] == "lowrank":
        U = (torch.randn(cfg["rank"], d) / d ** 0.5).requires_grad_(True)
        c = torch.zeros((), requires_grad=True)
        params += [U, c]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)

    def views(z, train):
        f = z * torch.exp(g)
        if train and cfg["drop"] > 0:
            f = F.dropout(f, cfg["drop"])
        out = {"O": f[:, ~dg], "D": f[:, dg]}
        if cfg["kind"] == "lowrank":
            out["O"] = torch.cat([out["O"], torch.exp(c) * (z @ U.T) * (d / cfg["rank"]) ** 0.5], 1)
        return out

    hist = []
    for step in range(cfg["steps"]):
        loss, acc = 0.0, []
        for _ in range(cfg["episodes"]):
            st = streams[int(rng.integers(len(streams)))]
            sup, qry = sample_episode(st, cfg, rng)
            z = Zt[torch.as_tensor(st["rows"][np.concatenate([sup, qry])])]
            if cfg["noise"] > 0:
                z = z + cfg["noise"] * torch.randn_like(z)
            f = views(z, True)
            y = torch.as_tensor(st["y"][np.concatenate([sup, qry])])
            n_s = len(sup)
            Y = F.one_hot(y[:n_s], 3).float()
            so = krr_scores(f["O"][:n_s], Y, f["O"][n_s:], cfg["lam_o"])
            sd_ = krr_scores(f["D"][:n_s], Y, f["D"][n_s:], cfg["lam_d"])
            tot = so + cfg["a_d"] * sd_
            loss = loss + (F.cross_entropy(cfg["tau"] * tot, y[n_s:]) + 0.5 * F.cross_entropy(cfg["tau"] * so, y[n_s:])
                           + 0.5 * F.cross_entropy(cfg["tau"] * sd_, y[n_s:])) / cfg["episodes"]
            acc.append(float((tot.argmax(1) == y[n_s:]).float().mean()))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append((float(loss), float(np.mean(acc))))
    with torch.no_grad():
        f = views(Zt, False)
    h = np.array(hist)
    info = dict(loss_first=float(h[:50, 0].mean()), loss_last=float(h[-50:, 0].mean()), acc_first=float(h[:50, 1].mean()),
                acc_last=float(h[-50:, 1].mean()), g_sd=float(g.detach().std()), g_o=float(g.detach()[~dg].mean()), g_d=float(g.detach()[dg].mean()))
    return f["O"].numpy(), f["D"].numpy(), info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--folds", default=",".join(PEOPLE))
    a = ap.parse_args()
    torch.set_num_threads(4)
    meta = load()[1]
    cfg, seeds = json.loads(a.cfg), [int(s) for s in a.seeds.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    for p in a.folds.split(","):
        Z = tsg_view(p, meta)
        idx = np.flatnonzero(meta["subject"] == p)
        mo, md, infos = [], [], []
        for s in seeds:
            fo, fd, info = fit(cfg, Z, meta, p, s)
            mo.append(fo[idx].astype(np.float16))
            md.append(fd[idx].astype(np.float16))
            infos.append(info)
        np.savez(OUT / f"{a.name}-{p}.npz", idx=idx, mo=np.stack(mo), md=np.stack(md), raw_o=Z[idx][:, ~DG].astype(np.float16),
                 raw_d=Z[idx][:, DG].astype(np.float16))
        print(p, {k: round(v, 3) for k, v in infos[0].items()}, flush=True)
