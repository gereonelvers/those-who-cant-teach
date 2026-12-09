"""Teacher search 2: the tri3 teacher trained for the job it has in the package.

The architecture is tri3 unchanged (track2/pop_net.PopNet, cfg "net"), so the plain export (track2/pop_plain.py) and
the package's PopBranch work without any change. What changes is the training objective. The teacher's stream
features feed kernel-ridge heads that are fitted inside one session on at most 189 windows, taught by the teacher's
own balanced posterior; the tri3 recipe never sees that use. Here the recipe (PROTEUS step + external step, exactly
the settings of track2/pop_net.train_one: person-balanced batches, re-colouring / spatial / spectral augmentation,
mixup, label smoothing, Scherer shared read-out) gets an EPISODIC term (cfg "t2"):

  every `epi_every`-th step, `episodes` episodes (n_s support + n_q query windows) are drawn, each from ONE session stream (a PROTEUS training session,
  or with probability `epi_ext` a session of the external corpus with that dataset's own classes); one augmentation
  per episode (a virtual new person-session). The stream features of its windows are transformed as the package
  transforms them for the x heads (osc and slow: z-score over the episode's windows; sh: as it is), a kernel ridge
  head (linear kernel, centred, scaled by the mean eigenvalue, ridge `lam`: the in-session head) is fitted in closed
  form on the SUPPORT windows and must classify the QUERY windows; the cross-entropy of the query predictions (per
  view and for the sum of the views) is back-propagated through the solve into the trunk. The episode is forwarded
  in eval mode (BatchNorm running statistics, no dropout): the features the package computes.

  epi_targets  "true": the support windows carry their true labels (features that separate the classes in a session)
               "self": on PROTEUS episodes the support targets are the network's OWN posterior of the support windows
               (detached, divided by its episode mean, sharpened with exponent `gamma` and class-balanced as the
               package's targets): features on which a ridge head TAUGHT BY THIS TEACHER predicts the true labels,
               which is what the package does with a new person. External episodes keep their true labels.
  epi_part     r > 0: on PROTEUS episodes the top r principal components of the recording-state vectors of the
               episode's windows (38-58 Hz covariance in the tangent space; the package's state vector) are
               projected out of every view before the head, as the v26 design does (state partialling), so the trunk
               is trained for what is left after it
  epi_shuffle  probability that support and query are a random split of the session (random delivery); otherwise the
               query follows the support in time

  epi_w = 0 is the control: the tri3 recipe through this trainer.

run_fold(cfg, held_out, seeds, device, X, meta, corpus_root, par) -> dict(idx, P {fused and per stream}, states, prior,
people, log). Modal: track2/pop_t2_modal.py (cfg with key "t2").
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from track2.pop_net import CROP, DEFAULTS, EXT_DEFAULTS, T_FULL, PopNet, _load_corpus, _loss, _offsets, augment, band_mask, predict, prepare_full

T2_DEFAULTS = dict(epi_w=1.0, epi_every=2, episodes=3, n_s=48, n_q=24, lam=0.3, tau=5.0, epi_targets="true", gamma=4.0,
                   epi_ext=0.4, epi_part=0, epi_shuffle=0.5,
                   ext_datasets=("dreyer2023", "lee2019", "physionet", "shin2017a", "shin2017b", "bnci2015004", "shin2018wg"),
                   aug_spat=0.5, spat_eps=0.3, aug_spec=0.5, spec_sigma=0.3, aug_recol=0.5, amp=(0.9, 1.1))
CZ = ("osc", "slow")       # views the package z-scores over the stream (cfg xheads "norm": "cz")


# ------------------------------------------------------------------ recording-state vectors
def state_vectors(X, tr, sfreq=120.0, band=(38.0, 58.0), shrink=0.05):
    """(n, 861) float32: tangent-space vector of every window's 38-58 Hz covariance at the log-Euclidean mean of the
    training windows (the package's state vector up to its reference and shrinkage)."""
    f = np.fft.rfftfreq(X.shape[-1], 1 / sfreq)
    mask = torch.tensor(band_mask(f, band[0], band[1], "mne", 1.0, sfreq / 2), dtype=torch.float32)
    out = []
    for s in range(0, len(X), 256):
        x = torch.as_tensor(np.asarray(X[s:s + 256], np.float32))
        xb = torch.fft.irfft(torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1) * mask, n=x.shape[-1], dim=-1)
        C = (xb @ xb.transpose(1, 2) / xb.shape[-1]).double()
        mu = torch.diagonal(C, dim1=1, dim2=2).mean(-1)[:, None, None]
        out.append((1 - shrink) * C + shrink * mu * torch.eye(C.shape[-1], dtype=torch.float64))
    C = torch.cat(out)
    w, V = torch.linalg.eigh(C)
    L = (V * torch.log(w.clamp_min(1e-12))[:, None, :]) @ V.transpose(1, 2)
    w0, V0 = torch.linalg.eigh(L[torch.as_tensor(np.flatnonzero(tr))].mean(0))
    isq = (V0 * torch.exp(-w0 / 2)) @ V0.T
    w, V = torch.linalg.eigh(isq @ C @ isq)
    L = (V * torch.log(w.clamp_min(1e-12))[:, None, :]) @ V.transpose(1, 2)
    iu = torch.triu_indices(L.shape[-1], L.shape[-1])
    wt = torch.where(iu[0] == iu[1], 1.0, 2.0 ** 0.5).double()
    return (L[:, iu[0], iu[1]] * wt).float().numpy()


# ------------------------------------------------------------------ episodes
def _streams(seg, rows_all, rank):
    """Training session streams, rows in recording order."""
    out = []
    for s in dict.fromkeys(seg[rows_all].tolist()):
        rows = rows_all[seg[rows_all] == s]
        out.append(dict(src="p", rows=rows[np.argsort(rank[rows])], n_cls=3))
    return out


def _sample(st, y, t2, rng):
    """Support and query rows of one episode. The sizes are FIXED (n_s, n_q): with varying batch shapes cuDNN's
    autotuner re-runs at every step and the training is ten times slower."""
    n = len(st["rows"])
    n_s, n_q = t2["n_s"], t2["n_q"]
    assert n >= n_s + n_q
    for _ in range(20):
        if rng.random() < t2["epi_shuffle"]:
            perm = rng.permutation(n)
            sup, qry = np.sort(perm[:n_s]), np.sort(perm[n_s:n_s + n_q])
        else:
            cut = int(rng.integers(n_s, n - n_q + 1))
            sup, qry = np.sort(rng.choice(cut, n_s, replace=False)), np.arange(cut, cut + n_q)
        if len(np.unique(y[sup])) >= 2:
            break
    return sup, qry


def _self_targets(P, gamma):
    """The package's soft targets from a posterior (n, 3): balanced by the episode mean, sharpened, class-balanced."""
    P = P / P.mean(0, keepdim=True)
    q = (P / P.sum(1, keepdim=True)).clamp_min(1e-6) ** gamma
    q = q / q.sum(1, keepdim=True)
    n = len(q)
    for _ in range(8):
        q = q / q.sum(0, keepdim=True) * (n / 3)
        q = q / q.sum(1, keepdim=True)
    return q


def epi_backward(model, t2, scale, rng, At, y_all, P, XC, E, ds_names, p_ds, eig, State, device):
    """`episodes` episodes, one at a time: each is forwarded with the network in EVAL mode (the features the package
    sees: BatchNorm running statistics, no dropout) and its loss is back-propagated at once with weight `scale`
    (the gradients accumulate in the parameters), so a step needs the memory of one episode only.
    -> (mean episodic loss, PROTEUS query accuracy)."""
    from track2.pop_episodic import augment_episode, krr_scores
    w = model.cfg["stream_w"] or {}
    n_ep = t2["episodes"]
    tot_loss, acc = 0.0, []
    for _ in range(n_ep):
        if ds_names and rng.random() < t2["epi_ext"]:
            L = E[ds_names[int(rng.choice(len(ds_names), p=p_ds))]]
            st = L[int(rng.integers(len(L)))]
            yy = st["y"]
        else:
            st = P[int(rng.integers(len(P)))]
            yy = y_all[st["rows"]]
        sup, qry = _sample(st, yy, t2, rng)
        loc = np.concatenate([sup, qry])
        rows = st["rows"][loc]
        if st["src"] == "p":
            x = At[torch.as_tensor(rows, device=device)]
        else:
            srt = np.argsort(rows)
            x = torch.as_tensor(np.asarray(XC[rows[srt]]), device=device).float()[torch.as_tensor(np.argsort(srt), device=device)]
        x = augment_episode(x, t2, rng, eig)
        n_s, n = len(sup), len(loc)
        y = torch.as_tensor(yy[loc], device=device)
        off = torch.as_tensor(rng.integers(0, T_FULL - CROP + 1, size=n), device=device)
        model.eval()
        f = model.features(x, off)
        model.train()
        views = [v for v in model.streams if not (v == "slow" and st["src"] == "e")]
        if st["src"] == "p" and t2["epi_targets"] == "self":
            with torch.no_grad():
                pz = sum(w.get(v, 1.0) * torch.softmax(model.heads[v](f[v])[:, :3].float(), -1) for v in model.streams)
                Y = _self_targets(pz[:n_s], t2["gamma"])
        else:
            Y = F.one_hot(y[:n_s], st["n_cls"]).float()
        seen = (Y.sum(0) > 0)[y[n_s:]]
        U = None
        if st["src"] == "p" and t2["epi_part"] > 0 and State is not None:
            Sv = State[torch.as_tensor(rows, device=device)]
            U = torch.linalg.svd(Sv - Sv.mean(0, keepdim=True), full_matrices=False)[0][:, :t2["epi_part"]]
        tot, loss = 0.0, 0.0
        for v in views:
            Z = f[v].float()
            if v in CZ:
                sd = Z.std(0)
                Z = (Z - Z.mean(0)) / torch.maximum(sd, 0.1 * sd.mean().clamp_min(1e-6))
            if U is not None:
                Z = Z - Z.mean(0)
                Z = Z - U @ (U.T @ Z)
            sc = krr_scores(Z[:n_s], Y, Z[n_s:], t2["lam"])
            tot = tot + sc
            loss = loss + F.cross_entropy(t2["tau"] * sc[seen], y[n_s:][seen]) / (len(views) + 1)
        loss = loss + F.cross_entropy(t2["tau"] * tot[seen], y[n_s:][seen]) / (len(views) + 1)
        (scale * loss / n_ep).backward()
        tot_loss += float(loss.detach()) / n_ep
        if st["src"] == "p":
            acc.append(float((tot[seen].argmax(1) == y[n_s:][seen]).float().mean()))
    return tot_loss, (float(np.mean(acc)) if acc else np.nan)


# ------------------------------------------------------------------ training
def train_one(cfg, d, seed, device, corpus=None, estreams=None, log=None):
    """d: A (n, 41, 480) aligned windows of every released row, tr (n,) training mask, y, subj, seg, state (n, 861) | None."""
    c = {**DEFAULTS, **cfg["net"]}
    t2 = {**T2_DEFAULTS, **cfg["t2"]}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ext = {**EXT_DEFAULTS, **c["ext"]} if c["ext"] else None
    S = corpus["n_out"] if ext else 0
    tr = np.flatnonzero(d["tr"])
    Xtr, ytr, subj_tr = d["A"][tr], d["y"][tr], d["subj"][tr]
    model = PopNet(c, Xtr.shape[1], 3 + S).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    E_, N = c["epochs"], len(Xtr)
    steps_per = int(np.ceil(N / c["batch"]))
    total = E_ * steps_per * (1 + (ext["per"] if ext else 0))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=total, pct_start=0.1)
    cw = torch.tensor(N / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    At = torch.as_tensor(d["A"], device=device)          # every row (episodes index it); training batches use rows `tr`
    tr_t = torch.as_tensor(tr, device=device)
    Y1 = F.one_hot(torch.as_tensor(ytr, device=device), 3).float() * (1 - c["smooth"]) + c["smooth"] / 3
    subj_np = np.unique(subj_tr, return_inverse=True)[1]
    subj_t = torch.as_tensor(subj_np, device=device)
    assert c["balance"] == "person" and c["mix_mode"] == "any" and not c["sw"] and c["poe"] == 0 and c["ema"] == 0
    p_samp = 1.0 / np.bincount(subj_np)[subj_np]
    p_samp = p_samp / p_samp.sum()
    eig = None
    if c["aug_recol"] > 0:
        C = torch.as_tensor(np.einsum("nct,ndt->ncd", Xtr, Xtr) / Xtr.shape[-1], dtype=torch.float64)
        C = C / (torch.diagonal(C, dim1=1, dim2=2).mean(-1)[:, None, None])
        w, V = torch.linalg.eigh(C)
        eig = (torch.clamp(w, min=1e-3).float().to(device), V.float().to(device))
    if ext:
        info = corpus["info"]
        keep = [i for i, dd in enumerate(info) if ext["datasets"] is None or dd["name"] in ext["datasets"]]
        rows_e = [np.flatnonzero(corpus["ds"] == i) for i in range(len(info))]
        n_e = np.array([len(rows_e[i]) if i in keep else 0 for i in range(len(info))], float)
        p_ds = n_e ** 0.5 / (n_e ** 0.5).sum()
        cws = []
        for d_i, dd in enumerate(info):
            cnt = np.bincount(corpus["y"][rows_e[d_i]] - dd["offset"], minlength=dd["n_cls"]).astype(float)
            cws.append(torch.tensor(cnt.sum() / (dd["n_cls"] * np.maximum(cnt, 1)), dtype=torch.float32, device=device))
        bnci = next((i for i, dd in enumerate(info) if dd["name"] == "bnci2015004"), None)
        XC, yC, sC = corpus["X"], corpus["y_t"], corpus["subj_t"]
    # episodes
    P = _streams(d["seg"], tr, d["rank"])
    need = t2["n_s"] + t2["n_q"]
    assert all(len(s["rows"]) >= need for s in P)
    Es = {k: [s for s in v if len(s["rows"]) >= need] for k, v in (estreams or {}).items()}
    Es = {k: v for k, v in Es.items() if v}
    ds_names = sorted(Es)
    p_eds = None
    if ds_names:
        n_d = np.array([sum(len(s["rows"]) for s in Es[k]) for k in ds_names], float)
        p_eds = n_d ** 0.5 / (n_d ** 0.5).sum()
    State = torch.as_tensor(d["state"], device=device) if (d.get("state") is not None and t2["epi_part"] > 0) else None

    def mix(xb, ys, sb):
        if c["mixup"] > 0 and rng.random() < c["mixup"]:
            p2 = torch.randperm(len(xb), device=device)
            same = sb == sb[p2]
            if same.any():
                p2 = torch.where(same, torch.roll(p2, 1), p2)
            lam = float(rng.beta(c["mix_alpha"], c["mix_alpha"]))
            xb = lam * xb + (1 - lam) * xb[p2]
            ys = [lam * y + (1 - lam) * y[p2] for y in ys]
        return xb, ys

    step, hist, t0 = 0, [], time.time()
    for ep in range(1, E_ + 1):
        model.train()
        perm = rng.choice(N, steps_per * c["batch"], p=p_samp)
        for s in range(0, len(perm), c["batch"]):
            b_np = perm[s:s + c["batch"]]
            B = len(b_np)
            b = torch.as_tensor(b_np, device=device)
            xb = augment(At[tr_t[b]], b_np, c, rng, eig, subj_np, device, None)
            xb, (yb,) = mix(xb, [Y1[b]], subj_t[b])
            z = model(xb, *_offsets(model, B, rng, device))
            loss = _loss(z, yb, cw, c["aux"], c["joint"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if t2["epi_w"] > 0 and step % t2["epi_every"] == 0:
                hist.append(epi_backward(model, t2, t2["epi_w"], rng, At, d["y"], P, XC if ext else None, Es, ds_names, p_eds, eig, State, device))
            if t2["epi_w"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            model.renorm()
            for _ in range(ext["per"] if ext else 0):
                d_i = int(rng.choice(len(info), p=p_ds))
                dd = info[d_i]
                be_np = np.sort(rng.choice(rows_e[d_i], ext["batch"]))
                be = torch.as_tensor(be_np, device=device)
                yl = yC[be] - dd["offset"]
                ya = F.one_hot(yl, dd["n_cls"]).float() * (1 - c["smooth"]) + c["smooth"] / dd["n_cls"]
                yp = F.one_hot(yl.clamp(max=2), 3).float() * (1 - c["smooth"]) + c["smooth"] / 3
                xe = torch.as_tensor(np.asarray(XC[be_np]), device=device).float()
                lo, hi = c["amp"]
                xe = xe * torch.empty(len(be), 1, 1, device=device).uniform_(lo, hi)
                if c["ch_drop"] > 0:
                    xe = xe * (torch.rand(len(be), xe.shape[1], 1, device=device) > c["ch_drop"]).float()
                xe, (ya, yp) = mix(xe, [ya, yp], sC[be])
                ze = model(xe, *_offsets(model, len(be), rng, device))
                sl = slice(3 + dd["offset"], 3 + dd["offset"] + dd["n_cls"])
                le2 = 0.0
                for key in [k for k in ze if k != "all" and (k != "slow" or ext["slow"])] or ["all"]:
                    le2 = le2 + -(F.log_softmax(ze[key][:, sl], -1) * ya * cws[d_i]).sum(-1).mean()
                    if ext["shared"] > 0 and d_i == bnci:
                        m = (yl < 3).float()
                        lp = -(F.log_softmax(ze[key][:, :3], -1) * yp).sum(-1)
                        le2 = le2 + ext["shared"] * (lp * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                (ext["w"] * le2).backward()
                opt.step()
                sched.step()
                model.renorm()
            step += 1
        if log and (ep % max(1, E_ // 6) == 0 or ep in (2, E_)):
            h = np.array(hist[-200:]) if hist else np.zeros((1, 2))
            log(f"  seed {seed} ep {ep} loss {float(loss.detach()):.3f} episodic loss {h[:, 0].mean():.3f} PROTEUS query acc {np.nanmean(h[:, 1]):.3f} {time.time() - t0:.0f}s")
    return model


def _seed_worker(args):
    cfg, seed, device, npz, corpus_root = args
    torch.backends.cudnn.benchmark = True
    a = np.load(npz)
    d = {k: a[k] for k in a.files}
    c = {**DEFAULTS, **cfg["net"]}
    t2 = {**T2_DEFAULTS, **cfg["t2"]}
    corpus = _load_corpus(corpus_root, "sup1", device) if c.get("ext") else None
    estreams = None
    if corpus_root and t2["epi_w"] > 0 and t2["epi_ext"] > 0:
        from track2.pop_episodic import corpus_streams
        estreams = corpus_streams(corpus_root, t2["ext_datasets"])[1]
    logs = []
    model = train_one(cfg, d, seed, device, corpus, estreams, log=lambda s: (print(s, flush=True), logs.append(s)))
    te = np.flatnonzero(~d["tr"])
    out = predict(model, d["A"][te], device) if len(te) else {}
    return dict(out=out, state={k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}, log=logs)


def run_fold(cfg, held_out, seeds, device="cpu", X=None, meta=None, corpus_root=None, par=1, tmp=None):
    from track2.deep_common import seg_session, train_mask
    t0 = time.time()
    c = {**DEFAULTS, **cfg["net"]}
    t2 = {**T2_DEFAULTS, **cfg["t2"]}
    tr = train_mask(meta, held_out)
    assert c["dc"] and c["centre"] == 0
    A, prior = prepare_full(X, meta, np.flatnonzero(tr), c["k0"])
    extra = {}
    if t2["epi_part"] > 0 and t2["epi_w"] > 0:
        extra["state"] = state_vectors(X, tr)
    if tmp is None:
        import tempfile
        tmp = os.path.join(tempfile.gettempdir(), f"pop_t2_fold_{os.getpid()}.npz")
    from track2.deep_common import order_key
    rank = np.empty(len(tr), np.int64)
    rank[order_key(meta)] = np.arange(len(tr))
    np.savez(tmp, A=A, tr=tr, y=meta["y"], subj=meta["subject"], seg=seg_session(meta), rank=rank, **extra)
    args = [(cfg, s, device, tmp, corpus_root) for s in seeds]
    if par > 1:
        import torch.multiprocessing as mp
        with mp.get_context("spawn").Pool(min(par, len(seeds))) as pool:
            res = pool.map(_seed_worker, args)
    else:
        res = [_seed_worker(a) for a in args]
    os.remove(tmp)
    P = {}
    for r in res:
        for k, p in r["out"].items():
            P[k] = P.get(k, 0.0) + p / len(seeds)
    return dict(idx=np.flatnonzero(~tr), P=P, prior=prior, people=sorted(set(meta["subject"][tr].tolist())),
                states=[r["state"] for r in res], log=[r["log"] for r in res], seconds=time.time() - t0)


def modal_fold(name, cfg, fold, seeds, par, vol):
    """Body of track2/pop_t2_modal.fold for a cfg with "t2": results in /vol/runs/<name>/ as track2/pop_modal.fold writes them."""
    import shutil
    from track2 import pop_modal as pm
    path = f"/vol/runs/{name}/{pm._key(fold)}.json"
    vol.reload()
    if os.path.exists(path) and os.path.exists(path[:-5] + ".pt"):
        return dict(fold=fold, cached=True)
    t0 = time.time()
    X, meta, held = pm._data(fold)
    os.makedirs("/tmp/corpus", exist_ok=True)
    for f in ("sup1_X.npy", "sup1_meta.npz", "sup1_info.json", "sup1_streams.npz"):
        if not os.path.exists(f"/tmp/corpus/{f}"):
            shutil.copy(f"/ext/aligned/{f}", f"/tmp/corpus/{f}")
    r = run_fold(cfg, held, seeds, "cuda", X, meta, "/tmp/corpus", par)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(cfg=cfg["net"], t2=cfg["t2"], seeds=list(seeds), fold=fold, k0=float(cfg["net"].get("k0", 2.0)), prior=r["prior"],
                    people=r["people"], states=[{k: torch.as_tensor(v) for k, v in st.items()} for st in r["states"]]), path[:-5] + ".pt")
    out = dict(fold=fold, idx=r["idx"].tolist(), P={("120" if k == "all" else f"120:{k}"): v.round(5).tolist() for k, v in r["P"].items()},
               seconds=time.time() - t0, log=r["log"])
    json.dump(out, open(path, "w"))
    vol.commit()
    acc = None
    if len(r["idx"]):
        acc = float((r["P"]["all"].argmax(1) == meta["y"][r["idx"]]).mean())
    return dict(fold=fold, seconds=round(time.time() - t0), acc=acc, log=[l[-1] for l in r["log"]])


if __name__ == "__main__":       # CPU smoke test: python -m track2.pop_t2_net '<cfg json>' <fold> <corpus root | ->
    import sys
    from track2.deep_common import load
    torch.set_num_threads(6)
    X, meta, _, _ = load()
    cfg = json.loads(sys.argv[1])
    r = run_fold(cfg, sys.argv[2], [0], "cpu", X, meta, None if sys.argv[3] == "-" else sys.argv[3])
    y = meta["y"][r["idx"]]
    print({k: round(float((p.argmax(1) == y).mean()), 3) for k, p in r["P"].items()}, round(r["seconds"]), r["log"][0][-1:])
