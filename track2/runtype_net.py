"""Run-type study: the tri3 teacher (track2/pop_net.PopNet, architecture and recipe unchanged, so the plain export and the package's
PopBranch work as they are) trained with the RUN TYPE of the training windows in view (cfg "rt"):

  rows      "all" | "online" | "acq": which PROTEUS windows of the nine training people feed the training batches.  The causal Euclidean
            alignment of every session is computed over ALL its windows in recording order, as at test time; only the batches change.
  w_online  sampling weight of online windows (acquisition windows 1; the person balance of the recipe is kept)
  recol     probability that a training window gets the covariance of the OTHER run type of its own session: x -> C_b^(1/2) C_a^(-1/2) x
            with C_a, C_b the mean covariances of the session's acquisition / online windows (mean-removed, shrunk): the acquisition-to-online
            signal difference of each training person injected into acquisition windows and vice versa
  pen       weight of a penalty that makes the trunk features blind to the run type: every `pen_every`-th step one batch of `pen_n`
            acquisition and `pen_n` online windows of ONE training session is forwarded, and the squared difference of the two groups'
            mean stream features (per stream, relative to the feature variance of the batch) is added to the loss
  The external step and everything else is the tri3 recipe as in track2/pop_t2_net.train_one with the episodic term off; rt = {} is that
  control (reports/track2/pop-teacher2.json, "control: tri3 recipe through the new trainer").

run_fold(cfg, held_out, seeds, device, X, meta, corpus_root, par) -> dict(idx, P, states, prior, people, log); Modal: track2/runtype_modal.py.
Folds (fold_mask): None (all ten people), a person, "SPLIT:<name>" (deep_common.KNOWN_SPLITS; the K3 splits of track2/known3_modal.py are
registered on demand) and "EXCL:P04+P09" (those people are the test rows, as track2/pop_net.run_fold)."""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from track2.pop_net import DEFAULTS, EXT_DEFAULTS, PopNet, _load_corpus, _loss, _offsets, augment, predict, prepare_full

RT_DEFAULTS = dict(rows="all", w_online=1.0, recol=0.0, recol_shrink=0.05, pen=0.0, pen_every=2, pen_n=24)


def transfer_maps(A, seg_id, onl, tr, shrink):
    """(n_sessions, 2, 41, 41) float32: [s, 0] maps an acquisition window of session s to the online covariance, [s, 1] the reverse."""
    ns = int(seg_id.max()) + 1; C = A.shape[1]; T = np.tile(np.eye(C, dtype=np.float32), (ns, 2, 1, 1))
    def msq(M, p):
        w, V = np.linalg.eigh(M); return (V * np.maximum(w, 1e-10) ** p) @ V.T
    for s in np.unique(seg_id[tr]):
        cov = []
        for o in (False, True):
            x = A[(seg_id == s) & (onl == o)].astype(np.float64); x = x - x.mean(-1, keepdims=True); c = np.einsum("nct,ndt->cd", x, x) / (x.shape[0] * x.shape[-1])
            cov.append((1 - shrink) * c + shrink * np.trace(c) / C * np.eye(C))
        T[s, 0] = msq(cov[1], 0.5) @ msq(cov[0], -0.5); T[s, 1] = msq(cov[0], 0.5) @ msq(cov[1], -0.5)
    return T


def fold_mask(meta, held_out):
    """training rows (bool) of a fold: None -> every row; a person, "SPLIT:<name>" or "EXCL:P04+P09" -> track2.runid_train.train_rows
    (one definition for the teacher and the run-identity encoder; a fold that holds nothing out is an error there)."""
    if held_out is None: return np.ones(len(meta["y"]), bool)
    from track2.runid_train import train_rows
    return train_rows(meta, held_out)


def train_one(cfg, d, seed, device, corpus=None, log=None):
    """d: A (n, 41, 480) aligned windows of every released row, tr (n,) training rows mask, y, subj, seg_id (n,), onl (n,) bool."""
    c = {**DEFAULTS, **cfg["net"]}; rt = {**RT_DEFAULTS, **cfg.get("rt", {})}
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ext = {**EXT_DEFAULTS, **c["ext"]} if c["ext"] else None; S = corpus["n_out"] if ext else 0
    keep = d["tr"] & {"all": np.ones(len(d["tr"]), bool), "online": d["onl"], "acq": ~d["onl"]}[rt["rows"]]
    tr = np.flatnonzero(keep); ytr, subj_tr, onl_tr = d["y"][tr], d["subj"][tr], d["onl"][tr]
    model = PopNet(c, d["A"].shape[1], 3 + S).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    E_, N = c["epochs"], int(d["tr"].sum())                    # the schedule keeps the length of the full recipe whatever rows are used
    steps_per = int(np.ceil(N / c["batch"])); total = E_ * steps_per * (1 + (ext["per"] if ext else 0))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=total, pct_start=0.1)
    cw = torch.tensor(len(tr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    At = torch.as_tensor(d["A"], device=device); tr_t = torch.as_tensor(tr, device=device)
    Y1 = F.one_hot(torch.as_tensor(ytr, device=device), 3).float() * (1 - c["smooth"]) + c["smooth"] / 3
    subj_np = np.unique(subj_tr, return_inverse=True)[1]; subj_t = torch.as_tensor(subj_np, device=device)
    assert c["balance"] == "person" and c["mix_mode"] == "any" and not c["sw"] and c["poe"] == 0 and c["ema"] == 0
    p_samp = (1.0 / np.bincount(subj_np)[subj_np]) * np.where(onl_tr, rt["w_online"], 1.0); p_samp = p_samp / p_samp.sum()
    eig = None
    if c["aug_recol"] > 0:
        Xtr = d["A"][tr]; C = torch.as_tensor(np.einsum("nct,ndt->ncd", Xtr, Xtr) / Xtr.shape[-1], dtype=torch.float64); C = C / (torch.diagonal(C, dim1=1, dim2=2).mean(-1)[:, None, None])
        w, V = torch.linalg.eigh(C); eig = (torch.clamp(w, min=1e-3).float().to(device), V.float().to(device)); del Xtr
    TM = torch.as_tensor(transfer_maps(d["A"], d["seg_id"], d["onl"], d["tr"], rt["recol_shrink"]), device=device) if rt["recol"] > 0 else None
    seg_t = torch.as_tensor(d["seg_id"][tr], device=device); onl_t = torch.as_tensor(onl_tr.astype(np.int64), device=device)
    pen_sess = [(np.flatnonzero((d["seg_id"] == s) & ~d["onl"]), np.flatnonzero((d["seg_id"] == s) & d["onl"])) for s in np.unique(d["seg_id"][d["tr"]])] if rt["pen"] > 0 else None
    if ext:
        info = corpus["info"]; keep_e = [i for i, dd in enumerate(info) if ext["datasets"] is None or dd["name"] in ext["datasets"]]
        rows_e = [np.flatnonzero(corpus["ds"] == i) for i in range(len(info))]; n_e = np.array([len(rows_e[i]) if i in keep_e else 0 for i in range(len(info))], float); p_ds = n_e ** 0.5 / (n_e ** 0.5).sum(); cws = []
        for d_i, dd in enumerate(info):
            cnt = np.bincount(corpus["y"][rows_e[d_i]] - dd["offset"], minlength=dd["n_cls"]).astype(float); cws.append(torch.tensor(cnt.sum() / (dd["n_cls"] * np.maximum(cnt, 1)), dtype=torch.float32, device=device))
        bnci = next((i for i, dd in enumerate(info) if dd["name"] == "bnci2015004"), None); XC, yC, sC = corpus["X"], corpus["y_t"], corpus["subj_t"]

    def mix(xb, ys, sb):
        if c["mixup"] > 0 and rng.random() < c["mixup"]:
            p2 = torch.randperm(len(xb), device=device); same = sb == sb[p2]
            if same.any(): p2 = torch.where(same, torch.roll(p2, 1), p2)
            lam = float(rng.beta(c["mix_alpha"], c["mix_alpha"])); xb = lam * xb + (1 - lam) * xb[p2]; ys = [lam * y + (1 - lam) * y[p2] for y in ys]
        return xb, ys

    step, hist, t0 = 0, [], time.time()
    for ep in range(1, E_ + 1):
        model.train(); perm = rng.choice(len(tr), steps_per * c["batch"], p=p_samp)
        for s in range(0, len(perm), c["batch"]):
            b_np = perm[s:s + c["batch"]]; B = len(b_np); b = torch.as_tensor(b_np, device=device); xb = At[tr_t[b]]
            if TM is not None:      # the session's other run type's covariance for a share of the windows
                m = torch.as_tensor(rng.random(B) < rt["recol"], device=device)
                xb = torch.where(m[:, None, None], TM[seg_t[b], onl_t[b]] @ xb, xb)
            xb = augment(xb, b_np, c, rng, eig, subj_np, device, None)
            xb, (yb,) = mix(xb, [Y1[b]], subj_t[b])
            z = model(xb, *_offsets(model, B, rng, device)); loss = _loss(z, yb, cw, c["aux"], c["joint"])
            opt.zero_grad(set_to_none=True); loss.backward()
            if pen_sess is not None and step % rt["pen_every"] == 0:
                ia, io = pen_sess[int(rng.integers(len(pen_sess)))]; n_ = rt["pen_n"]
                rows = np.concatenate([rng.choice(ia, n_, replace=len(ia) < n_), rng.choice(io, n_, replace=len(io) < n_)])
                f = model.features(At[torch.as_tensor(rows, device=device)], *_offsets(model, 2 * n_, rng, device)); pl = 0.0
                for v in f.values(): pl = pl + ((v[:n_].mean(0) - v[n_:].mean(0)) ** 2 / (v.var(0).detach() + 1e-6)).mean()
                (rt["pen"] * pl).backward(); hist.append(float(pl.detach()))
            opt.step(); sched.step(); model.renorm()
            for _ in range(ext["per"] if ext else 0):
                d_i = int(rng.choice(len(info), p=p_ds)); dd = info[d_i]; be_np = np.sort(rng.choice(rows_e[d_i], ext["batch"])); be = torch.as_tensor(be_np, device=device); yl = yC[be] - dd["offset"]
                ya = F.one_hot(yl, dd["n_cls"]).float() * (1 - c["smooth"]) + c["smooth"] / dd["n_cls"]; yp = F.one_hot(yl.clamp(max=2), 3).float() * (1 - c["smooth"]) + c["smooth"] / 3
                xe = torch.as_tensor(np.asarray(XC[be_np]), device=device).float(); lo, hi = c["amp"]; xe = xe * torch.empty(len(be), 1, 1, device=device).uniform_(lo, hi)
                if c["ch_drop"] > 0: xe = xe * (torch.rand(len(be), xe.shape[1], 1, device=device) > c["ch_drop"]).float()
                xe, (ya, yp) = mix(xe, [ya, yp], sC[be]); ze = model(xe, *_offsets(model, len(be), rng, device)); sl = slice(3 + dd["offset"], 3 + dd["offset"] + dd["n_cls"]); le2 = 0.0
                for key in [k for k in ze if k != "all" and (k != "slow" or ext["slow"])] or ["all"]:
                    le2 = le2 + -(F.log_softmax(ze[key][:, sl], -1) * ya * cws[d_i]).sum(-1).mean()
                    if ext["shared"] > 0 and d_i == bnci:
                        m = (yl < 3).float(); lp = -(F.log_softmax(ze[key][:, :3], -1) * yp).sum(-1); le2 = le2 + ext["shared"] * (lp * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True); (ext["w"] * le2).backward(); opt.step(); sched.step(); model.renorm()
            step += 1
        if log and (ep % max(1, E_ // 6) == 0 or ep in (2, E_)): log(f"  seed {seed} ep {ep} loss {float(loss.detach()):.3f} run-type penalty {np.mean(hist[-200:]) if hist else float('nan'):.4f} {time.time() - t0:.0f}s")
    return model


def _seed_worker(args):
    cfg, seed, device, npz, corpus_root = args
    if cfg["net"].get("deterministic"):      # as track2/pop_net._seed_worker: bit-reproducible training on one GPU type (the shipped teacher's setting)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True, warn_only=True)
    else: torch.backends.cudnn.benchmark = True
    a = np.load(npz); d = {k: a[k] for k in a.files}; c = {**DEFAULTS, **cfg["net"]}
    corpus = _load_corpus(corpus_root, "sup1", device) if c.get("ext") else None; logs = []
    model = train_one(cfg, d, seed, device, corpus, log=lambda s: (print(s, flush=True), logs.append(s)))
    te = np.flatnonzero(~d["tr"]); out = predict(model, d["A"][te], device) if len(te) else {}
    return dict(out=out, state={k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}, log=logs)


def run_fold(cfg, held_out, seeds, device="cpu", X=None, meta=None, corpus_root=None, par=1, tmp=None):
    from track2.deep_common import seg_session
    t0 = time.time(); c = {**DEFAULTS, **cfg["net"]}; tr = fold_mask(meta, held_out); assert c["dc"] and c["centre"] == 0
    A, prior = prepare_full(X, meta, np.flatnonzero(tr), c["k0"])
    if tmp is None:
        import tempfile
        tmp = os.path.join(tempfile.gettempdir(), f"runtype_fold_{os.getpid()}.npz")
    np.savez(tmp, A=A, tr=tr, y=meta["y"], subj=meta["subject"], seg_id=np.unique(seg_session(meta), return_inverse=True)[1], onl=np.char.startswith(np.asarray(meta["task"]).astype(str), "Online"))
    args = [(cfg, s, device, tmp, corpus_root) for s in seeds]
    if par > 1:
        import torch.multiprocessing as mp
        with mp.get_context("spawn").Pool(min(par, len(seeds))) as pool: res = pool.map(_seed_worker, args)
    else: res = [_seed_worker(a) for a in args]
    os.remove(tmp); P = {}
    for r in res:
        for k, p in r["out"].items(): P[k] = P.get(k, 0.0) + p / len(seeds)
    return dict(idx=np.flatnonzero(~tr), P=P, prior=prior, people=sorted(set(meta["subject"][tr].tolist())), sessions=sorted(set(seg_session(meta)[tr].tolist())), n_train=int(tr.sum()),
                states=[r["state"] for r in res], log=[r["log"] for r in res], seconds=time.time() - t0)


def modal_fold(name, cfg, fold, seeds, par, vol):
    """results in /vol/runs/<name>/ in the format of track2/pop_modal.fold (the blob is what track2/pop_plain.export reads)."""
    import shutil
    from track2 import pop_modal as pm
    path = f"/vol/runs/{name}/{pm._key(fold)}.json"; vol.reload()
    if os.path.exists(path) and os.path.exists(path[:-5] + ".pt"): return dict(fold=fold, cached=True)
    t0 = time.time(); X, meta, held = pm._data(fold); os.makedirs("/tmp/corpus", exist_ok=True)
    for f in ("sup1_X.npy", "sup1_meta.npz", "sup1_info.json"):
        if not os.path.exists(f"/tmp/corpus/{f}"): shutil.copy(f"/ext/{cfg.get('corpus', 'aligned')}/{f}", f"/tmp/corpus/{f}")       # cfg "corpus": folder of the external corpus on pnpl-track2-pretrain (a rebuilt one in a from-scratch rebuild)
    r = run_fold(cfg, held, seeds, "cuda", X, meta, "/tmp/corpus", par); os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(cfg=cfg["net"], rt=cfg.get("rt", {}), seeds=list(seeds), fold=fold, k0=float(cfg["net"].get("k0", 2.0)), prior=r["prior"], people=r["people"],
                    sessions=r["sessions"], n_train=r["n_train"], run=name, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),      # audit: training sessions / rows of the fold
                    states=[{k: torch.as_tensor(v) for k, v in st.items()} for st in r["states"]]), path[:-5] + ".pt")
    out = dict(fold=fold, idx=r["idx"].tolist(), P={("120" if k == "all" else f"120:{k}"): v.round(5).tolist() for k, v in r["P"].items()}, seconds=time.time() - t0, log=r["log"])
    json.dump(out, open(path, "w")); vol.commit(); acc = None
    if len(r["idx"]):
        y = meta["y"][r["idx"]]; onl = np.char.startswith(np.asarray(meta["task"][r["idx"]]).astype(str), "Online"); ok = r["P"]["all"].argmax(1) == y
        acc = [round(float(ok[~onl].mean()), 3), round(float(ok[onl].mean()), 3)]
    return dict(fold=fold, seconds=round(time.time() - t0), acc_acq_onl=acc, log=[l[-1] for l in r["log"]])


if __name__ == "__main__":       # CPU smoke test: python -m track2.runtype_net '<rt json>' <fold> [epochs]
    import sys
    from track2.deep_common import load
    from track2.pop_jobs import TRI3
    torch.set_num_threads(3); X, meta, _, _ = load()
    net = dict(TRI3, epochs=int(sys.argv[3]) if len(sys.argv) > 3 else 1, ext=None)
    r = run_fold(dict(net=net, rt=json.loads(sys.argv[1])), sys.argv[2], [0], "cpu", X, meta, None)
    y = meta["y"][r["idx"]]; print({k: round(float((p.argmax(1) == y).mean()), 3) for k, p in r["P"].items()}, round(r["seconds"]), r["log"][0][-1:])
