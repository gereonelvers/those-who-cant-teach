"""Bed 3: the tri3 teacher of the package for a bed with K classes, trained with the SHIPPED RECIPE (track2/pop_jobs.TRI3: three streams,
between-person augmentation 0.5 / 0.5 / 0.5, cross-person mixup, person-balanced batches, six seeds, external co-training on the shipped
corpus with one external batch per bed batch; external windows whose class is a bed class also train the bed's outputs at weight 0.3, as
Scherer's HAND / SUB / WORD windows do for PROTEUS).

train_one is track2/anat_bed_net.train_one (t2-anatomy; itself track2/runtype_net.train_one's loop) with the class count as a parameter, a
class MAP for the shared outputs (external class -> bed class) and data sets that are left out of the external batches (the bed's own source).
Epochs: the recipe's 120 for a training set of PROTEUS's size; for a larger one the number of steps is kept (epochs = 120 x 2,400 / windows,
at least 30), as track2/anat_dreyer_net does for its 69-person teachers.

RECIPES (arms; `teacher` of track2/bed3_modal.py):
  R        the shipped recipe
  pair     the Dreyer bed's selection (reports/track2/teacher-bed-recipes.md, "combo2"): dropout before the read-outs 0.25 / 0.75 / 0.75 and
           twelve seeds of half the length
  triple   the pair trained as students: targets = half the hard labels, half the fused posterior of the key's R ensemble on the training windows
READ-OUTS refitted on the training people (the v29 rule, track2/pop_t2_heads._fit: per seed and stream a logistic read-out on standardised
  head inputs, L2 osc 0.1 / sh 0.01 / slow 1.0, people weighted equally): "ro-all" every training window, "ro-t0" the windows of run type 0
  (PhysionetMI: the executed runs; there is no acquisition / online distinction on this bed, see the report)."""
import time

import numpy as np

TRI3 = {"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2,
        "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person"}              # pop_jobs.TRI3 without "ext" (handled here)
EXT = dict(per=1, batch=64, w=1.0, shared=0.3)
DROP = {"osc_drop": 0.25, "sh_drop": 0.75, "slow_drop": 0.75}
ARMS = {
    "R": dict(),
    "pair": dict(net=DROP, epoch_f=0.5, seeds=tuple(range(12))),
    "triple": dict(net=DROP, epoch_f=0.5, seeds=tuple(range(12)), distill=0.5),
    "noext": dict(ext=None),                                    # no external co-training (a teacher known to be worse: the low end of the range of arms)
    "drop": dict(net=DROP),                                     # the pair's two changes one at a time
    "s12": dict(epoch_f=0.5, seeds=tuple(range(12))),
}
L2 = dict(osc=0.1, sh=0.01, slow=1.0); SW = dict(osc=1.0, sh=1.0, slow=0.5); XV = ("osc", "sh", "slow")


def arm_cfg(name, n_train):
    a = ARMS[name]; ep = int(np.clip(round(120 * 2400 / max(n_train, 1)), 30, 120)); ep = max(15, int(round(ep * a.get("epoch_f", 1.0))))
    return dict(net={**TRI3, **a.get("net", {}), "epochs": ep}, ext=a.get("ext", EXT), seeds=tuple(a.get("seeds", range(6))), distill=a.get("distill", 0.0))


def covs(X, chunk=2048):
    """covariance of every window (mean over time removed), float64, in chunks"""
    out = np.empty((len(X), X.shape[1], X.shape[1]))
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].astype(np.float64); x = x - x.mean(-1, keepdims=True); out[i:i + chunk] = np.einsum("nct,ndt->ncd", x, x) / x.shape[-1]
    return out


def align(X, C, order, prior, k0=2.0, scale=1.0):
    """causal Euclidean alignment of the windows `order` (delivered order) as PopBranch.step_raw (track2/anat_dreyer_net.align)"""
    from track2.deep_common import inv_sqrt
    out = np.empty((len(order),) + X.shape[1:], np.float32); S, n = k0 * prior, k0
    for i, j in enumerate(order):
        S = S + C[j]; n += 1; out[i] = (inv_sqrt(S / n) @ X[j].astype(np.float32)).astype(np.float32) * scale
    return out


def train_one(cfg, d, seed, device, K, corpus=None, soft=None, shared=None, exclude=(), log=None):
    """d: A (n, 41, 480) aligned training windows, y, subj.  Output layout of the network: [K bed outputs | external slices]."""
    import torch
    import torch.nn.functional as F
    from track2.pop_net import DEFAULTS, PopNet, _loss, _offsets, augment
    c = {**DEFAULTS, **cfg["net"]}; ext = cfg["ext"]; torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ytr, subj_tr = d["y"], d["subj"]; n = len(ytr); S = corpus["n_out"] if ext else 0
    model = PopNet(c, d["A"].shape[1], K + S).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    E_ = c["epochs"]; steps_per = int(np.ceil(n / c["batch"])); total = E_ * steps_per * (1 + (ext["per"] if ext else 0))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=total, pct_start=0.1)
    cw = torch.tensor(n / (K * np.maximum(np.bincount(ytr, minlength=K), 1)), dtype=torch.float32, device=device)
    At = torch.as_tensor(d["A"], device=device)
    Y1 = F.one_hot(torch.as_tensor(ytr, device=device).long(), K).float() * (1 - c["smooth"]) + c["smooth"] / K
    if soft is not None: Y1 = (1 - cfg["distill"]) * Y1 + cfg["distill"] * torch.as_tensor(soft, dtype=torch.float32, device=device)
    subj_np = np.unique(subj_tr, return_inverse=True)[1]; subj_t = torch.as_tensor(subj_np, device=device)
    assert c["balance"] == "person" and c["mix_mode"] == "any" and not c["sw"] and c["poe"] == 0 and c["ema"] == 0 and c["recol_ext"] == 0
    p_samp = 1.0 / np.bincount(subj_np)[subj_np]; p_samp = p_samp / p_samp.sum(); eig = None
    if c["aug_recol"] > 0:
        sub_ = np.sort(np.random.default_rng(seed).choice(n, min(n, 6000), replace=False)) if n > 6000 else np.arange(n)       # covariance pool of the re-colouring (all windows up to 6,000)
        Xtr = d["A"][sub_]; C = torch.as_tensor(np.einsum("nct,ndt->ncd", Xtr, Xtr) / Xtr.shape[-1], dtype=torch.float64); C = C / (torch.diagonal(C, dim1=1, dim2=2).mean(-1)[:, None, None])
        w, V = torch.linalg.eigh(C); eig = (torch.clamp(w, min=1e-3).float().to(device), V.float().to(device)); del Xtr
        pool_subj = subj_np[sub_]; pidx = np.zeros(subj_np.max() + 1, int); pidx[pool_subj] = np.arange(len(sub_))        # a pool row of every person (recolour only needs the batch's people)
    if ext:
        info = corpus["info"]; rows_e = [np.flatnonzero(corpus["ds"] == i) for i in range(len(info))]; n_e = np.array([0.0 if dd["name"] in exclude else len(r) for r, dd in zip(rows_e, info)]); p_ds = n_e ** 0.5 / (n_e ** 0.5).sum(); cws = []; smap = {}
        for d_i, dd in enumerate(info):
            cnt = np.bincount(corpus["y"][rows_e[d_i]] - dd["offset"], minlength=dd["n_cls"]).astype(float); cws.append(torch.tensor(cnt.sum() / (dd["n_cls"] * np.maximum(cnt, 1)), dtype=torch.float32, device=device))
            if ext["shared"] > 0 and shared and dd["name"] in shared:
                mp_ = np.full(dd["n_cls"], -1); [mp_.__setitem__(int(a), int(b)) for a, b in shared[dd["name"]].items()]; smap[d_i] = torch.as_tensor(mp_, device=device)
        XC, yC, sC = corpus["X"], corpus["y_t"], corpus["subj_t"]

    def mix(xb, ys, sb):
        if c["mixup"] > 0 and rng.random() < c["mixup"]:
            p2 = torch.randperm(len(xb), device=device); same = sb == sb[p2]
            if same.any(): p2 = torch.where(same, torch.roll(p2, 1), p2)
            lam = float(rng.beta(c["mix_alpha"], c["mix_alpha"])); xb = lam * xb + (1 - lam) * xb[p2]; ys = [lam * y + (1 - lam) * y[p2] for y in ys]
        return xb, ys

    t0 = time.time()
    for ep in range(1, E_ + 1):
        model.train(); perm = rng.choice(n, steps_per * c["batch"], p=p_samp)
        for s in range(0, len(perm), c["batch"]):
            b_np = perm[s:s + c["batch"]]; B = len(b_np); b = torch.as_tensor(b_np, device=device)
            xb = augment(At[b], pidx[subj_np[b_np]], c, rng, eig, pool_subj, device, None) if eig is not None else augment(At[b], b_np, c, rng, None, subj_np, device, None)
            xb, (yb,) = mix(xb, [Y1[b]], subj_t[b])
            z = model(xb, *_offsets(model, B, rng, device)); loss = _loss(z, yb, cw, c["aux"], c["joint"], sl=slice(0, K))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); model.renorm()
            for _ in range(ext["per"] if ext else 0):
                d_i = int(rng.choice(len(info), p=p_ds)); dd = info[d_i]; be_np = np.sort(rng.choice(rows_e[d_i], ext["batch"])); be = torch.as_tensor(be_np, device=device); yl = (yC[be] - dd["offset"]).long()
                ya = F.one_hot(yl, dd["n_cls"]).float() * (1 - c["smooth"]) + c["smooth"] / dd["n_cls"]; ys = [ya]
                if d_i in smap: yb_ = smap[d_i][yl]; ys.append((F.one_hot(yb_.clamp(min=0), K).float() * (1 - c["smooth"]) + c["smooth"] / K) * (yb_ >= 0).float()[:, None])
                xe = torch.as_tensor(np.asarray(XC[be_np]), device=device).float(); lo, hi = c["amp"]; xe = xe * torch.empty(len(be), 1, 1, device=device).uniform_(lo, hi)
                if c["ch_drop"] > 0: xe = xe * (torch.rand(len(be), xe.shape[1], 1, device=device) > c["ch_drop"]).float()
                xe, ys = mix(xe, ys, sC[be]); ze = model(xe, *_offsets(model, len(be), rng, device)); sl = slice(K + dd["offset"], K + dd["offset"] + dd["n_cls"]); le = 0.0
                for key in [k for k in ze if k not in ("all", "slow")] or ["all"]:
                    le = le + -(F.log_softmax(ze[key][:, sl], -1) * ys[0] * cws[d_i]).sum(-1).mean()
                    if d_i in smap:       # shared outputs: a mixed-up target keeps the weight of its mapped part
                        m = ys[1].sum(-1); lp = -(F.log_softmax(ze[key][:, :K], -1) * ys[1]).sum(-1); le = le + ext["shared"] * lp.sum() / m.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True); (ext["w"] * le).backward(); opt.step(); sched.step(); model.renorm()
        if log and (ep % max(1, E_ // 4) == 0 or ep == 1): log(f"  seed {seed} ep {ep}/{E_} loss {float(loss.detach()):.3f} {time.time() - t0:.0f}s")
    return model


def _seed_worker(args):
    import torch
    from track2.pop_net import _load_corpus
    cfg, npz, seed, device, corpus_root, soft_npy, K, shared, exclude = args
    torch.backends.cudnn.benchmark = True
    a = np.load(npz); d = {k: a[k] for k in a.files}
    corpus = _load_corpus(corpus_root, "sup1", device) if cfg["ext"] else None
    model = train_one(cfg, d, seed, device, K, corpus, soft=np.load(soft_npy) if soft_npy else None, shared=shared, exclude=exclude, log=lambda s: print(s, flush=True))
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def models_of(states, cfg, n_ch, device):
    import torch
    from track2.pop_net import DEFAULTS, PopNet
    out = []
    for st in states:
        m = PopNet({**DEFAULTS, **cfg["net"]}, n_ch, st["heads.osc.weight"].shape[0]).to(device); m.load_state_dict({k: torch.as_tensor(v) for k, v in st.items()}); m.eval(); out.append(m)
    return out


def features(models, A, device, batch=512):
    """head inputs of every seed, crop mean: {stream: (n, S, d) float32}"""
    from track2.pop_net import stream_features
    out = {v: [] for v in XV}
    for m in models:
        f = stream_features(m, A, device, batch)
        for v in XV: out[v].append(f[v])
    return {v: np.stack(out[v], 1) for v in XV}


def head_params(models, K):
    return {v: (np.stack([m.heads[v].weight.detach().cpu().numpy()[:K] for m in models]).astype(np.float64), np.stack([m.heads[v].bias.detach().cpu().numpy()[:K] for m in models]).astype(np.float64)) for v in XV}


def posteriors(HP, Fe):
    """the network's own read-out: per stream the seed-mean softmax (n, K); fused = weighted mean of the streams.  -> (fused, {stream: (n, K)})"""
    st = {}
    for v in XV:
        W, b = HP[v]; z = np.einsum("nsd,skd->nsk", Fe[v].astype(np.float64), W) + b[None]; e = np.exp(z - z.max(-1, keepdims=True)); st[v] = (e / e.sum(-1, keepdims=True)).mean(1)
    return sum(SW[v] * st[v] for v in XV) / sum(SW.values()), st


def fit_readout(Ftr, ytr, wtr, K, device, iters=250):
    """track2/anat_dreyer_net.fit_readout for K classes -> {stream: (mu0 (S, d), sd (S, d), W (S, K, d), b (S, K))}"""
    import torch
    out = {}
    for v in XV:
        X = torch.as_tensor(Ftr[v], dtype=torch.float32, device=device); mu0 = X.mean(0); sd = torch.clamp((X - mu0).std(0), min=1e-6); X = ((X - mu0) / sd).permute(1, 0, 2).contiguous()
        S, n, dd = X.shape; Y = torch.nn.functional.one_hot(torch.as_tensor(ytr, device=device).long(), K).float() * 0.9 + 0.1 / K; wt = torch.as_tensor(wtr / wtr.sum(), dtype=torch.float32, device=device)
        W = torch.zeros(S, K, dd, requires_grad=True, device=device); b = torch.zeros(S, K, requires_grad=True, device=device)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(); z = torch.einsum("snd,skd->snk", X, W) + b[:, None]
            loss = -(torch.log_softmax(z, -1) * Y[None] * wt[None, :, None]).sum() + L2[v] * (W * W).sum() / 2; loss.backward(); return loss
        opt.step(closure)
        out[v] = tuple(t.detach().cpu().numpy().astype(np.float64) for t in (mu0, sd, W, b)); del X
    return out


def readout_posterior(R, Fe):
    p = 0.0
    for v in XV:
        mu0, sd, W, b = R[v]; z = np.einsum("nsd,skd->nsk", (Fe[v].astype(np.float64) - mu0) / sd, W) + b[None]; e = np.exp(z - z.max(-1, keepdims=True)); p = p + SW[v] * (e / e.sum(-1, keepdims=True)).mean(1)
    return p / sum(SW.values())


def cz_rows(Z):
    """running z-score of RobustHeadsX._xnorm (track2/anat_dreyer_net.cz_rows)"""
    Z = np.asarray(Z, np.float64); n = np.arange(1, len(Z) + 1, dtype=np.float64)[:, None]; m = np.cumsum(Z, 0) / n
    sd = np.sqrt(np.maximum(np.cumsum(Z * Z, 0) / n - m * m, 0.0)); sd[0] = 1.0; big = n > 5; cs = np.cumsum(np.where(big, sd, 0.0), 0)
    floor = 0.1 * np.maximum(np.where(big, cs / np.maximum(n - 5, 1), sd), 1e-6); return (Z - m) / np.maximum(sd, floor)
