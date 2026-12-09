"""Supervised multi-dataset pretraining of ShallowNet / FBCNet on the external corpus, then the
unchanged PROTEUS LOSO recipe (track2/deep_cnn.py) started from the pretrained weights.

Corpus (built by track2/modal_pretrain_data.py, one npz per dataset x subject, PROTEUS input space):
  align_corpus(): per dataset, per-window channel demean, then causal Euclidean alignment per
  subject x session stream in recording order with the running mean (k0*prior + sum C_j)/(k0+n),
  k0 = 2, prior = the dataset's mean covariance (the PROTEUS recipe, with the dataset playing the
  role of the training pool). Interpolated channels make the covariance rank-deficient; the same
  eps-regularised inverse square root as deep_common.inv_sqrt keeps them in the measured subspace,
  and the aligned windows are rescaled by sqrt(41 / n_measured) so their total variance matches
  full-rank PROTEUS windows.

Pretraining: one network with one output slice per dataset ("per-dataset heads" sharing the
whole trunk). Each step draws a batch from one dataset (probability proportional to sqrt(n_d)),
with the PROTEUS augmentations: random 440-sample crops, amplitude x U(0.8, 1.2), 10% channel
dropout, mixup across different people (p 0.5, Beta(0.4)), class-weighted, label smoothing 0.1,
and log-softmax over that dataset's slice only. 5% of each dataset's people are held out for a
sanity accuracy (never used for any choice that touches PROTEUS).

Fine-tuning: deep_cnn.train_one with deep_cnn.make_model patched to load the pretrained trunk
(every tensor whose shape matches; the 3-class output layer is new unless head="map", which
initialises it from the BNCI2015004 HAND / SUB / WORD rows).
"""

import time

import numpy as np
import torch
import torch.nn.functional as F

from track2 import deep_cnn
from track2.deep_cnn import CROP

PT_DEFAULTS = dict(model="shallow", steps=20000, batch=128, lr=1e-3, wd=1e-2, k0=2., mixup=0.5,
                   mix_alpha=0.4, ch_drop=0.1, amp=(0.8, 1.2), smooth=0.1, holdout=0.05,
                   ds_power=0.5, shared=False, shared_w=1.0)

# Shared task-semantic head (cfg shared=True): 0 MI-hand, 1 SUB (arithmetic), 2 WORD (verbal),
# 3 REST / baseline, 4 OTHER mental task. Only datasets with at least two shared classes contribute
# (a dataset with a single shared class would only teach dataset identity); -1 = not used.
N_SHARED = 5
SHARED = {
    "physionet": [0, 0, 0, 4, 3],      # left, right, both fists -> MI-hand; feet -> OTHER; rest
    "shin2017b": [1, 3],               # subtraction, rest
    "shin2018wg": [2, 3],              # word generation, baseline
    "wang2022": [3, 3, 1, 4, 4],       # eyes closed, eyes open, mathematic, memory, music
    "bnci2015004": [0, 1, 2, 4, 4],    # HAND, SUB, WORD, NAV, FEET
}


def shared_labels(corpus):
    sh = np.full(len(corpus["y"]), -1, np.int64)
    for d_i, d in enumerate(corpus["info"]):
        if d["name"] in SHARED:
            m = corpus["ds"] == d_i
            sh[m] = np.asarray(SHARED[d["name"]])[corpus["y"][m] - d["offset"]]
    return sh


def make_net(name, n_out, n_chans=41, n_times=CROP, sfreq=120.):
    import braindecode.models as bm
    if name == "shallow":
        return bm.ShallowFBCSPNet(n_chans=n_chans, n_outputs=n_out, n_times=n_times,
                                  filter_time_length=13, pool_time_length=36, pool_time_stride=7,
                                  drop_prob=0.5)
    if name == "fbcnet":
        return bm.FBCNet(n_chans=n_chans, n_outputs=n_out, n_times=n_times, sfreq=sfreq)
    raise ValueError(name)


# ------------------------------------------------------------------ corpus
def inv_sqrt_batch(R, eps=1e-3):
    n = R.shape[-1]
    tr = np.trace(R, axis1=-2, axis2=-1)[:, None, None]
    R = R + eps * tr / n * np.eye(n)[None]
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(np.maximum(w, 1e-10))[:, None, :]) @ np.swapaxes(V, -1, -2)


def align_dataset(X, stream, order, n_real, k0=2.):
    """X float (n, 41, T) uV -> causal-EA aligned float16; streams in `order`."""
    X = X.astype(np.float32)
    X -= X.mean(-1, keepdims=True)
    C = np.einsum("nct,ndt->ncd", X, X, dtype=np.float64) / X.shape[-1]
    prior = C.mean(0)
    out = np.empty(X.shape, np.float16)
    scale = np.sqrt(X.shape[1] / n_real)
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)
        idx = idx[np.argsort(order[idx], kind="stable")]
        cs = np.cumsum(C[idx], 0)
        n = np.arange(1, len(idx) + 1)[:, None, None]
        W = inv_sqrt_batch((k0 * prior + cs) / (k0 + n))
        out[idx] = (np.einsum("ncd,ndt->nct", W.astype(np.float32), X[idx]) * scale).astype(np.float16)
    return out, prior


def align_corpus(root, datasets, k0=2., log=print):
    """-> dict(X float16 (N,41,480), y global label, ds index, subj code, offsets, sizes, names)."""
    import glob
    import os
    from track2.pretrain_prep import N_CLASSES
    Xs, ys, dss, subs, info = [], [], [], [], []
    off = 0
    for d_i, name in enumerate(datasets):
        files = sorted(glob.glob(os.path.join(root, name, "*.npz")))
        parts = [np.load(f) for f in files]
        parts = [p for p in parts if len(p["y"])]
        X = np.concatenate([p["X"] for p in parts])
        y = np.concatenate([p["y"] for p in parts]).astype(np.int64)
        stream = np.concatenate([np.char.add(f"{i}:", p["stream"].astype(str)) for i, p in enumerate(parts)])
        order = np.concatenate([p["order"] for p in parts])
        subj = np.concatenate([np.full(len(p["y"]), i) for i, p in enumerate(parts)])
        n_real = int(np.median([p["real"].sum() for p in parts]))
        n_eff = int(np.median([min(int(p["n_src"]), 41) for p in parts]))
        t = time.time()
        A, _ = align_dataset(X, stream, order, max(n_eff, 1), k0)
        log(f"{name}: {len(parts)} people, {len(y)} windows, classes {np.bincount(y).tolist()}, "
            f"measured {n_real}/41, rank {n_eff}, aligned in {time.time() - t:.0f}s")
        Xs.append(A)
        ys.append(y + off)
        dss.append(np.full(len(y), d_i))
        subs.append(subj + 1000 * d_i)
        info.append(dict(name=name, offset=off, n_cls=N_CLASSES[name], n=len(y), people=len(parts)))
        off += N_CLASSES[name]
    return dict(X=np.concatenate(Xs), y=np.concatenate(ys), ds=np.concatenate(dss),
                subj=np.concatenate(subs), info=info, n_out=off)


# ------------------------------------------------------------------ pretraining
def pretrain(cfg, corpus, seed, device="cuda", log=print):
    cfg = {**PT_DEFAULTS, **cfg}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    info = corpus["info"]
    S = corpus["n_out"]  # shared head occupies outputs S .. S+4
    model = make_net(cfg["model"], S + (N_SHARED if cfg["shared"] else 0)).to(device)
    sh = torch.as_tensor(shared_labels(corpus), device=device)
    sh_cnt = np.bincount(shared_labels(corpus)[shared_labels(corpus) >= 0], minlength=N_SHARED).astype(float)
    cw_sh = torch.tensor(sh_cnt.sum() / (N_SHARED * np.maximum(sh_cnt, 1)), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)
    X = torch.as_tensor(corpus["X"], device=device)  # float16
    y = torch.as_tensor(corpus["y"], device=device)
    tr_idx, va_idx = [], []
    hold = np.random.default_rng(1234)  # the same held-out people for every seed
    for d_i, d in enumerate(info):
        rows = np.flatnonzero(corpus["ds"] == d_i)
        people = np.unique(corpus["subj"][rows])
        k = int(round(cfg["holdout"] * len(people))) if len(people) >= 10 else 0
        ho = set(hold.choice(people, k, replace=False).tolist()) if k else set()
        m = np.isin(corpus["subj"][rows], list(ho))
        tr_idx.append(rows[~m])
        va_idx.append(rows[m])
    n = np.array([len(t) for t in tr_idx], float)
    p_ds = n ** cfg["ds_power"] / (n ** cfg["ds_power"]).sum()
    cws = []
    for d_i, d in enumerate(info):
        cnt = np.bincount(corpus["y"][tr_idx[d_i]] - d["offset"], minlength=d["n_cls"]).astype(float)
        cws.append(torch.tensor(cnt.sum() / (d["n_cls"] * np.maximum(cnt, 1)), dtype=torch.float32, device=device))
    subj_t = torch.as_tensor(corpus["subj"], device=device)
    ar = torch.arange(CROP, device=device)
    B = cfg["batch"]
    t0 = time.time()
    for step in range(cfg["steps"]):
        model.train()
        d_i = rng.choice(len(info), p=p_ds)
        d = info[d_i]
        b = torch.as_tensor(rng.choice(tr_idx[d_i], B), device=device)
        off = torch.as_tensor(rng.integers(0, X.shape[-1] - CROP + 1, size=B), device=device)
        xb = X[b][torch.arange(B, device=device)[:, None, None], torch.arange(X.shape[1], device=device)[None, :, None],
                  off[:, None, None] + ar[None, None, :]].float()
        lo, hi = cfg["amp"]
        xb = xb * torch.empty(B, 1, 1, device=device).uniform_(lo, hi)
        if cfg["ch_drop"] > 0:
            xb = xb * (torch.rand(B, xb.shape[1], 1, device=device) > cfg["ch_drop"]).float()
        yl = y[b] - d["offset"]
        yb = F.one_hot(yl, d["n_cls"]).float() * (1 - cfg["smooth"]) + cfg["smooth"] / d["n_cls"]
        use_sh = cfg["shared"] and d["name"] in SHARED
        if use_sh:
            ys = F.one_hot(sh[b], N_SHARED).float() * (1 - cfg["smooth"]) + cfg["smooth"] / N_SHARED
        if cfg["mixup"] > 0 and rng.random() < cfg["mixup"]:
            sb = subj_t[b]
            p2 = torch.randperm(B, device=device)
            same = sb == sb[p2]
            if same.any():
                p2 = torch.where(same, torch.roll(p2, 1), p2)
            lam = float(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
            xb = lam * xb + (1 - lam) * xb[p2]
            yb = lam * yb + (1 - lam) * yb[p2]
            if use_sh:
                ys = lam * ys + (1 - lam) * ys[p2]
        out = model(xb)
        logits = out[:, d["offset"]:d["offset"] + d["n_cls"]]
        loss = -(F.log_softmax(logits, -1) * yb * cws[d_i]).sum(-1).mean()
        if use_sh:
            loss = loss + cfg["shared_w"] * -(F.log_softmax(out[:, S:S + N_SHARED], -1) * ys * cw_sh).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, cfg["steps"] // 4) == 0 or step + 1 == cfg["steps"]:
            acc = evaluate_heads(model, X, corpus, va_idx, device)
            log(f"seed {seed} step {step + 1} loss {loss.item():.3f} {time.time() - t0:.0f}s held-out bal-acc " +
                " ".join(f"{info[i]['name']}:{a:.2f}" for i, a in acc.items()))
    model.eval()
    return model.cpu(), evaluate_heads(model.to(device), X, corpus, va_idx, device)


def evaluate_heads(model, X, corpus, va_idx, device):
    from sklearn.metrics import balanced_accuracy_score
    model.eval()
    out = {}
    with torch.inference_mode():
        for d_i, d in enumerate(corpus["info"]):
            rows = va_idx[d_i]
            if not len(rows):
                continue
            pr = []
            for s in range(0, len(rows), 512):
                xb = X[torch.as_tensor(rows[s:s + 512], device=device)][:, :, 20:20 + CROP].float()
                pr.append(model(xb)[:, d["offset"]:d["offset"] + d["n_cls"]].argmax(1).cpu().numpy())
            out[d_i] = float(balanced_accuracy_score(corpus["y"][rows] - d["offset"], np.concatenate(pr)))
    model.train()
    return out


# ------------------------------------------------------------------ fine-tuning on PROTEUS
def _load_trunk(model, state, head=None):
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    if head is not None:  # (rows, state) -> initialise the 3-class head from these pretrained rows
        rows, full = head
        for k, v in full.items():
            if k in own and k not in keep and v.shape[0] != own[k].shape[0] and v.shape[1:] == own[k].shape[1:]:
                keep[k] = v[rows].clone()
    missing = [k for k in own if k not in keep]
    model.load_state_dict({**own, **keep})
    return missing


def run_fold_pretrained(cfg, held_out, seeds, states, device="cuda", X=None, meta=None, head_rows=None,
                        log=print):
    """deep_cnn.run_fold with pretrained initialisation; states[seed] = pretrained state dict."""
    from track2.deep_common import train_mask
    cfg = {**deep_cnn.DEFAULTS, **cfg}
    t0 = time.time()
    tr = train_mask(meta, held_out)
    A, prior = deep_cnn.prepare(X, meta, np.flatnonzero(tr), cfg["k0"], cfg["chz"], cfg.get("car", False))
    te = ~tr if held_out is not None else np.zeros(len(X), bool)
    Xte = A[te] if te.any() else A[:2]
    orig = deep_cnn.make_model
    P, models, missing = {}, [], None
    try:
        for seed in seeds:
            st = states[seed]

            def mm(name, n_chans, n_times, sfreq=120., _st=st):
                m = orig(name, n_chans, n_times, sfreq)
                nonlocal missing
                missing = _load_trunk(m, _st, (head_rows, _st) if head_rows is not None else None)
                return m
            deep_cnn.make_model = mm
            model, out = deep_cnn.train_one(cfg, A[tr], meta["y"][tr], meta["subject"][tr], Xte, seed, device, log)
            models.append(model.cpu())
            for ep, p in out.items():
                P[ep] = P.get(ep, 0.) + p / len(seeds)
    finally:
        deep_cnn.make_model = orig
    log(f"fold {held_out} {cfg['model']} pretrained done in {time.time() - t0:.0f}s; newly initialised: {missing}")
    return dict(idx=np.flatnonzero(te), P=P, seconds=time.time() - t0, prior=prior,
                models=models if held_out is None else None, missing=missing)


# ------------------------------------------------------------------ joint training (co-training)
class Sliced(torch.nn.Module):
    """Expose only the PROTEUS 3-class slice of a multi-head network (for deep_cnn.predict)."""

    def __init__(self, net, start):
        super().__init__()
        self.net, self.start = net, start

    def forward(self, x):
        return self.net(x)[:, self.start:self.start + 3]


CO_DEFAULTS = dict(ext_per=1, ext_batch=64, ext_w=1.0, bnci_to_proteus=False, ext_datasets=None)


def cotrain_one(cfg, Xtr, ytr, subj_tr, Xte, corpus, seed, device):
    """deep_cnn.train_one plus interleaved external batches on per-dataset heads.

    PROTEUS steps are exactly deep_cnn.train_one's (same epochs, batch, augmentation, schedule);
    after each PROTEUS step, `ext_per` external steps (one dataset per batch, p ~ sqrt(n_d)) with
    loss weight ext_w. bnci_to_proteus: BNCI2015004 HAND / SUB / WORD windows also train the
    PROTEUS head (shared label space)."""
    cfg = {**deep_cnn.DEFAULTS, **CO_DEFAULTS, **cfg}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    info = corpus["info"]
    keep_ds = [i for i, d in enumerate(info) if cfg["ext_datasets"] is None or d["name"] in cfg["ext_datasets"]]
    S = corpus["n_out"]
    net = make_net(cfg["model"], S + 3).to(device)
    model = Sliced(net, S)
    E = cfg["epochs"]
    steps_per = int(np.ceil(len(Xtr) / cfg["batch"]))
    total = E * steps_per * (1 + cfg["ext_per"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.1)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    Xt = torch.as_tensor(Xtr, device=device)
    Xe = torch.as_tensor(Xte, device=device)
    yt = torch.as_tensor(ytr, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    subj_codes = torch.as_tensor(np.unique(subj_tr, return_inverse=True)[1], device=device)
    # external
    XC = corpus["X_t"]
    yC = corpus["y_t"]
    sC = corpus["subj_t"]
    rows = [np.flatnonzero(corpus["ds"] == i) for i in range(len(info))]
    n = np.array([len(rows[i]) if i in keep_ds else 0 for i in range(len(info))], float)
    p_ds = n ** 0.5 / (n ** 0.5).sum()
    cws = []
    for d_i, d in enumerate(info):
        cnt = np.bincount(corpus["y"][rows[d_i]] - d["offset"], minlength=d["n_cls"]).astype(float)
        cws.append(torch.tensor(cnt.sum() / (d["n_cls"] * np.maximum(cnt, 1)), dtype=torch.float32, device=device))
    bnci = next((i for i, d in enumerate(info) if d["name"] == "bnci2015004"), None)
    T = Xtr.shape[-1]
    ar = torch.arange(CROP, device=device)

    def aug(xsrc, b, T_):
        B = len(b)
        off = torch.as_tensor(rng.integers(0, T_ - CROP + 1, size=B), device=device)
        xb = xsrc[b][torch.arange(B, device=device)[:, None, None], torch.arange(xsrc.shape[1], device=device)[None, :, None],
                     off[:, None, None] + ar[None, None, :]].float()
        lo, hi = cfg["amp"]
        xb = xb * torch.empty(B, 1, 1, device=device).uniform_(lo, hi)
        if cfg["ch_drop"] > 0:
            xb = xb * (torch.rand(B, xb.shape[1], 1, device=device) > cfg["ch_drop"]).float()
        return xb

    def mix(xb, ys, sb):
        if cfg["mixup"] > 0 and rng.random() < cfg["mixup"]:
            p2 = torch.randperm(len(xb), device=device)
            same = sb == sb[p2]
            if same.any():
                p2 = torch.where(same, torch.roll(p2, 1), p2)
            lam = float(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
            xb = lam * xb + (1 - lam) * xb[p2]
            ys = [lam * y + (1 - lam) * y[p2] for y in ys]
        return xb, ys

    out = {}
    for ep in range(1, E + 1):
        net.train()
        perm = torch.as_tensor(rng.permutation(len(Xt)), device=device)
        for s in range(0, len(perm), cfg["batch"]):
            b = perm[s:s + cfg["batch"]]
            if len(b) < 4:
                continue
            xb, (yb,) = mix(aug(Xt, b, T), [Y1[b]], subj_codes[b])
            loss = -(F.log_softmax(net(xb)[:, S:S + 3], -1) * yb * cw).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            for _ in range(cfg["ext_per"]):
                d_i = int(rng.choice(len(info), p=p_ds))
                d = info[d_i]
                be = torch.as_tensor(rng.choice(rows[d_i], cfg["ext_batch"]), device=device)
                yl = yC[be] - d["offset"]
                ya = F.one_hot(yl, d["n_cls"]).float() * (1 - cfg["smooth"]) + cfg["smooth"] / d["n_cls"]
                yp = F.one_hot(yl.clamp(max=2), 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
                xe, (ya, yp) = mix(aug(XC, be, XC.shape[-1]), [ya, yp], sC[be])
                o = net(xe)
                le = -(F.log_softmax(o[:, d["offset"]:d["offset"] + d["n_cls"]], -1) * ya * cws[d_i]).sum(-1).mean()
                if cfg["bnci_to_proteus"] and d_i == bnci:
                    # mixup partners may come from NAV/FEET; keep only rows whose own label is HAND/SUB/WORD
                    m = (yl < 3).float()
                    lp = -(F.log_softmax(o[:, S:S + 3], -1) * yp).sum(-1)
                    le = le + (lp * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                (cfg["ext_w"] * le).backward()
                opt.step()
                sched.step()
        if ep in cfg["ckpts"] or ep == E:
            out[ep] = deep_cnn.predict(model, Xe, device)
    return model, out


def run_fold_cotrain(cfg, held_out, seeds, corpus, device="cuda", X=None, meta=None, log=print):
    from track2.deep_common import train_mask
    cfg = {**deep_cnn.DEFAULTS, **CO_DEFAULTS, **cfg}
    t0 = time.time()
    tr = train_mask(meta, held_out)
    A, prior = deep_cnn.prepare(X, meta, np.flatnonzero(tr), cfg["k0"], cfg["chz"], cfg.get("car", False))
    te = ~tr if held_out is not None else np.zeros(len(X), bool)
    Xte = A[te] if te.any() else A[:2]
    corpus = dict(corpus, X_t=torch.as_tensor(corpus["X"], device=device),
                  y_t=torch.as_tensor(corpus["y"], device=device),
                  subj_t=torch.as_tensor(corpus["subj"] + 10 ** 6, device=device))
    P, models = {}, []
    for seed in seeds:
        model, out = cotrain_one(cfg, A[tr], meta["y"][tr], meta["subject"][tr], Xte, corpus, seed, device)
        models.append(model.cpu())
        for ep, p in out.items():
            P[ep] = P.get(ep, 0.) + p / len(seeds)
    log(f"fold {held_out} cotrain done in {time.time() - t0:.0f}s")
    return dict(idx=np.flatnonzero(te), P=P, seconds=time.time() - t0, prior=prior,
                models=models if held_out is None else None, missing=None)
