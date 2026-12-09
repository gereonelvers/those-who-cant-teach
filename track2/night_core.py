"""Standalone night pipeline (reports/track2/standalone-night.md): remote side.

Design (own, independent of the package):
  1. every stream (person x session) is whitened with its own mean spatial covariance (regularised Euclidean alignment);
     at test time the reference is causal: (k0 * prior + sum of covariances so far) / (k0 + t);
  2. one small convolutional encoder is trained on ALL corpora at once with two losses:
       - cross-person cross-entropy on the three PROTEUS classes (PROTEUS training people + Scherer 2015),
       - a within-session leave-one-out prototype loss on EVERY corpus, whatever its classes: a window must be closer
         to the mean embedding of the other windows of ITS OWN session with the same label than to those of the other
         labels. This asks for an embedding in which a new person's classes form clusters inside the session, which is
         what the in-stream learner needs, and it lets corpora with other classes contribute;
  3. the held-out person's streams are embedded causally (one pass, plus refreshes of the buffer at checkpoints), and the
     in-stream learner (track2/night_stream.py) runs on the stored embeddings and logits.
"""
import glob
import json
import os
import time

import numpy as np

DATA = "/v/data/proteus_windows_uv.npz"
CORPUS = "/pre/corpus"
CK = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160]
EXT_DEFAULT = ["physionet", "dreyer2023", "lee2019", "shin2017a", "shin2017b", "shin2018wg", "bnci2015004"]


def make_order(d, rows, mode, seed):
    """Same delivery orders as the package instrument (track2/pop_known_modal._make_order)."""
    run = d["run"].astype(int)
    idx = rows[np.lexsort((d["start"][rows], run[rows]))]
    rng = np.random.default_rng(seed)
    if mode == "shuffle":
        idx = rng.permutation(idx)
    elif mode == "task":
        idx = idx[np.lexsort((d["start"][idx], d["task"][idx].astype(str)))]
    elif mode == "runshuffle":
        runs = rng.permutation(np.unique(run[idx]))
        idx = np.concatenate([idx[run[idx] == r] for r in runs])
    elif mode != "chrono":
        raise ValueError(mode)
    return idx


SPLITS = {      # recognised folds: held-out (person, session) pairs, as track2/deep_common.KNOWN_SPLITS and known3_modal.SPLITS
    "S1k2": [("P04", "2"), ("P04", "3"), ("P10", "2"), ("P10", "3")],
    "S1k3": [("P04", "3"), ("P10", "3")],
    "K3-s2": [("P04", "1"), ("P04", "3"), ("P10", "1"), ("P10", "3")],
    "K3-s3": [("P04", "1"), ("P04", "2"), ("P10", "1"), ("P10", "2")],
    "K3-s13": [("P04", "2"), ("P10", "2")],
}


def test_mask(P, fold):
    """Rows held out of every fit: a whole person (fold = "P07") or the sessions of a recognised split (the person's
    other sessions stay in training)."""
    if fold in SPLITS:
        held = {f"{a}|{b}" for a, b in SPLITS[fold]}
        return np.isin(P["sid"], list(held))
    return P["subj"] == fold


def load_proteus():
    d = np.load(DATA)
    out = {k: d[k] for k in ("X", "y", "session", "run", "start", "task")}
    out["subj"] = np.array([s.split("/")[-1] for s in d["subject"]])
    out["session"] = out["session"].astype(str)
    out["sid"] = np.array([a + "|" + b for a, b in zip(out["subj"], out["session"])])
    return out


def load_ext(names):
    """External corpora in PROTEUS shape (track2/pretrain_prep.py). Returns X float16, y, stream id, dataset id."""
    from concurrent.futures import ThreadPoolExecutor
    files = [(n, f) for n in names for f in sorted(glob.glob(f"{CORPUS}/{n}/*.npz"))]

    def one(nf):
        n, f = nf
        z = np.load(f)
        st = np.array([f"{n}:{os.path.basename(f)[:-4]}:{s}" for s in z["stream"]])
        return z["X"], z["y"].astype(np.int64), st, np.full(len(st), names.index(n))
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(one, files))
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]))


def covs_gpu(X, dev, bs=4096):
    """Per-window spatial covariance after removing the window mean of every channel. X: numpy (n, C, T)."""
    import torch
    out = []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(np.asarray(X[i:i + bs], dtype=np.float32), device=dev)
        x = x - x.mean(-1, keepdim=True)
        out.append((x @ x.transpose(1, 2) / x.shape[-1]).double())
    return torch.cat(out)


def inv_sqrt(R, eps):
    """Regularised inverse square root of a batch of covariances (double)."""
    import torch
    C = R.shape[-1]
    tr = torch.diagonal(R, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    R = R + eps * tr * torch.eye(C, dtype=R.dtype, device=R.device)
    w, V = torch.linalg.eigh(R)
    return (V * w.clamp_min(1e-12).rsqrt()[..., None, :]) @ V.transpose(-1, -2)


def whiten_streams(X, stream, dev, eps, bs=2048):
    """Full-stream alignment for training data. Returns half-precision tensor on the device and the stream covariances."""
    import torch
    Cv = covs_gpu(X, dev)
    out = torch.empty((len(X),) + X.shape[1:], dtype=torch.float16, device=dev)
    ref = {}
    ust, inv = np.unique(stream, return_inverse=True)
    for k, s in enumerate(ust):
        idx = np.flatnonzero(inv == k)
        R = Cv[torch.as_tensor(idx, device=dev)].mean(0)
        ref[s] = R
        W = inv_sqrt(R, eps).float()
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            x = torch.as_tensor(np.asarray(X[j], dtype=np.float32), device=dev)
            x = x - x.mean(-1, keepdim=True)
            out[torch.as_tensor(j, device=dev)] = (W @ x).half()
    return out, ref


def build_net(cfg):
    import torch
    import torch.nn as nn

    class Shallow(nn.Module):
        """Temporal filter bank -> spatial filters -> log power in overlapping segments -> embedding -> 3-class head."""

        def __init__(s, C=41, T=480):
            super().__init__()
            F1, k, pool, stride, D = cfg.get("F1", 40), cfg.get("k", 25), cfg.get("pool", 75), cfg.get("stride", 15), cfg.get("D", 64)
            s.temp = nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False)
            s.spat = nn.Conv2d(F1, cfg.get("F2", F1), (C, 1), bias=False, groups=cfg.get("groups", 1))
            s.bn = nn.BatchNorm2d(cfg.get("F2", F1))
            s.pool = nn.AvgPool2d((1, pool), (1, stride))
            s.drop = nn.Dropout(cfg.get("drop", 0.5))
            nT = (T - pool) // stride + 1
            s.fc = nn.Linear(cfg.get("F2", F1) * nT, D)
            s.head = nn.Linear(D, 3)

        def embed(s, x):
            x = s.bn(s.spat(s.temp(x[:, None])))
            x = torch.log(s.pool(x * x).clamp_min(1e-6))
            return s.fc(s.drop(x.flatten(1)))

        def forward(s, x):
            e = s.embed(x)
            return e, s.head(e)

    class EEGNetE(nn.Module):
        """EEGNet-style encoder (depthwise spatial, separable temporal) with an embedding output."""

        def __init__(s, C=41, T=480):
            super().__init__()
            F1, Dm, k, D = cfg.get("F1", 16), cfg.get("Dm", 4), cfg.get("k", 61), cfg.get("D", 64)
            F2 = F1 * Dm
            s.b1 = nn.Sequential(nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1),
                                 nn.Conv2d(F1, F2, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
                                 nn.AvgPool2d((1, 4)), nn.Dropout(cfg.get("drop", 0.4)))
            s.b2 = nn.Sequential(nn.Conv2d(F2, F2, (1, 17), padding=(0, 8), groups=F2, bias=False), nn.Conv2d(F2, F2, 1, bias=False),
                                 nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(cfg.get("drop", 0.4)))
            s.fc = nn.Linear(F2 * (T // 32), D)
            s.head = nn.Linear(D, 3)

        def embed(s, x):
            return s.fc(s.b2(s.b1(x[:, None])).flatten(1))

        def forward(s, x):
            e = s.embed(x)
            return e, s.head(e)

    class SpatialFirst(nn.Module):
        """Spatial projection first, then a temporal filter bank on the virtual channels, log power in overlapping
        segments. Same idea as Shallow at a twentieth of the cost (no 40 x 41 x 480 activation)."""

        def __init__(s, C=41, T=480):
            super().__init__()
            S, F1, k, pool, stride, D = cfg.get("S", 48), cfg.get("F1", 64), cfg.get("k", 25), cfg.get("pool", 75), cfg.get("stride", 15), cfg.get("D", 64)
            s.spat = nn.Conv1d(C, S, 1, bias=False)
            s.temp = nn.Conv1d(S, F1, k, padding=k // 2, groups=cfg.get("groups", 1), bias=False)
            s.bn = nn.BatchNorm1d(F1)
            s.pool = nn.AvgPool1d(pool, stride)
            s.drop = nn.Dropout(cfg.get("drop", 0.5))
            s.fc = nn.Linear(F1 * ((T - pool) // stride + 1), D)
            s.head = nn.Linear(D, 3)

        def embed(s, x):
            x = s.bn(s.temp(s.spat(x)))
            return s.fc(s.drop(torch.log(s.pool(x * x).clamp_min(1e-6)).flatten(1)))

        def forward(s, x):
            e = s.embed(x)
            return e, s.head(e)

    return {"shallow": Shallow, "eegnet": EEGNetE, "sf": SpatialFirst}[cfg.get("arch", "shallow")](T=240 if cfg.get("half", 0) else 480)


def mask_second(x, j):
    """Replace second j (120 samples) of every window by its time-reversed neighbour second, so that nothing computed
    from the result depends on the samples of second j. x: (..., 480); j: int or LongTensor (one per window)."""
    import torch
    if isinstance(j, int):
        src = j - 1 if j > 0 else 1
        out = x.clone()
        out[..., 120 * j:120 * j + 120] = torch.flip(x[..., 120 * src:120 * src + 120], dims=[-1])
        return out
    out = x.clone()
    for jj in range(4):
        m = j == jj
        if m.any():
            out[m] = mask_second(x[m], jj)
    return out


def proto_loss(z, y, g, tau):
    """Within-session leave-one-out prototype loss. z: unit-norm embeddings, y: labels, g: session index of every window
    (windows of one session are contiguous blocks of equal size m). Returns mean cross-entropy."""
    import torch
    import torch.nn.functional as F
    S = int(g.max()) + 1
    m = len(z) // S
    z = z.view(S, m, -1)
    y = y.view(S, m)
    K = int(y.max()) + 1
    Y = F.one_hot(y, K).float()                                   # S m K
    sums = torch.einsum("smk,smd->skd", Y, z)                     # S K D
    n = Y.sum(1)                                                  # S K
    loo_s = sums[:, None] - Y[..., None] * z[:, :, None]          # S m K D
    loo_n = n[:, None] - Y                                        # S m K
    P = F.normalize(loo_s / loo_n.clamp_min(1)[..., None], dim=-1)
    logit = tau * torch.einsum("smd,smkd->smk", z, P)
    logit = logit.masked_fill(loo_n < 1, -1e4)
    ok = (loo_n.gather(2, y[..., None])[..., 0] >= 1) & ((loo_n >= 1).sum(-1) >= 2)
    return F.cross_entropy(logit[ok], y[ok])


def prepare(person, ext_names, eps):
    """Training pool without `person`: whitened windows on the GPU, sessions by class, alignment prior. Shared by variants."""
    import torch
    t0 = time.time()
    dev = "cuda"
    P = load_proteus()
    tr = ~test_mask(P, person)
    Xe, ye, se, de = load_ext(ext_names) if ext_names else (np.zeros((0, 41, 480), np.float16), np.zeros(0, np.int64), np.zeros(0, str), np.zeros(0, int))
    print(person, "loaded", len(Xe), "external windows", f"{time.time() - t0:.0f}s", flush=True)
    Xtr = np.concatenate([P["X"][tr].astype(np.float16), Xe]) if len(Xe) else P["X"][tr]
    stream = np.concatenate([np.array(["proteus:" + s for s in P["sid"][tr]]), se])
    ylab = np.concatenate([P["y"][tr], ye])
    npro = int(tr.sum())
    is_sch = np.concatenate([np.zeros(npro, bool), np.char.startswith(se, "bnci2015004:")]) if len(Xe) else np.zeros(npro, bool)
    ce_ok = np.concatenate([np.ones(npro, bool), np.zeros(len(Xe), bool)]) | (is_sch & (ylab < 3))
    XW, ref = whiten_streams(Xtr, stream, dev, eps)
    del Xtr, Xe
    prior = torch.stack([ref[s] for s in ref if s.startswith("proteus:")]).mean(0)
    ust, inv = np.unique(stream, return_inverse=True)
    sessions = {"pro": [], "sch": [], "sch3": [], "ext": []}
    for k, s in enumerate(ust):
        idx = np.flatnonzero(inv == k)
        byc = [idx[ylab[idx] == c] for c in np.unique(ylab[idx])]
        byc = [b for b in byc if len(b) >= 4]
        if len(byc) < 2:
            continue
        kind = "pro" if s.startswith("proteus:") else ("sch" if s.startswith("bnci2015004:") else "ext")
        sessions[kind].append(byc)
        if kind == "sch":
            sessions["sch3"].append(byc[:3])
    # auxiliary targets: every external corpus keeps its own classes (global id = corpus offset + label)
    ds = np.concatenate([np.full(npro, -1), de]).astype(np.int64)
    aux = np.full(len(ylab), -1, np.int64)
    n_ds = int(ds.max()) + 1 if len(de) else 0
    off, masks = 0, []
    for d0 in range(n_ds):
        ncls = int(ylab[ds == d0].max()) + 1
        aux[ds == d0] = off + ylab[ds == d0]
        masks.append((off, ncls))
        off += ncls
    amask = np.zeros((max(n_ds, 1), max(off, 1)), bool)
    for d0, (o0, ncls) in enumerate(masks):
        amask[d0, o0:o0 + ncls] = True
    print(person, "prepared", tuple(XW.shape), {k: len(v) for k, v in sessions.items()}, "aux classes", off, f"{time.time() - t0:.0f}s", flush=True)
    return dict(P=P, XW=XW, prior=prior, sessions=sessions, y_t=torch.as_tensor(ylab, device=dev), ce_t=torch.as_tensor(ce_ok, device=dev),
                sch_t=torch.as_tensor(is_sch, device=dev), ds_t=torch.as_tensor(ds, device=dev), aux_t=torch.as_tensor(aux, device=dev),
                amask=torch.as_tensor(amask, device=dev), n_aux=off)


def train_fold(person, seeds, cfg, tag, prep=None):
    """Train on everybody but `person`, embed the person's streams causally, save one npz per seed."""
    import torch
    import torch.nn.functional as F
    t0 = time.time()
    dev = "cuda"
    eps = cfg.get("eps", 1e-3)
    if prep is None:
        prep = prepare(person, cfg.get("ext", EXT_DEFAULT), eps)
    P, XW, prior, sessions, y_t, ce_t, sch_t = (prep[k] for k in ("P", "XW", "prior", "sessions", "y_t", "ce_t", "sch_t"))
    te = test_mask(P, person)
    m = cfg.get("m", 30)
    nS = cfg.get("nS", [6, 2, 6])            # sessions per batch: PROTEUS, Scherer, other externals
    kinds = cfg.get("kinds", ["pro", "sch", "ext"])
    steps, lr, wd, tau = cfg.get("steps", 3000), cfg.get("lr", 1e-3), cfg.get("wd", 1e-2), cfg.get("tau", 15.0)
    lam = cfg.get("lam", 1.0)
    w_sch = cfg.get("w_sch", 0.5)
    # test streams
    Xte_all = P["X"]
    test_sids = sorted(set(P["sid"][te].tolist()))
    orders = ([("chrono", 0)] + ([("task", 0)] if cfg.get("task", 0) else []) + [("shuffle", s) for s in range(cfg.get("n_shuffle", 5))]
              + [("runshuffle", s) for s in range(cfg.get("n_runshuffle", 0))])
    summary = dict(person=person, tag=tag, seeds=list(seeds), static_oracle=[], static_causal=[], proto_true=[], train_s=[])
    for seed in seeds:
        t1 = time.time()
        torch.manual_seed(seed)
        rng = np.random.default_rng(1000 + seed)
        sess_seed = sessions
        if cfg.get("bag", 0):                             # bagging over people: this seed never sees `bag` of the
            subj_tr = P["subj"][~te]                       # training people (chosen from the seed), for diverse errors
            ppl = sorted(set(subj_tr.tolist()))
            drop = set(np.random.default_rng(5000 + seed).choice(ppl, cfg["bag"], replace=False).tolist())
            sess_seed = dict(sessions, pro=[b for b in sessions["pro"] if subj_tr[b[0][0]] not in drop])
            print(person, seed, "bagging: without", sorted(drop), flush=True)
        net = build_net(cfg).to(dev)
        w_aux = cfg.get("w_aux", 0.0) if prep["n_aux"] else 0.0
        if w_aux:
            net.aux = torch.nn.Linear(net.head.in_features, prep["n_aux"]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
        net.train()
        for step in range(steps):
            idx, gl, yl = [], [], []
            g = 0
            for kind, n in zip(kinds, nS):
                pool = sess_seed[kind]
                if not pool or n == 0:
                    continue
                for si in rng.choice(len(pool), n, replace=len(pool) < n):
                    byc = pool[si]
                    cls = rng.permutation(len(byc))[:max(2, min(len(byc), cfg.get("maxK", 5)))]
                    per = m // len(cls)
                    part, yy = [], []
                    for ci, c in enumerate(cls):
                        b = byc[c]
                        part.append(rng.choice(b, per, replace=len(b) < per))
                        yy += [ci] * per
                    while len(yy) < m:                        # pad to equal block size
                        b = byc[cls[0]]
                        part.append(rng.choice(b, 1))
                        yy.append(0)
                    idx.append(np.concatenate(part))
                    gl += [g] * m
                    yl += yy
                    g += 1
            idx = torch.as_tensor(np.concatenate(idx), device=dev)
            x = XW[idx].float()
            if cfg.get("aug_rot", 0):                         # between-person augmentation 1: one random rotation of the
                A = torch.randn(g, 41, 41, device=dev)        # whitened sensor space per session block (whiteness is kept)
                sig = cfg["aug_rot"] * (torch.rand(g, 1, 1, device=dev) if cfg.get("aug_rot_u", 0) else 1.0)
                Q = torch.linalg.matrix_exp(sig * (A - A.transpose(1, 2)) / 41 ** 0.5)
                x = (Q[:, None] @ x.view(g, m, 41, -1)).view(len(x), 41, -1)
            if cfg.get("aug_rot2", 0):                        # between-person augmentation 1b: the part of the signal above
                Xf = torch.fft.rfft(x.view(g, m, 41, -1), dim=-1)   # a random frequency gets its own extra rotation (people
                fr = torch.arange(Xf.shape[-1], device=dev) * 0.25  # differ in where their slow and fast rhythms sit)
                cut = 8 + 14 * torch.rand(g, 1, 1, 1, device=dev)
                hi = torch.fft.irfft(Xf * (fr[None, None, None, :] >= cut), n=480, dim=-1)
                A2 = torch.randn(g, 41, 41, device=dev)
                Q2 = torch.linalg.matrix_exp(cfg["aug_rot2"] * (A2 - A2.transpose(1, 2)) / 41 ** 0.5)
                xg = x.view(g, m, 41, -1)
                x = (xg - hi + Q2[:, None] @ hi).reshape(len(x), 41, -1)
            if cfg.get("aug_stretch", 0):                     # between-person augmentation 2: one time-stretch per session
                xs = x.view(g, m, 41, -1)                     # block (moves every rhythm's frequency by the same factor)
                outb = []
                for gi in range(g):
                    f = 1 + cfg["aug_stretch"] * (2 * rng.random() - 1)
                    L = int(round(480 * f))
                    xi = F.interpolate(xs[gi], size=L, mode="linear", align_corners=False)
                    if L >= 480:
                        o = (L - 480) // 2
                        xi = xi[..., o:o + 480]
                    else:
                        o = (480 - L) // 2
                        xi = F.pad(xi, (o, 480 - L - o), mode="reflect")
                    outb.append(xi)
                x = torch.stack(outb).view(len(x), 41, 480)
            if cfg.get("aug_tilt", 0):                        # between-person augmentation 3: one random smooth gain
                Xf = torch.fft.rfft(x.view(g, m, 41, -1), dim=-1)   # curve over frequency per session block
                fr = torch.arange(Xf.shape[-1], device=dev) * 0.25  # Hz
                knots = torch.randn(g, 1, 8, device=dev)            # log-gain at 8 knots, 0 to 60 Hz
                curve = F.interpolate(knots, size=Xf.shape[-1], mode="linear", align_corners=True)[:, 0]
                slope = torch.randn(g, 1, device=dev) * torch.log((fr + 1) / 10)[None]
                gain = torch.exp(cfg["aug_tilt"] * (0.5 * curve + 0.5 * slope))
                x = torch.fft.irfft(Xf * gain[:, None, None, :], n=480, dim=-1).reshape(len(x), 41, 480)
            if cfg.get("aug_mix", 0):                         # between-person augmentation 4: blend every window with a
                yb = y_t[idx]                                 # window of the same class from anywhere in the batch
                order = torch.argsort(yb * 100000 + torch.randperm(len(yb), device=dev))
                rank = torch.empty_like(order)
                rank[torch.argsort(yb, stable=True)] = torch.arange(len(yb), device=dev)
                partner = order[rank]
                lm = 1 - cfg["aug_mix"] * torch.rand(len(x), 1, 1, device=dev)
                x = lm * x + (1 - lm) * x[partner]
            if cfg.get("aug_noise", 0):                       # between-person augmentation 5: white noise at a random level
                lev = cfg["aug_noise"] * torch.rand(g, 1, 1, 1, device=dev)   # per session block (whitened data has unit power)
                x = (x.view(g, m, 41, -1) + lev * torch.randn(g, m, 41, x.shape[-1], device=dev)).view(len(x), 41, -1)
            if cfg.get("aug_crop", 0):                        # one random circular shift per window
                sh = torch.randint(-cfg["aug_crop"], cfg["aug_crop"] + 1, (len(x),), device=dev)
                ar = (torch.arange(480, device=dev)[None] + sh[:, None]) % 480
                x = torch.gather(x, 2, ar[:, None, :].expand(-1, 41, -1))
            if cfg.get("aug_shift", 0):
                x = torch.roll(x, int(rng.integers(-cfg["aug_shift"], cfg["aug_shift"] + 1)), -1)
            if cfg.get("aug_scale", 0):
                x = x * torch.exp(cfg["aug_scale"] * torch.randn(len(x), 1, 1, device=dev))
            if cfg.get("mask", 0):                            # leave-one-second-out encoder: most windows lose one second
                jm = torch.randint(0, 4, (len(x),), device=dev)
                keep = torch.rand(len(x), device=dev) < cfg.get("mask_keep", 0.2)
                x = torch.where(keep[:, None, None], x, mask_second(x, jm))
            if cfg.get("half", 0):                            # half-window encoder: one random 2-s crop per window
                hsel = cfg.get("hsel", "")
                st = (torch.randint(0, 241, (len(x),), device=dev) if not hsel else
                      torch.zeros(len(x), dtype=torch.long, device=dev) + (0 if hsel == "a" else 240) if hsel in ("a", "b") else
                      240 * torch.randint(0, 2, (len(x),), device=dev))
                ar = st[:, None] + torch.arange(240, device=dev)[None]
                x = torch.gather(x, 2, ar[:, None, :].expand(-1, 41, -1))
            e, lg = net(x)
            gt = torch.as_tensor(gl, device=dev)
            ep = (e.view(g, m, -1) - e.view(g, m, -1).mean(1, keepdim=True)).view(len(e), -1) if cfg.get("pcen", 0) else e
            lp = proto_loss(F.normalize(ep, dim=-1), torch.as_tensor(yl, device=dev), gt, tau) if lam > 0 else torch.zeros((), device=dev)
            if cfg.get("center", 1):                          # session-centred head: logits of (e - session mean)
                ec = e.view(g, m, -1)
                lg = net.head((ec - ec.mean(1, keepdim=True)).view(len(e), -1))
            ok = ce_t[idx]
            wt = torch.where(sch_t[idx], w_sch, 1.0)[ok]
            lc = (F.cross_entropy(lg[ok], y_t[idx][ok], reduction="none", label_smoothing=cfg.get("ls", 0.1)) * wt).sum() / wt.sum()
            loss = lc + lam * lp
            if w_aux:                                         # external corpora: their own classes on an auxiliary head
                dsb = prep["ds_t"][idx]
                ex = dsb >= 0
                if ex.any():
                    ecen = (e.view(g, m, -1) - e.view(g, m, -1).mean(1, keepdim=True)).view(len(e), -1) if cfg.get("center", 1) else e
                    la = net.aux(ecen[ex]).masked_fill(~prep["amask"][dsb[ex]], -1e4)
                    loss = loss + w_aux * F.cross_entropy(la, prep["aux_t"][idx][ex], label_smoothing=cfg.get("ls", 0.1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % 500 == 0 or step == steps - 1:
                print(person, seed, step, f"ce {lc.item():.3f} proto {lp.item():.3f} {time.time() - t1:.0f}s", flush=True)
        summary["train_s"].append(round(time.time() - t1))
        net.eval()
        out = {}
        gq = torch.Generator(device="cpu").manual_seed(4242)      # the same test rotations for every stream and person
        Aq = torch.randn(max(cfg.get("tta", 1) - 1, 0), 41, 41, generator=gq).to(dev)
        Qtta = [torch.eye(41, device=dev)] + list(torch.linalg.matrix_exp(cfg.get("tta_rot", cfg.get("aug_rot", 0.0)) * (Aq - Aq.transpose(1, 2)) / 41 ** 0.5))
        acc = {"o": [], "c": [], "p": []}
        with torch.inference_mode():
            for sid in test_sids:
                rows0 = np.flatnonzero(P["sid"] == sid)
                for mode, oseed in orders:
                    rows = make_order(P, rows0, mode, oseed)
                    X = torch.as_tensor(Xte_all[rows].astype(np.float32), device=dev)
                    X = X - X.mean(-1, keepdim=True)
                    Cv = (X @ X.transpose(1, 2) / X.shape[-1]).double()
                    T = len(rows)
                    k0 = cfg.get("k0", 1.0)
                    Rt = (k0 * prior + torch.cumsum(Cv, 0)) / (k0 + torch.arange(1, T + 1, device=dev)[:, None, None])
                    Wt = inv_sqrt(Rt, eps).float()
                    Xw1 = torch.einsum("ncd,ndt->nct", Wt, X)
                    emb = lambda x: torch.stack([net(Qj @ x)[0] for Qj in Qtta]).mean(0)   # mean over fixed test rotations
                    key = f"{sid}/{mode}{oseed}"
                    out[key + "/rows"] = rows.astype(np.int32)
                    cks = [c for c in CK if c < T] + [T]
                    if cfg.get("half", 0):                    # the two halves of every window are embedded separately
                        for hn, sl in (("a", slice(0, 240)), ("b", slice(240, 480))):
                            e1 = emb(Xw1[..., sl])
                            out[key + "/e1" + hn] = e1.cpu().numpy().astype(np.float16)
                            for c in cks:
                                ec = emb((Wt[c - 1] @ X[:c])[..., sl])
                                out[key + f"/ck{c}{hn}"] = ec.cpu().numpy().astype(np.float16)
                    else:
                        e1 = emb(Xw1)
                        out[key + "/e1"] = e1.cpu().numpy().astype(np.float16)
                        for c in cks:
                            ec = emb(Wt[c - 1] @ X[:c])
                            out[key + f"/ck{c}"] = ec.cpu().numpy().astype(np.float16)
                        if cfg.get("mask", 0):                # the same with each second left out in turn
                            for j in range(4):
                                out[key + f"/e1m{j}"] = emb(mask_second(Xw1, j)).cpu().numpy().astype(np.float16)
                                for c in cks:
                                    out[key + f"/ck{c}m{j}"] = emb(mask_second(Wt[c - 1] @ X[:c], j)).cpu().numpy().astype(np.float16)
                    if mode == "chrono":                      # quick diagnostics, chronological order
                        y = P["y"][rows]
                        eo = ec                               # full-session reference
                        from sklearn.metrics import balanced_accuracy_score as bacc
                        po = net.head(eo - eo.mean(0, keepdim=True)).argmax(1).cpu().numpy()
                        cm = torch.cumsum(e1, 0) / torch.arange(1, T + 1, device=dev)[:, None]
                        pc = net.head(e1 - cm).argmax(1).cpu().numpy()
                        z = F.normalize(eo, dim=-1)
                        Y = F.one_hot(torch.as_tensor(y, device=dev), 3).float()
                        sums = Y.T @ z
                        loo = F.normalize((sums[None] - Y[..., None] * z[:, None]) / (Y.sum(0)[None] - Y).clamp_min(1)[..., None], dim=-1)
                        pp = torch.einsum("nd,nkd->nk", z, loo).argmax(1).cpu().numpy()
                        zc = F.normalize(eo - eo.mean(0, keepdim=True), dim=-1)      # few-shot read-out: k true labels per class
                        gk = torch.Generator(device="cpu").manual_seed(7)
                        for kshot in (5, 10, 20):
                            a_k = []
                            for _ in range(5):
                                sup = np.concatenate([np.flatnonzero(y == c0)[torch.randperm(int((y == c0).sum()), generator=gk)[:kshot].numpy()] for c0 in range(3)])
                                qry = np.setdiff1d(np.arange(T), sup)
                                pr = F.normalize(torch.stack([zc[sup[y[sup] == c0]].mean(0) for c0 in range(3)]), dim=-1)
                                a_k.append(100 * bacc(y[qry], (zc[qry] @ pr.T).argmax(1).cpu().numpy()))
                            acc.setdefault(f"k{kshot}", []).append(float(np.mean(a_k)))
                        acc["o"].append(100 * bacc(y, po))
                        acc["c"].append(100 * bacc(y, pc))
                        acc["p"].append(100 * bacc(y, pp))
            npro = int((~te).sum())                               # PROTEUS training windows come first in the pool
            out["prior"] = prior.cpu().numpy()                    # alignment prior (mean training-session covariance)
            if cfg.get("half", 0):
                for hn, sl in (("a", slice(0, 240)), ("b", slice(240, 480))):
                    out["emb_mean" + hn] = torch.cat([emb(XW[i:i + 1024, :, sl].float()) for i in range(0, npro, 1024)]).mean(0).cpu().numpy()
            else:
                out["emb_mean"] = torch.cat([emb(XW[i:i + 1024].float()) for i in range(0, npro, 1024)]).mean(0).cpu().numpy()
            out["head_w"] = net.head.weight.cpu().numpy()
            out["head_b"] = net.head.bias.cpu().numpy()
        summary["static_oracle"].append(round(float(np.mean(acc["o"])), 2))
        summary["static_causal"].append(round(float(np.mean(acc["c"])), 2))
        summary["proto_true"].append(round(float(np.mean(acc["p"])), 2))
        for kshot in (5, 10, 20):
            summary.setdefault(f"shot{kshot}", []).append(round(float(np.mean(acc[f"k{kshot}"])), 2))
        os.makedirs(f"/v/runs/{tag}", exist_ok=True)
        np.savez(f"/v/runs/{tag}/{person}_s{seed}.npz", **out)
        if cfg.get("save_net", 0):
            torch.save(net.state_dict(), f"/v/runs/{tag}/{person}_s{seed}.pt")
        print(person, seed, "oracle %.1f causal %.1f proto-true %.1f" % (summary["static_oracle"][-1], summary["static_causal"][-1],
                                                                       summary["proto_true"][-1]), f"{time.time() - t1:.0f}s", flush=True)
    summary["seconds"] = round(time.time() - t0)
    json.dump(summary, open(f"/v/runs/{tag}/{person}_summary.json", "w"))
    return summary
