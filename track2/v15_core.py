"""v15: person-conditioned versions of all four deep branches, with causal test-time normalisation variants
(reports/track2/v15.md, part B).

CNNs (ShallowNet, FBCNet, InceptionMI): the unchanged person-conditioned recipe of track2/pcond_core.py.
REVE-LoRA16 (the shipped recipe of track2/deep_reve.py / pdeep.REVE: rank 16, alpha 32, 30 epochs): its last
linear layer (C*16 -> 3) becomes the same PCondHead (FiLM + full linear delta per person + a detached person
probe), trained with the same loss (0.5 shared + 0.5 person + 0.1 id + 1e-3 ||delta||^2), the same per-stream
session augmentation (applied to the aligned windows before the REVE transform) and the same same-person,
other-session mixup partner.

Test-time variants, all causal per test session stream (worker order), fixed in advance (k0 = 10 windows):
  plain   as trained (the deployed computation of gated-pcond-cal)
  adabn   (CNNs) every BatchNorm uses running statistics of the stream so far, including the current window:
          mu_t = (k0 mu_train + sum_{j<=t} m_j) / (k0 + t), E[x^2] likewise, var = E[x^2] - mu^2;
          m_j = per-window mean over the non-channel dims, averaged over the window's test crops
  frc     feature re-centring at the head input: f' = f - mu_t(f) + mu_train(f), mu_t the stream's running mean
          of the (crop-mean) features with prior mu_train(f) of weight k0; mu_train = mean over the training rows
  adabn_frc  both (CNNs)
The person classifier (routing evidence) always reads the plain features: id_logp comes from 'plain' only.

Outputs per fold and seed group (seed means): <variant>/shared (n,3) softmax of the crop-mean logits,
<variant>/person (n,P,3), id_logp (n,P) crop-mean log-softmax, in the row order of `idx`.
"""

import time
import types
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from track2 import pcond_core as pc
from track2.deep_cnn import CROP as CNN_CROP, DEFAULTS, TEST_OFFSETS as CNN_OFFSETS

K0 = 10.
REVE_CFG = {"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30]}
CNN_VARIANTS = ("plain", "adabn", "frc", "adabn_frc")
REVE_VARIANTS = ("plain", "frc")


# ------------------------------------------------------------------ causal BatchNorm / feature re-centring
def _causal_bn_forward(self, x):
    g = self._v15_group
    B, C = x.shape[:2]
    red = tuple(range(2, x.dim()))
    m = x.mean(red) if red else x
    s = (x * x).mean(red) if red else x * x
    nw = B // g
    m = m.view(nw, g, C).mean(1)
    s = s.view(nw, g, C).mean(1)
    t = torch.arange(1, nw + 1, device=x.device, dtype=x.dtype)[:, None]
    mu0, e0 = self.running_mean, self.running_var + self.running_mean ** 2
    mu = (K0 * mu0 + m.cumsum(0)) / (K0 + t)
    var = ((K0 * e0 + s.cumsum(0)) / (K0 + t) - mu ** 2).clamp_min(0)
    mu, var = mu.repeat_interleave(g, 0), var.repeat_interleave(g, 0)
    shape = (B, C) + (1,) * (x.dim() - 2)
    y = (x - mu.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
    if self.affine:
        y = y * self.weight.view((1, C) + (1,) * (x.dim() - 2)) + self.bias.view((1, C) + (1,) * (x.dim() - 2))
    return y


@contextmanager
def causal_bn(model, group):
    bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    for m in bns:
        m._v15_group = group
        m.forward = types.MethodType(_causal_bn_forward, m)
    try:
        yield
    finally:
        for m in bns:
            del m.forward


def _frc(f, group, mu_train):
    """f (B, ...) with B = n_windows * group, windows in stream order -> re-centred features."""
    B = f.shape[0]
    nw = B // group
    fw = f.reshape(nw, group, -1).mean(1)
    t = torch.arange(1, nw + 1, device=f.device, dtype=f.dtype)[:, None]
    mu = (K0 * mu_train.reshape(1, -1) + fw.cumsum(0)) / (K0 + t)
    return f - (mu - mu_train.reshape(1, -1)).repeat_interleave(group, 0).reshape(f.shape)


def head_outputs(head, f):
    """PCondHead on features f -> shared (B,3), person (B,P,3), id logits (B,P) (as PCondHead.forward, pid None)."""
    B = len(f)
    shared = head.final(f).reshape(B, 3)
    P = head.gamma.shape[0]
    fr = f.repeat_interleave(P, 0)
    idx = torch.arange(P, device=f.device).repeat(B)
    person = head._pers(fr, idx).view(B, P, 3)
    return shared, person, head.id_head(f.flatten(1))


class _Capture:
    def __init__(self, mod):
        self.f = None
        self.h = mod.register_forward_hook(self)

    def __call__(self, mod, inp, out):
        self.f = inp[0]

    def remove(self):
        self.h.remove()


# ------------------------------------------------------------------ CNN
def train_mean_features(model, head_mod, X, offsets, crop, batch=256, to_input=None):
    cap = _Capture(head_mod)
    tot, n = 0., 0
    model.eval()
    with torch.inference_mode():
        for o in offsets:
            for s in range(0, len(X), batch):
                xb = X[s:s + batch]
                xb = to_input(xb, o) if to_input else xb[:, :, o:o + crop]
                model(xb)
                tot = tot + cap.f.float().sum(0)
                n += len(xb)
    cap.remove()
    return tot / n


def predict_variants(model, head_mod, Xte, streams, offsets, crop, mu_train, variants, to_input=None, autocast=False):
    """streams: list of index arrays (stream order) into Xte. Returns {variant: (shared, person)}, id_logp."""
    model.eval()
    head = head_mod
    G = len(offsets)
    n, P = len(Xte), head.gamma.shape[0]
    out = {v: (torch.zeros(n, 3), torch.zeros(n, P, 3)) for v in variants}
    idl = torch.zeros(n, P)
    dev = Xte.device
    with torch.inference_mode(), torch.autocast(device_type="cuda" if dev.type == "cuda" else "cpu",
                                                dtype=torch.bfloat16, enabled=autocast):
        for idx in streams:
            ii = torch.as_tensor(idx, device=dev)
            xw = Xte[ii]
            # crops interleaved per window: [w0c0, w0c1, w0c2, w1c0, ...]
            xc = torch.stack([to_input(xw, o) if to_input else xw[:, :, o:o + crop] for o in offsets], 1)
            xc = xc.reshape((-1,) + xc.shape[2:])
            for v in variants:
                cap = _Capture(head)
                if v.startswith("adabn"):
                    with causal_bn(model, G):
                        model(xc)
                else:
                    model(xc)
                f = cap.f.float()
                cap.remove()
                if v == "plain":
                    _, _, il = head_outputs(head, f)
                    idl[idx] = F.log_softmax(il.float(), -1).reshape(len(idx), G, P).mean(1).cpu()
                if v.endswith("frc"):
                    f = _frc(f, G, mu_train)
                sh, pe, _ = head_outputs(head, f)
                sh = sh.float().reshape(len(idx), G, 3).mean(1)
                pe = pe.float().reshape(len(idx), G, P, 3).mean(1)
                out[v][0][idx] = torch.softmax(sh, -1).cpu()
                out[v][1][idx] = torch.softmax(pe, -1).cpu()
    return {v: (a.numpy(), b.numpy()) for v, (a, b) in out.items()}, idl.numpy()


def run_cnn(model_name, d, streams, seeds, device, log=print, return_states=False):
    cfg = {**DEFAULTS, **pc.RECIPE[model_name]}
    Xte = torch.as_tensor(d["Ate"], device=device)
    Xtr = torch.as_tensor(d["Atr"], device=device)
    acc, IDL, states = {}, 0., []
    t0 = time.time()
    for seed in seeds:
        model, (sh0, pe0, id0) = pc.train_one(cfg, d["Atr"], d["ytr"], d["ptr"], d["str_"], d["Ate"][:2], seed,
                                             device, True, pc.PC, None)
        head = model.final_layer
        mu = train_mean_features(model, head, Xtr, CNN_OFFSETS, CNN_CROP)
        res, idl = predict_variants(model, head, Xte, streams, CNN_OFFSETS, CNN_CROP, mu, CNN_VARIANTS)
        for v, (a, b) in res.items():
            s0, p0 = acc.get(v, (0., 0.))
            acc[v] = (s0 + a / len(seeds), p0 + b / len(seeds))
        IDL = IDL + idl / len(seeds)
        if return_states:
            states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        log(f"{model_name} seed {seed} {time.time() - t0:.0f}s")
    return acc, IDL, states


def check_plain(model_name, d, streams, seed, device):
    """predict_variants('plain') must equal pcond_core.predict on the same model (test of the stream code)."""
    cfg = {**DEFAULTS, **pc.RECIPE[model_name], "epochs": 1}
    model, (sh0, pe0, id0) = pc.train_one(cfg, d["Atr"], d["ytr"], d["ptr"], d["str_"], d["Ate"], seed, device, True,
                                         pc.PC, None)
    Xte = torch.as_tensor(d["Ate"], device=device)
    mu = train_mean_features(model, model.final_layer, torch.as_tensor(d["Atr"], device=device), CNN_OFFSETS, CNN_CROP)
    res, idl = predict_variants(model, model.final_layer, Xte, streams, CNN_OFFSETS, CNN_CROP, mu, CNN_VARIANTS)
    return dict(shared=float(np.abs(res["plain"][0] - sh0).max()), person=float(np.abs(res["plain"][1] - pe0).max()),
                id=float(np.abs(idl - id0).max()),
                adabn_vs_plain=float(np.abs(res["adabn"][0] - sh0).max()), frc_vs_plain=float(np.abs(res["frc"][0] - sh0).max()))


# ------------------------------------------------------------------ REVE
def build_reve(ch_names, n_people, cfg):
    from track2.deep_reve import DEFAULTS as RD, ReveClf
    cfg = {**RD, **REVE_CFG, **cfg}
    m = ReveClf(ch_names, cfg)
    final = m.head[-1]
    m.head[-1] = pc.PCondHead(final, (final.in_features,), n_people)
    return m, cfg


def _to_reve_t(A):
    """torch version of deep_reve.to_reve on device: (n, C, 480) -> (n, C, 800)."""
    from track2.deep_reve import N200
    X = F.interpolate(A, size=N200, mode="linear", align_corners=False)
    X = (X - X.mean(-1, keepdim=True)) / X.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return X.clamp(-15, 15)


def train_reve(ch_names, d, seed, device, log=None, pcfg=pc.PC):
    from track2.deep_reve import CROP, N200
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nP = int(d["ptr"].max()) + 1
    model, cfg = build_reve(ch_names, nP, {})
    model = model.to(device)
    head = model.head[-1]
    enc_p = [p for n_, p in model.named_parameters() if p.requires_grad and not n_.startswith("head")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": cfg["lr"]}, {"params": model.head.parameters(), "lr": cfg["lr_head"]}],
                            weight_decay=cfg["wd"])
    E, bs = cfg["epochs"], cfg["batch"]
    Atr = torch.as_tensor(d["Atr"], device=device)
    ytr, ptr, str_ = d["ytr"], d["ptr"], d["str_"]
    steps = E * int(np.ceil(len(Atr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg["lr"], cfg["lr_head"]], total_steps=steps, pct_start=0.1)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    yt = torch.as_tensor(ytr, device=device)
    pt = torch.as_tensor(ptr, device=device)
    st = torch.as_tensor(str_, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    pools = []
    for i in range(len(ytr)):
        same = np.flatnonzero(ptr == ptr[i])
        other = same[str_[same] != str_[i]]
        pools.append(other if len(other) else same)
    C = Atr.shape[1]
    nS = int(str_.max()) + 1
    ar = torch.arange(CROP, device=device)
    eye = torch.eye(C, device=device)
    params = [p for p in model.parameters() if p.requires_grad]

    def view(rows, M):
        x = _to_reve_t(torch.bmm(M[st[rows]], Atr[rows]))
        off = torch.as_tensor(rng.integers(0, N200 - CROP + 1, size=len(rows)), device=device)
        return torch.gather(x, 2, (off[:, None, None] + ar[None, None, :]).expand(-1, C, -1))

    t0 = time.time()
    for ep in range(1, E + 1):
        model.train()
        g = torch.exp(pcfg["aug_gain"] * torch.randn(nS, C, 1, device=device))
        M = g * (eye + pcfg["aug_mix"] * torch.randn(nS, C, C, device=device) / np.sqrt(C))
        perm = rng.permutation(len(Atr))
        for s in range(0, len(perm), bs):
            bn = perm[s:s + bs]
            if len(bn) < 4:
                continue
            b = torch.as_tensor(bn, device=device)
            xb = view(b, M)
            yb = Y1[b]
            if cfg["mixup"] > 0 and rng.random() < cfg["mixup"]:
                b2 = torch.as_tensor([pools[i][rng.integers(len(pools[i]))] for i in bn], device=device)
                lam = float(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
                xb = lam * xb + (1 - lam) * view(b2, M)
                yb = lam * yb + (1 - lam) * Y1[b2]
            lo, hi = cfg["amp"]
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(lo, hi)
            if cfg["ch_drop"] > 0:
                xb = xb * (torch.rand(len(b), C, 1, device=device) > cfg["ch_drop"]).float()
            head.pid = pt[b]
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                                enabled=device == "cuda"):
                out = model(xb).float()
            ce = lambda lg: -(F.log_softmax(lg, -1) * yb * cw).sum(-1).mean()
            loss = pcfg["w_shared"] * ce(out[:, 0]) + (1 - pcfg["w_shared"]) * ce(out[:, 1]) \
                + pcfg["w_id"] * F.cross_entropy(head.id_logits.float(), pt[b]) + pcfg["lam"] * head.penalty()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        if log:
            log(f"  reve seed {seed} ep {ep} loss {loss.item():.3f} {time.time() - t0:.0f}s")
    head.pid = None
    return model


def run_reve(ch_names, d, streams, seeds, device, log=print, return_states=False):
    from track2.deep_reve import CROP, TEST_OFFSETS
    Xte = torch.as_tensor(d["Ate"], device=device)
    Xtr = torch.as_tensor(d["Atr"], device=device)
    to_input = lambda xw, o: _to_reve_t(xw)[:, :, o:o + CROP]
    acc, IDL, states = {}, 0., []
    t0 = time.time()
    for seed in seeds:
        model = train_reve(ch_names, d, seed, device)
        head = model.head[-1]
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=device == "cuda"):
            mu = train_mean_features(model, head, Xtr, TEST_OFFSETS, CROP, batch=128, to_input=to_input)
        res, idl = predict_variants(model, head, Xte, streams, TEST_OFFSETS, CROP, mu, REVE_VARIANTS, to_input=to_input,
                                    autocast=device == "cuda")
        for v, (a, b) in res.items():
            s0, p0 = acc.get(v, (0., 0.))
            acc[v] = (s0 + a / len(seeds), p0 + b / len(seeds))
        IDL = IDL + idl / len(seeds)
        if return_states:
            states.append({k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad})
        log(f"reve seed {seed} {time.time() - t0:.0f}s")
    return acc, IDL, states


# ------------------------------------------------------------------ folds
def fold_data(fold, data_path, sch_path):
    """fold: SPLIT:S1k2 | SPLIT:S1k3 | SPLIT:SCH | Pxx -> pcond_core-style dict + test streams (index arrays into
    the test rows, worker order) + channel names."""
    from track2.deep_common import load, order_key, seg_session
    from track2.pdeep import align
    if fold == "SPLIT:SCH":
        X, meta, ch, _ = load(sch_path)
        te = np.isin(meta["subject"], [f"S{i:02d}" for i in range(1, 10)]) & (meta["session"] == "2")
        tr = ~te
        itr, ite, Atr, Ate, _ = align(X, meta, tr, te)
        people = sorted(set(meta["subject"][itr].tolist()))
        ptr = np.array([people.index(s) for s in meta["subject"][itr]])
        seg = seg_session({k: v[itr] for k, v in meta.items()})
        d = dict(itr=itr, ite=ite, Atr=Atr, Ate=Ate, ytr=meta["y"][itr], ptr=ptr,
                 str_=np.unique(seg, return_inverse=True)[1], people=people)
    else:
        X, meta, ch, _ = load(data_path)
        d = pc.proteus_fold(X, meta, fold)
    sub = {k: v[d["ite"]] for k, v in meta.items()}
    o = order_key(sub)
    seg = seg_session(sub)
    streams = [o[seg[o] == s] for s in dict.fromkeys(seg[o].tolist())]
    assert sum(len(s) for s in streams) == len(d["ite"])
    return d, streams, ch


# ------------------------------------------------------------------ final models (all released windows)
def final_train(model_name, X, meta, ch_names, seeds, device, log=print, epochs=None):
    """Person-conditioned model per seed on every released window (all ten people), with the causal EA of
    pcond_core.final_train (run order, k0 2, prior = mean covariance of all windows). Returns dict(states=[per
    seed: CNN state_dict | REVE trainable parameters], mu=[per seed training mean of the head input], prior, k0,
    people, model, seeds, cfg, pc)."""
    from track2.deep_common import causal_ea, covs
    Xd = X - X.mean(-1, keepdims=True)
    C = covs(Xd)
    prior = C.mean(0)
    A = causal_ea(Xd, C, meta, np.arange(len(X)), prior, k0=2.).astype(np.float32)
    people = sorted(set(meta["subject"].tolist()))
    ptr = np.array([people.index(s) for s in meta["subject"]])
    seg = np.char.add(np.char.add(meta["subject"].astype(str), "|"), meta["session"].astype(str))
    d = dict(Atr=A, ytr=meta["y"], ptr=ptr, str_=np.unique(seg, return_inverse=True)[1], Ate=A[:2])
    Xtr = torch.as_tensor(A, device=device)
    states, mus = [], []
    if model_name == "reve":
        from track2.deep_reve import CROP, TEST_OFFSETS
        cfg = None
        for seed in seeds:
            model = train_reve(ch_names, d, seed, device)
            to_input = lambda xw, o: _to_reve_t(xw)[:, :, o:o + CROP]
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                                enabled=device == "cuda"):
                mus.append(train_mean_features(model, model.head[-1], Xtr, TEST_OFFSETS, CROP, 128, to_input).cpu())
            states.append({k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad})
            log(f"final reve seed {seed} done")
        from track2.deep_reve import DEFAULTS as RD
        cfg = {**RD, **REVE_CFG}
    else:
        cfg = {**DEFAULTS, **pc.RECIPE[model_name], **({"epochs": epochs} if epochs else {})}
        for seed in seeds:
            m, _ = pc.train_one(cfg, A, meta["y"], ptr, d["str_"], A[:2], seed, device, True, pc.PC, None)
            mus.append(train_mean_features(m, m.final_layer, Xtr, CNN_OFFSETS, CNN_CROP).cpu())
            states.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
            log(f"final {model_name} seed {seed} done")
    return dict(states=states, mu=mus, prior=prior, k0=2., people=people, cfg=cfg, pc=pc.PC, seeds=list(seeds),
                model=model_name, ch_names=list(ch_names))
