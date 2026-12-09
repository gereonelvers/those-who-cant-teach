"""Jointly trained person-conditioned CNNs (reports/track2/pcond.md).

One network per seed: a shared trunk (the shipped ShallowNet / FBCNet / InceptionMI recipe of track2/deep_cnn.py)
plus lightweight per-person parameters, all trained jointly on every training person:

  f      = trunk(x)                                  (input of the braindecode `final_layer`)
  shared = final(f)                                  (the shared head: a general model)
  f_p    = f * (1 + gamma_p) + beta_p                (per-person FiLM over the feature channels)
  pers_p = final(f_p) + <dW_p, f_p> + db_p           (per-person head = shared head + delta)
  id     = Linear(flatten(f).detach())               (person classifier on the trunk features; a probe that
                                                      does not move the trunk)

Loss per sample of person p: 0.5 CE(shared) + 0.5 CE(pers_p) + 0.1 CE(id) + LAM * sum_p ||(gamma_p, beta_p,
dW_p, db_p)||^2 (shrinkage of the person parameters towards the shared ones; all deltas start at 0).

Session augmentation (pcond and control alike):
  * every epoch, every training session stream s draws M_s = diag(exp(0.15 z)) (I + 0.1 G / sqrt(C)), applied to
    all of that stream's windows (after the causal EA), so the person parameters cannot key on one session's
    residual spatial / gain signature;
  * mixup (probability 0.5 per batch, Beta(0.4, 0.4), as the recipe) takes the partner from the SAME person and,
    where the person has more than one training session (P04/P10), from a DIFFERENT session; the person label
    stays valid for the mixed sample.
Everything else is the deep_cnn recipe: 120 epochs OneCycle, AdamW, 440-sample crops (test: mean logits of 3),
amplitude x U(0.8, 1.2), 10% channel drop, class weights, label smoothing 0.1.

Control ("same trunk without person parameters"): the identical pipeline with the shared loss only.

Outputs per fold (seed means of softmax probabilities): shared (n, 3), person (n, P, 3) for every training person,
id_logp (n, P) (seed mean of crop-mean log-softmax).
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from track2.deep_cnn import CROP, DEFAULTS, TEST_OFFSETS, make_model

RECIPE = {"shallow": {"model": "shallow", "lr": 0.0006}, "fbcnet": {"model": "fbcnet"},
          "inceptionmi": {"model": "inceptionmi"}}
PC = dict(lam=1e-3, w_shared=0.5, w_id=0.1, aug_gain=0.15, aug_mix=0.1)


class PCondHead(nn.Module):
    def __init__(self, final, feat_shape, n_people):
        super().__init__()
        self.final = final
        self.fs = tuple(feat_shape)
        C, D = feat_shape[0], int(np.prod(feat_shape))
        self.gamma = nn.Parameter(torch.zeros(n_people, C))
        self.beta = nn.Parameter(torch.zeros(n_people, C))
        self.dW = nn.Parameter(torch.zeros(n_people, 3, D))
        self.db = nn.Parameter(torch.zeros(n_people, 3))
        self.id_head = nn.Linear(D, n_people)
        self.pid = None      # (B,) long: train mode -> returns (B, 2, 3) [shared, personal]
        self.id_logits = None

    def _film(self, f, idx):
        sh = (-1, self.fs[0]) + (1,) * (len(self.fs) - 1)
        return f * (1 + self.gamma[idx].view(sh)) + self.beta[idx].view(sh)

    def _pers(self, f, idx):
        fp = self._film(f, idx)
        return self.final(fp).reshape(len(fp), 3) + torch.einsum("bkd,bd->bk", self.dW[idx], fp.flatten(1)) \
            + self.db[idx]

    def forward(self, f):
        B = len(f)
        shared = self.final(f).reshape(B, 3)
        self.id_logits = self.id_head(f.detach().flatten(1))
        if self.pid is not None:
            return torch.stack([shared, self._pers(f, self.pid)], 1)
        P = self.gamma.shape[0]
        fr = f.repeat_interleave(P, 0)
        idx = torch.arange(P, device=f.device).repeat(B)
        return torch.cat([shared[:, None], self._pers(fr, idx).view(B, P, 3)], 1)  # (B, 1 + P, 3)

    def penalty(self):
        return (self.gamma ** 2).sum() + (self.beta ** 2).sum() + (self.dW ** 2).sum() + (self.db ** 2).sum()


def build(model_name, n_chans, n_people, pcond=True):
    m = make_model(model_name, n_chans, CROP)
    if not pcond:
        return m
    shape = {}
    h = m.final_layer.register_forward_hook(lambda mod, i, o: shape.__setitem__("s", i[0].shape[1:]))
    with torch.no_grad():
        m.eval()
        m(torch.zeros(2, n_chans, CROP))
    h.remove()
    m.final_layer = PCondHead(m.final_layer, shape["s"], n_people)
    return m


def predict(model, X, device, pcond, batch=128):
    """-> shared (n,3), person (n,P,3) or None, id_logp (n,P) or None; mean logits over the test crops."""
    model.eval()
    head = model.final_layer if pcond else None
    if pcond:
        head.pid = None
    L, I = 0., 0.
    with torch.inference_mode():
        for o in TEST_OFFSETS:
            parts, ids = [], []
            for s in range(0, len(X), batch):
                out = model(X[s:s + batch, :, o:o + CROP]).float()
                parts.append(out if pcond else out[:, None])
                if pcond:
                    ids.append(F.log_softmax(head.id_logits.float(), -1))
            L = L + torch.cat(parts)
            if pcond:
                I = I + torch.cat(ids)
    P = torch.softmax(L / len(TEST_OFFSETS), -1).cpu().numpy()
    if not pcond:
        return P[:, 0], None, None
    return P[:, 0], P[:, 1:], (I / len(TEST_OFFSETS)).cpu().numpy()


def train_one(cfg, Xtr, ytr, ptr, str_, Xte, seed, device, pcond=True, pc=PC, log=None):
    """Xtr aligned training windows; ptr person code (0..P-1); str_ session-stream code. Returns test outputs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nP = int(ptr.max()) + 1
    model = build(cfg["model"], Xtr.shape[1], nP, pcond).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    E = cfg["epochs"]
    steps_per = int(np.ceil(len(Xtr) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=E * steps_per, pct_start=0.1)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    Xt = torch.as_tensor(Xtr, device=device)
    yt = torch.as_tensor(ytr, device=device)
    pt = torch.as_tensor(ptr, device=device)
    st = torch.as_tensor(str_, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    # same-person mixup partners: another session of the person where one exists
    pools = []
    for i in range(len(ytr)):
        same = np.flatnonzero(ptr == ptr[i])
        other = same[str_[same] != str_[i]]
        pools.append(other if len(other) else same)
    T, C = Xtr.shape[-1], Xtr.shape[1]
    nS = int(str_.max()) + 1
    ar = torch.arange(CROP, device=device)
    eye = torch.eye(C, device=device)

    def crops(rows):
        off = torch.as_tensor(rng.integers(0, T - CROP + 1, size=len(rows)), device=device)
        return torch.gather(Xt[rows], 2, (off[:, None, None] + ar[None, None, :]).expand(-1, C, -1))

    for ep in range(1, E + 1):
        model.train()
        g = torch.exp(pc["aug_gain"] * torch.randn(nS, C, 1, device=device))
        M = g * (eye + pc["aug_mix"] * torch.randn(nS, C, C, device=device) / np.sqrt(C))
        perm = rng.permutation(len(Xt))
        for s in range(0, len(perm), cfg["batch"]):
            bn = perm[s:s + cfg["batch"]]
            if len(bn) < 4:
                continue
            b = torch.as_tensor(bn, device=device)
            xb = torch.bmm(M[st[b]], crops(b))
            yb = Y1[b]
            if cfg["mixup"] > 0 and rng.random() < cfg["mixup"]:
                b2 = torch.as_tensor([pools[i][rng.integers(len(pools[i]))] for i in bn], device=device)
                x2 = torch.bmm(M[st[b2]], crops(b2))
                lam = float(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
                xb = lam * xb + (1 - lam) * x2
                yb = lam * yb + (1 - lam) * Y1[b2]
            lo, hi = cfg["amp"]
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(lo, hi)
            if cfg["ch_drop"] > 0:
                xb = xb * (torch.rand(len(b), C, 1, device=device) > cfg["ch_drop"]).float()
            ce = lambda lg: -(F.log_softmax(lg, -1) * yb * cw).sum(-1).mean()
            if pcond:
                head = model.final_layer
                head.pid = pt[b]
                out = model(xb)
                loss = pc["w_shared"] * ce(out[:, 0]) + (1 - pc["w_shared"]) * ce(out[:, 1]) \
                    + pc["w_id"] * F.cross_entropy(head.id_logits, pt[b]) + pc["lam"] * head.penalty()
            else:
                loss = ce(model(xb))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if log and (ep % 30 == 0 or ep == E):
            extra = ""
            if pcond:
                h = model.final_layer
                extra = (f" |gamma| {h.gamma.norm(dim=1).mean():.3f} |beta| {h.beta.norm(dim=1).mean():.3f}"
                         f" |dW| {h.dW.flatten(1).norm(dim=1).mean():.3f} |W0| {_w0norm(h):.3f}")
            log(f"  seed {seed} ep {ep} loss {loss.item():.3f}{extra}")
    if pcond:
        model.final_layer.pid = None
    return model, predict(model, torch.as_tensor(Xte, device=device), device, pcond)


def _w0norm(h):
    return float(sum(p.detach().norm() ** 2 for p in h.final.parameters()) ** .5)


def final_train(model_name, X, meta, seeds, device, epochs=None, pc=PC, log=print):
    """Final person-conditioned models on every released window (all ten people): -> dict(states=[per-seed
    state_dict], prior, k0, people, cfg, pc, seeds). The causal EA is pdeep.align's (run order, k0 2, prior =
    mean covariance of all windows), which the package branch reproduces."""
    from track2.deep_common import causal_ea, covs
    cfg = {**DEFAULTS, **RECIPE[model_name]}
    if epochs:
        cfg["epochs"] = epochs
    Xd = X - X.mean(-1, keepdims=True)
    C = covs(Xd)
    prior = C.mean(0)
    A = causal_ea(Xd, C, meta, np.arange(len(X)), prior, k0=2.).astype(np.float32)
    people = sorted(set(meta["subject"].tolist()))
    ptr = np.array([people.index(s) for s in meta["subject"]])
    seg = np.char.add(np.char.add(meta["subject"].astype(str), "|"), meta["session"].astype(str))
    str_ = np.unique(seg, return_inverse=True)[1]
    states = []
    for seed in seeds:
        m, _ = train_one(cfg, A, meta["y"], ptr, str_, A[:2], seed, device, True, pc, log)
        states.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        log(f"final {model_name} seed {seed} done")
    return dict(states=states, prior=prior, k0=2., people=people, cfg=cfg, pc=pc, seeds=list(seeds),
                model=model_name)


def run(model_name, Atr, ytr, ptr, str_, Ate, seeds, device, pcond=True, epochs=None, pc=PC, log=print):
    cfg = {**DEFAULTS, **RECIPE[model_name]}
    if epochs:
        cfg["epochs"] = epochs
    t0 = time.time()
    S, P, I = 0., 0., 0.
    for seed in seeds:
        _, (s, p, i) = train_one(cfg, Atr, ytr, ptr, str_, Ate, seed, device, pcond, pc, log)
        S = S + s / len(seeds)
        if pcond:
            P, I = P + p / len(seeds), I + i / len(seeds)
        log(f"{model_name} pcond={pcond} seed {seed} {time.time() - t0:.0f}s")
    return dict(shared=S, person=P if pcond else None, id_logp=I if pcond else None, seconds=time.time() - t0,
                cfg=cfg, pc=pc)


# ------------------------------------------------------------------ data: PROTEUS folds
def proteus_fold(X, meta, fold):
    """fold: 'SPLIT:S1k2' | 'SPLIT:S1k3' | 'Pxx' (LOSO) -> aligned train/test and codes (pdeep.align)."""
    from track2.pdeep import align, fold_masks
    tr, te = fold_masks(meta, fold)
    itr, ite, Atr, Ate, _ = align(X, meta, tr, te)
    people = sorted(set(meta["subject"][itr].tolist()))
    ptr = np.array([people.index(s) for s in meta["subject"][itr]])
    seg = np.char.add(np.char.add(meta["subject"][itr].astype(str), "|"), meta["session"][itr].astype(str))
    str_ = np.unique(seg, return_inverse=True)[1]
    return dict(itr=itr, ite=ite, Atr=Atr, Ate=Ate, ytr=meta["y"][itr], ptr=ptr, str_=str_, people=people)


# ------------------------------------------------------------------ data: Scherer 2015 day 1 -> day 2
def scherer_load(paths, k0=2.):
    """Corpus npz (track2/pretrain_prep.py, bnci2015004) -> aligned day-1 train and day-2 test, classes 0-2
    (HAND MI, SUB, WORD). Causal EA per subject x day stream in recording order, prior = mean day-1 covariance,
    rescaled by sqrt(41 / n_measured) (pretrain_train.align_dataset). Test: every day-2 window (two 4-s windows
    per trial, +1 s and +3 s after the cue), in recording order."""
    from track2.pretrain_train import inv_sqrt_batch
    Xs, ys, subj, day, order = [], [], [], [], []
    n_real = None
    for p in paths:
        z = np.load(p)
        keep = z["y"] < 3
        Xs.append(z["X"][keep].astype(np.float32))
        ys.append(z["y"][keep].astype(int))
        st = z["stream"][keep]
        subj += [s.split("|")[0] for s in st]
        day += [int(s.split("|")[1]) for s in st]
        order.append(z["order"][keep])
        n_real = int(z["real"].sum())
    X = np.concatenate(Xs)
    y, subj, day, order = np.concatenate(ys), np.array(subj), np.array(day), np.concatenate(order)
    X -= X.mean(-1, keepdims=True)
    Cv = np.einsum("nct,ndt->ncd", X, X, dtype=np.float64) / X.shape[-1]
    prior = Cv[day == 0].mean(0)
    A = np.empty(X.shape, np.float32)
    scale = np.sqrt(X.shape[1] / n_real)
    for s in np.unique(subj):
        for d in (0, 1):
            idx = np.flatnonzero((subj == s) & (day == d))
            idx = idx[np.argsort(order[idx], kind="stable")]
            cs = np.cumsum(Cv[idx], 0)
            n = np.arange(1, len(idx) + 1)[:, None, None]
            W = inv_sqrt_batch((k0 * prior + cs) / (k0 + n)).astype(np.float32)
            A[idx] = np.einsum("ncd,ndt->nct", W, X[idx]) * scale
    people = sorted(set(subj.tolist()), key=int)
    tr, te = np.flatnonzero(day == 0), np.flatnonzero(day == 1)
    te = te[np.lexsort((order[te], subj[te].astype(int)))]
    ptr = np.array([people.index(s) for s in subj[tr]])
    return dict(Atr=A[tr], ytr=y[tr], ptr=ptr, str_=ptr.copy(), Ate=A[te], yte=y[te], pte=np.array(
        [people.index(s) for s in subj[te]]), people=people)


if __name__ == "__main__":  # CPU smoke test
    import argparse
    from track2.deep_common import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="shallow")
    ap.add_argument("--fold", default="SPLIT:S1k3")
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(4)
    X, meta, _, _ = load()
    d = proteus_fold(X, meta, a.fold)
    for pc_ in (True, False):
        r = run(a.model, d["Atr"], d["ytr"], d["ptr"], d["str_"], d["Ate"], [0], "cpu", pc_, epochs=a.epochs)
        print(pc_, r["shared"].shape, None if r["person"] is None else r["person"].shape,
              None if r["id_logp"] is None else r["id_logp"].shape, f"{r['seconds']:.0f}s")
