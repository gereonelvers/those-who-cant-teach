"""Compact CNNs for Track 2 unseen people (LOSO), with causal per-session EA.

run_fold(cfg, held_out, seeds, device) -> dict(idx=test rows, P={ckpt_epoch: (n_test, 3) softmax
mean over seeds}) using fixed, pre-declared hyperparameters (no held-out validation).
The final epoch (cfg["epochs"]) is the pre-declared estimate; intermediate checkpoints are
saved only as diagnostics.

Pipeline per window: per-channel demean -> causal EA (running mean covariance of the
window's subject|session stream in worker order, prior = training mean covariance, weight
k0) -> optional per-window channel standardisation -> CNN on a 440-sample crop (test:
mean of logits over 3 crops).

Training rows are aligned with the same causal EA over their own session streams, so
early-stream windows look the same in training and deployment.
"""

import copy
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from track2.deep_common import covs, causal_ea

CROP = 440
TEST_OFFSETS = (0, 20, 40)

DEFAULTS = dict(model="eegnet", epochs=120, lr=1e-3, wd=1e-2, batch=64, k0=2., chz=False,
                mixup=0.5, mix_alpha=0.4, ch_drop=0.1, amp=(0.8, 1.2), smooth=0.1,
                ckpts=(30, 60, 90, 120))


def make_model(name, n_chans, n_times, sfreq=120., **kw):
    """kw: extra constructor arguments (cfg["mkw"], e.g. a wider ShallowNet); none by default."""
    import braindecode.models as bm
    if name == "eegnet":
        return bm.EEGNet(n_chans=n_chans, n_outputs=3, n_times=n_times, kernel_length=60,
                         drop_prob=0.4, **kw)
    if name == "shallow":
        return bm.ShallowFBCSPNet(n_chans=n_chans, n_outputs=3, n_times=n_times,
                                  filter_time_length=13, pool_time_length=36,
                                  pool_time_stride=7, drop_prob=0.5, **kw)
    if name == "deep4":
        return bm.Deep4Net(n_chans=n_chans, n_outputs=3, n_times=n_times,
                           filter_time_length=5, filter_length_2=5, filter_length_3=5,
                           filter_length_4=5, pool_time_length=2, pool_time_stride=2,
                           drop_prob=0.5, **kw)
    if name == "atcnet":
        return bm.ATCNet(n_chans=n_chans, n_outputs=3, n_times=n_times, sfreq=sfreq,
                         input_window_seconds=n_times / sfreq,
                         conv_block_kernel_length_1=32, conv_block_pool_size_1=4,
                         conv_block_pool_size_2=4, **kw)
    if name == "conformer":
        return bm.EEGConformer(n_chans=n_chans, n_outputs=3, n_times=n_times, filter_time_length=13,
                               pool_time_length=36, pool_time_stride=7, num_layers=3, num_heads=10, **kw)
    if name == "fbcnet":
        return bm.FBCNet(n_chans=n_chans, n_outputs=3, n_times=n_times, sfreq=sfreq, **kw)
    if name == "inceptionmi":
        return bm.EEGInceptionMI(n_chans=n_chans, n_outputs=3, n_times=n_times, sfreq=sfreq,
                                 input_window_seconds=n_times / sfreq, **kw)
    if name == "tsception":
        return bm.TSception(n_chans=n_chans, n_outputs=3, n_times=n_times, sfreq=sfreq,
                            input_window_seconds=n_times / sfreq, **kw)
    if name == "ifnet":
        return bm.IFNet(n_chans=n_chans, n_outputs=3, n_times=n_times, sfreq=sfreq, **kw)
    raise ValueError(name)


def prepare(X, meta, train_rows, k0, chz, car=False, ea_order="run", ea_order_test=None):
    """(CAR,) demean, causal EA (prior from training rows) for all rows; returns float32 array.
    ea_order: stream order of the causal EA; ea_order_test (default: the same) overrides it for
    the rows outside train_rows (held-out sessions are separate streams, so the two never mix)."""
    if car:
        X = X - X.mean(1, keepdims=True)
    Xd = X - X.mean(-1, keepdims=True)
    C = covs(Xd)
    prior = C[train_rows].mean(0)
    A = causal_ea(Xd, C, meta, np.arange(len(X)), prior, k0=k0, order=ea_order)
    if ea_order_test is not None and ea_order_test != ea_order:
        te = np.setdiff1d(np.arange(len(X)), train_rows)
        if len(te):
            A[te] = causal_ea(Xd, C, meta, te, prior, k0=k0, order=ea_order_test)
    if chz:
        A = (A - A.mean(-1, keepdims=True)) / (A.std(-1, keepdims=True) + 1e-6)
    return A.astype(np.float32), prior


def predict(model, X, device, batch=256):
    model.eval()
    out = 0.
    with torch.inference_mode():
        for o in TEST_OFFSETS:
            parts = []
            for s in range(0, len(X), batch):
                xb = X[s:s + batch, :, o:o + CROP]
                parts.append(model(xb).float())
            out = out + torch.cat(parts)
    return torch.softmax(out / len(TEST_OFFSETS), -1).cpu().numpy()


def train_one(cfg, Xtr, ytr, subj_tr, Xte, seed, device, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(cfg["model"], Xtr.shape[1], CROP, **cfg.get("mkw", {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    E = cfg["epochs"]
    steps_per = int(np.ceil(len(Xtr) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=E * steps_per,
                                                pct_start=0.1)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    Xt = torch.as_tensor(Xtr, device=device)
    Xe = torch.as_tensor(Xte, device=device)
    yt = torch.as_tensor(ytr, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    subj_codes = torch.as_tensor(np.unique(subj_tr, return_inverse=True)[1], device=device)
    T = Xtr.shape[-1]
    ar = torch.arange(CROP, device=device)
    out = {}
    for ep in range(1, E + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(Xt)), device=device)
        for s in range(0, len(perm), cfg["batch"]):
            b = perm[s:s + cfg["batch"]]
            if len(b) < 4:
                continue
            off = torch.as_tensor(rng.integers(0, T - CROP + 1, size=len(b)), device=device)
            xb = Xt[b][:, :, :][torch.arange(len(b), device=device)[:, None, None],
                                torch.arange(Xt.shape[1], device=device)[None, :, None],
                                (off[:, None, None] + ar[None, None, :])]
            lo, hi = cfg["amp"]
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(lo, hi)
            if cfg["ch_drop"] > 0:
                keep = (torch.rand(len(b), xb.shape[1], 1, device=device) > cfg["ch_drop"]).float()
                xb = xb * keep
            yb = Y1[b]
            if cfg["mixup"] > 0 and rng.random() < cfg["mixup"]:
                # partner from a different person where possible
                sb = subj_codes[b]
                p2 = torch.randperm(len(b), device=device)
                same = sb == sb[p2]
                if same.any():
                    p2 = torch.where(same, torch.roll(p2, 1), p2)
                lam = float(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
                xb = lam * xb + (1 - lam) * xb[p2]
                yb = lam * yb + (1 - lam) * yb[p2]
            logits = model(xb)
            loss = -(F.log_softmax(logits, -1) * yb * cw).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if ep in cfg["ckpts"] or ep == E:
            out[ep] = predict(model, Xe, device)
            if log:
                log(f"  seed {seed} ep {ep} loss {loss.item():.3f}")
    return model, out


def run_fold(cfg, held_out, seeds, device="cpu", X=None, meta=None, log=print):
    """LOSO fold. held_out=None trains on all people (returns the models)."""
    cfg = {**DEFAULTS, **cfg}
    if X is None:
        from track2.deep_common import load
        X, meta, _, _ = load()
    t0 = time.time()
    from track2.deep_common import train_mask
    tr = train_mask(meta, held_out)
    A, prior = prepare(X, meta, np.flatnonzero(tr), cfg["k0"], cfg["chz"], cfg.get("car", False),
                       cfg.get("ea_order", "run"), cfg.get("ea_order_test"))
    te = ~tr if held_out is not None else np.zeros(len(X), bool)
    Xte = A[te] if te.any() else A[:2]
    P, models = {}, []
    for seed in seeds:
        model, out = train_one(cfg, A[tr], meta["y"][tr], meta["subject"][tr], Xte, seed, device, log)
        models.append(model.cpu())
        for ep, p in out.items():
            P[ep] = P.get(ep, 0.) + p / len(seeds)
    log(f"fold {held_out} {cfg['model']} done in {time.time() - t0:.0f}s")
    return dict(idx=np.flatnonzero(te), P=P, seconds=time.time() - t0, prior=prior,
                models=models if held_out is None else None)


if __name__ == "__main__":
    import argparse
    from track2.deep_common import load, report, fmt
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="eegnet")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--folds", default="P04")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(6)
    X, meta, _, _ = load()
    for f in a.folds.split(","):
        r = run_fold(dict(model=a.model, epochs=a.epochs, ckpts=(a.epochs,)), f, [0], a.device, X, meta)
        print(f, {e: p.shape for e, p in r["P"].items()}, r["seconds"])
