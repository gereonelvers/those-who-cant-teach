"""Fine-tuning pretrained REVE (brain-bzh/reve-base, or cfg["base"], e.g. brain-bzh/reve-large) for
Track 2 unseen people (LOSO).

Input pipeline per window: per-channel demean -> causal per-session EA (as deep_cnn) ->
linear resample 120 -> 200 Hz (480 -> 800 samples) -> per-window per-channel z-score,
clamp +-15 (organizer reve_probe normalisation) -> random 740-sample crop (= 4 REVE
patches; test: mean over offsets 0/30/60).

Head: per-channel mean over patches (B, C, 512) -> LayerNorm -> Linear 512->16 per channel
-> flatten (C*16) -> dropout -> Linear -> 3. Keeps the spatial layout with few weights.

Fine-tuning modes (cfg["mode"]):
  "head"     encoder frozen (sanity: should be near the frozen-probe 43-51)
  "lastK"    unfreeze the last K transformer blocks (e.g. "last4")
  "lora"     rank-r LoRA on to_qkv/to_out/FF linears of all blocks (deltas only to ship)
Fixed epochs, no held-out validation.
"""

import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from track2.deep_cnn import prepare

SF_IN, SF_REVE = 120., 200
N200 = 800
CROP = 740
TEST_OFFSETS = (0, 30, 60)

# Pinned snapshots of the pretrained weights (the same as track2/reproduce.py HF_PINS / REVEL_REV; `reproduce data`
# downloads exactly these). The model is loaded AT this revision, so a cache that holds only the pinned snapshot works
# offline and a moved "main" on the hub cannot change the weights.
HF_REVISIONS = {"brain-bzh/reve-base": "dc2a075c287bb2f6c04ee5875bd79535a0f7dba6",
                "brain-bzh/reve-large": "317531c7b8e6d9777191598de8a8b816764dca07"}

DEFAULTS = dict(mode="lora", rank=8, alpha=16, epochs=20, lr=3e-4, lr_head=1e-3, wd=0.05,
                batch=32, k0=2., mixup=0.5, mix_alpha=0.4, ch_drop=0.1, amp=(0.8, 1.2),
                smooth=0.1, ckpts=(10, 20), proj=16, drop=0.3, return_state=False, base="brain-bzh/reve-base")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.s = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.s


class ReveClf(nn.Module):
    def __init__(self, ch_names, cfg):
        super().__init__()
        from braindecode.models import REVE
        base = cfg.get("base", "brain-bzh/reve-base")
        self.enc = REVE.from_pretrained(base, revision=HF_REVISIONS.get(base), n_outputs=1, n_chans=len(ch_names),
                                        n_times=N200, sfreq=SF_REVE, chs_info=None)
        self.enc.default_pos = self.enc.get_positions(ch_names)
        self.enc.final_layer = nn.Identity()
        self.enc.requires_grad_(False)
        layers = self.enc.transformer.layers
        mode = cfg["mode"]
        if mode.startswith("last"):
            for blk in layers[-int(mode[4:]):]:
                blk.requires_grad_(True)
        elif mode == "lora":
            for attn, ff in layers:
                attn.to_qkv = LoRALinear(attn.to_qkv, cfg["rank"], cfg["alpha"])
                attn.to_out = LoRALinear(attn.to_out, cfg["rank"], cfg["alpha"])
                ff.net[1] = LoRALinear(ff.net[1], cfg["rank"], cfg["alpha"])
                ff.net[3] = LoRALinear(ff.net[3], cfg["rank"], cfg["alpha"])
        C, E = len(ch_names), self.enc.embed_dim
        self.head = nn.Sequential(nn.LayerNorm(E), nn.Linear(E, cfg["proj"]), nn.GELU(),
                                  nn.Flatten(), nn.Dropout(cfg["drop"]),
                                  nn.Linear(C * cfg["proj"], 3))

    def forward(self, x):
        f = self.enc(x, return_features=True)["features"]  # (B, C, P, E)
        return self.head(f.mean(2))

    def trainable_state(self):
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}


def to_reve(A):
    """(n, C, 480) aligned windows -> (n, C, 800) resampled, z-scored, clamped."""
    X = torch.as_tensor(A)
    X = F.interpolate(X, size=N200, mode="linear", align_corners=False)
    X = (X - X.mean(-1, keepdim=True)) / X.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return X.clamp(-15, 15).float()


def predict(model, X, device, batch=128, offsets=TEST_OFFSETS):
    model.eval()
    out = 0.
    with torch.inference_mode(), torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                                dtype=torch.bfloat16, enabled=device == "cuda"):
        for o in offsets:
            parts = [model(X[s:s + batch, :, o:o + CROP].to(device)).float()
                     for s in range(0, len(X), batch)]
            out = out + torch.cat(parts)
    return torch.softmax(out / len(offsets), -1).cpu().numpy()


def train_one(cfg, ch, Xtr, ytr, subj_tr, Xte, seed, device, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ReveClf(ch, cfg).to(device)
    enc_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": cfg["lr"]},
                             {"params": model.head.parameters(), "lr": cfg["lr_head"]}],
                            weight_decay=cfg["wd"])
    E, bs = cfg["epochs"], cfg["batch"]
    steps = E * int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg["lr"], cfg["lr_head"]],
                                                total_steps=steps, pct_start=0.1)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    Xt = Xtr.to(device)
    yt = torch.as_tensor(ytr, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    subj = torch.as_tensor(np.unique(subj_tr, return_inverse=True)[1], device=device)
    ar = torch.arange(CROP, device=device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  trainable params {n_tr}")
    out = {}
    t0 = time.time()
    for ep in range(1, E + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(Xt)), device=device)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            if len(b) < 4:
                continue
            off = torch.as_tensor(rng.integers(0, N200 - CROP + 1, size=len(b)), device=device)
            xb = torch.gather(Xt[b], 2, (off[:, None, None] + ar[None, None, :]).expand(-1, Xt.shape[1], -1))
            lo, hi = cfg["amp"]
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(lo, hi)
            if cfg["ch_drop"] > 0:
                xb = xb * (torch.rand(len(b), xb.shape[1], 1, device=device) > cfg["ch_drop"]).float()
            yb = Y1[b]
            if cfg["mixup"] > 0 and rng.random() < cfg["mixup"]:
                sb = subj[b]
                p2 = torch.randperm(len(b), device=device)
                same = sb == sb[p2]
                if same.any():
                    p2 = torch.where(same, torch.roll(p2, 1), p2)
                lam = float(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
                xb = lam * xb + (1 - lam) * xb[p2]
                yb = lam * yb + (1 - lam) * yb[p2]
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(xb).float()
            loss = -(F.log_softmax(logits, -1) * yb * cw).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
        log(f"  seed {seed} ep {ep} loss {loss.item():.3f} {time.time() - t0:.0f}s")
        if (ep in cfg["ckpts"] or ep == E) and Xte is not None:
            out[ep] = predict(model, Xte, device)
            if cfg.get("crop1"):  # diagnostic: single centre crop (offset 30)
                out[f"{ep}c1"] = predict(model, Xte, device, offsets=(30,))
    return model, out


def run_fold(cfg, held_out, seeds, device, X, meta, ch_names, log=print):
    cfg = {**DEFAULTS, **cfg}
    t0 = time.time()
    from track2.deep_common import train_mask
    tr = train_mask(meta, held_out)
    A, prior = prepare(X, meta, np.flatnonzero(tr), cfg["k0"], False, cfg.get("car", False),
                       cfg.get("ea_order", "run"), cfg.get("ea_order_test"))
    R = to_reve(A)
    te = ~tr
    Xte = R[te] if te.any() else None
    P, state = {}, None
    for seed in seeds:
        model, out = train_one(cfg, ch_names, R[tr], meta["y"][tr], meta["subject"][tr], Xte, seed, device, log)
        for ep, p in out.items():
            P[ep] = P.get(ep, 0.) + p / len(seeds)
        if cfg["return_state"]:
            state = (state or []) + [model.trainable_state()]
    log(f"fold {held_out} reve-{cfg['mode']} done in {time.time() - t0:.0f}s")
    return dict(idx=np.flatnonzero(te), P=P, seconds=time.time() - t0, prior=prior, state=state)


if __name__ == "__main__":
    import argparse
    from track2.deep_common import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="lora")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    torch.set_num_threads(6)
    X, meta, ch, _ = load()
    sel = np.r_[np.flatnonzero(meta["subject"] == "P01")[:a.n], np.flatnonzero(meta["subject"] == "P02")[:a.n]]
    meta_s = {k: v[sel] for k, v in meta.items()}
    r = run_fold(dict(mode=a.mode, epochs=1, ckpts=(1,), batch=8), "P02", [0], "cpu", X[sel], meta_s, ch)
    print({k: v.shape for k, v in r["P"].items()}, r["seconds"])
