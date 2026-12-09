"""Per-person deep models for represented people (Track 2, package B).

Three ways to personalise the general ShallowNet / FBCNet branch, all on the causal-EA input of
deep_cnn (prior = training mean covariance, k0 2, reset per subject|session stream):

  (a) "full":  copy the general model (trained on every training window of the fold) and
               fine-tune all weights on one person's own training windows
               (AdamW, lr = ft_lr_mult x general lr, cosine, crops/amp/channel-drop, no mixup);
  (b) "head":  same, but only `final_layer` is trained; BatchNorm statistics frozen
               (per-person head on frozen general features);
  (c) upweight: train the general recipe from scratch with person s's windows repeated k times.

run_fold returns, for the fold's test rows, the general probabilities and one probability array
per (variant, checkpoint, training person), averaged over seeds. Test rows are scored by every
person's model so that the router posterior can mix them at evaluation time.

cfg["ft_variants"] = {name: fcfg} replaces the two default variants (exploratory runs).

Pre-declared operating points (fixed before results): (a) 30 epochs, lr x0.2; (b) 30 epochs,
lr x1; (c) k = 4.  Checkpoint 10 is saved as a diagnostic only.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from track2.deep_cnn import CROP, DEFAULTS, predict, prepare, train_one
from track2.deep_common import train_mask

FT_DEFAULTS = dict(
    full=dict(mode="full", epochs=30, lr_mult=0.2, batch=32, ckpts=(10, 30)),
    head=dict(mode="head", epochs=30, lr_mult=1.0, batch=32, ckpts=(10, 30)),
)


def finetune(model, gcfg, fcfg, Xs, ys, Xte, seed, device):
    """Fine-tune a copy of `model` on one person's windows; returns {ckpt: test softmax}."""
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    m = copy.deepcopy(model).to(device)
    head_only = fcfg["mode"] == "head"
    params = []
    for k, p in m.named_parameters():
        train_it = (not head_only) or k.startswith("final_layer")
        p.requires_grad_(train_it)
        if train_it:
            params.append(p)
    lr = gcfg["lr"] * fcfg["lr_mult"]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=gcfg["wd"])
    E, B = fcfg["epochs"], fcfg["batch"]
    # cosine length; "sched_epochs" > epochs stops part-way (fullx@30 = epoch 30 of a 60-epoch run)
    steps = fcfg.get("sched_epochs", E) * int(np.ceil(len(Xs) / B))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    cnt = np.bincount(ys, minlength=3).astype(float)
    cw = torch.tensor(len(ys) / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    Xt = torch.as_tensor(Xs, device=device)
    Xe = torch.as_tensor(Xte, device=device)
    yt = torch.as_tensor(ys, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - gcfg["smooth"]) + gcfg["smooth"] / 3
    T = Xs.shape[-1]
    ar = torch.arange(CROP, device=device)
    out = {}
    for ep in range(1, E + 1):
        m.train()
        if head_only:
            for mod in m.modules():
                if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        perm = torch.as_tensor(rng.permutation(len(Xt)), device=device)
        for s in range(0, len(perm), B):
            b = perm[s:s + B]
            if len(b) < 4:
                continue
            off = torch.as_tensor(rng.integers(0, T - CROP + 1, size=len(b)), device=device)
            xb = Xt[b][torch.arange(len(b), device=device)[:, None, None],
                       torch.arange(Xt.shape[1], device=device)[None, :, None],
                       (off[:, None, None] + ar[None, None, :])]
            lo, hi = gcfg["amp"]
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(lo, hi)
            if gcfg["ch_drop"] > 0:
                xb = xb * (torch.rand(len(b), xb.shape[1], 1, device=device) > gcfg["ch_drop"]).float()
            loss = -(F.log_softmax(m(xb), -1) * Y1[b] * cw).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if ep in fcfg["ckpts"]:
            out[ep] = predict(m, Xe, device)
    return m.cpu(), out


def run_fold(cfg, fold, seeds, ft=("full", "head"), device="cuda", X=None, meta=None,
             keep_models=False, log=print):
    """fold: "SPLIT:S1k2" | "SPLIT:S1k3" | person id (LOSO) | "ALL" (final weights)."""
    cfg = {**DEFAULTS, **cfg}
    variants = cfg.pop("ft_variants", None) or {v: FT_DEFAULTS[v] for v in ft}
    ft = tuple(variants)
    t0 = time.time()
    held = None if fold == "ALL" else fold
    tr = train_mask(meta, held)
    A, prior = prepare(X, meta, np.flatnonzero(tr), cfg["k0"], cfg["chz"], cfg.get("car", False),
                       cfg.get("ea_order", "run"))
    te = ~tr
    Xte = A[te] if te.any() else A[:2]
    people = sorted(set(meta["subject"][tr].tolist()))
    P_gen = 0.
    P_ft = {}
    states = {"general": [], **{f"{v}/{s}": [] for v in ft for s in people}}
    for seed in seeds:
        model, out = train_one(cfg, A[tr], meta["y"][tr], meta["subject"][tr], Xte, seed, device)
        P_gen = P_gen + out[cfg["epochs"]] / len(seeds)
        model = model.cpu()
        if keep_models:
            states["general"].append({k: v.clone() for k, v in model.state_dict().items()})
        for v in ft:
            fcfg = variants[v]
            for s in people:
                rows = tr & (meta["subject"] == s)
                m_s, o = finetune(model, cfg, fcfg, A[rows], meta["y"][rows], Xte, seed, device)
                for ep, p in o.items():
                    key = f"{v}@{ep}"
                    P_ft.setdefault(key, {}).setdefault(s, 0.)
                    P_ft[key][s] = P_ft[key][s] + p / len(seeds)
                if keep_models:
                    states[f"{v}/{s}"].append(m_s.state_dict())
        log(f"fold {fold} seed {seed} done {time.time() - t0:.0f}s")
    return dict(idx=np.flatnonzero(te), people=people, P_gen=P_gen, P_ft=P_ft, prior=prior,
                seconds=time.time() - t0, states=states if keep_models else None)


def run_upweight(cfg, fold, person, k, seeds, device="cuda", X=None, meta=None, log=print):
    """(c): general recipe with `person`'s training windows repeated k times."""
    cfg = {**DEFAULTS, **cfg}
    t0 = time.time()
    tr = train_mask(meta, fold)
    A, prior = prepare(X, meta, np.flatnonzero(tr), cfg["k0"], cfg["chz"], cfg.get("car", False),
                       cfg.get("ea_order", "run"))
    te = ~tr
    itr = np.flatnonzero(tr)
    own = itr[meta["subject"][itr] == person]
    rows = np.concatenate([itr] + [own] * (k - 1))
    P = 0.
    for seed in seeds:
        _, out = train_one({**cfg, "ckpts": (cfg["epochs"],)}, A[rows], meta["y"][rows],
                           meta["subject"][rows], A[te], seed, device)
        P = P + out[cfg["epochs"]] / len(seeds)
    log(f"upweight {fold} {person} done {time.time() - t0:.0f}s")
    return dict(idx=np.flatnonzero(te), person=person, P=P, seconds=time.time() - t0)


# (a') as shipped: the 30-epoch checkpoint of the 60-epoch, lr x1 cosine run ("fullx@30").
SHIP_FT = dict(mode="full", epochs=30, sched_epochs=60, lr_mult=1.0, batch=32, ckpts=(30,))


def finetune_final(gen_blob, person, X, meta, fcfg=SHIP_FT, device="cuda"):
    """Fine-tune every seed of a general all-10 blob (deep_cnn format) on one person's released
    windows. Input = causal per-session EA with the general blob's prior (k0 from its cfg), i.e.
    the same aligned windows the general branch sees. Returns a blob in the same format."""
    from track2.deep_cnn import make_model
    cfg = {**DEFAULTS, **gen_blob["cfg"]}
    # the shipped per-person weights (15 Oct, 20:33) were fine-tuned in the run order, whatever order
    # the general blob was trained in (reproduce.py, TASK)
    A, prior = prepare(X, meta, np.arange(len(X)), cfg["k0"], cfg["chz"], cfg.get("car", False),
                       fcfg.get("ea_order", "run"))
    assert np.allclose(prior, gen_blob["prior"], rtol=1e-6, atol=1e-6), "EA prior differs from blob"
    rows = meta["subject"] == person
    states = []
    for seed, st in zip(gen_blob["seeds"], gen_blob["states"]):
        m = make_model(cfg["model"], A.shape[1], CROP)
        m.load_state_dict(st)
        m_s, _ = finetune(m, cfg, fcfg, A[rows], meta["y"][rows], A[:2], int(seed), device)
        states.append({k: v.detach().cpu().clone() for k, v in m_s.state_dict().items()})
    return dict(cfg=gen_blob["cfg"], seeds=list(gen_blob["seeds"]), prior=gen_blob["prior"],
                people=[person], person=person, ft=dict(fcfg), n_windows=int(rows.sum()),
                sessions=sorted(set(meta["session"][rows].astype(str).tolist())), states=states)
