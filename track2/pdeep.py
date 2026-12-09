"""v13 per-person deep fine-tunes: ShallowNet, FBCNet, InceptionMI and REVE-LoRA (reports/track2/personal-deep-v13.md).

One call = one (model, fold, seed group). For every seed: train the general model on the fold's training rows
(the shipped recipe of that branch), then fine-tune a copy of it on each training person's own rows and score
the fold's test rows with every per-person model, so that the router posterior can mix them at evaluation time.

Folds (fixed before any result):
  PR:Pxx       half-session proxy: train = everything except Pxx's session-1 runs 4-6 and Pxx's later sessions;
               test = Pxx's session-1 runs 4-6, a fresh causal stream from run 4 (as the classical PR heads of
               track2/rep_agree_confirm.py). Pxx's personal model sees Pxx's runs 1-3 only.
  SPLIT:S1k2   test P04/P10 sessions 2-3 (deep_common.KNOWN_SPLITS); SPLIT:S1k3 test session 3.
  Pxx          leave one person out (S3: unseen people; their 9 training people get personal models).

Input: per-channel demean, causal EA in the worker's run order with prior = mean training covariance (k0 2),
training rows and test rows aligned as separate streams. All models of a fold (general and personal) see the
same aligned windows, as in the shipped personal path.

Fine-tune recipe FT (pre-declared): all weights (REVE: LoRA + head, the trainable part of the general model),
AdamW lr = 1 x general lr, cosine over 60 epochs, batch 32, crops / amplitude x U(0.8, 1.2) / 10% channel drop,
no mixup, class-weighted, label smoothing 0.1, seed 1000 + general seed. Checkpoints:
  @30 = the shipped "fullx@30" recipe (epoch 30 of the 60-epoch cosine; primary),
  @60 = the full 60-epoch run ("stronger recipe" variant).
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from track2.deep_common import causal_ea, covs, train_mask

CNN = {"shallow": {"model": "shallow", "lr": 0.0006}, "fbcnet": {"model": "fbcnet"},
       "inceptionmi": {"model": "inceptionmi"}}
REVE = {"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30]}
FT = dict(mode="full", epochs=60, sched_epochs=60, lr_mult=1.0, batch=32, ckpts=(30, 60))


def fold_masks(meta, fold):
    sub, ses, run = meta["subject"], meta["session"].astype(int), np.asarray(meta["run"]).astype(int)
    if fold.startswith("PR:"):
        p = fold[3:]
        te = (sub == p) & (ses == 1) & (run >= 4)
        tr = (sub != p) | ((sub == p) & (ses == 1) & (run <= 3))
        return tr, te
    tr = train_mask(meta, fold)
    return tr, ~tr


def align(X, meta, tr, te, k0=2.):
    Xd = X - X.mean(-1, keepdims=True)
    C = covs(Xd)
    itr, ite = np.flatnonzero(tr), np.flatnonzero(te)
    prior = C[itr].mean(0)
    Atr = causal_ea(Xd, C, meta, itr, prior, k0=k0)
    Ate = causal_ea(Xd, C, meta, ite, prior, k0=k0)
    return itr, ite, Atr.astype(np.float32), Ate.astype(np.float32), prior


def reve_finetune(model, cfg, fcfg, Xs, ys, Xte, seed, device):
    """REVE-LoRA analogue of personal_deep.finetune: the general model's trainable part (LoRA + head)."""
    from track2.deep_reve import CROP, N200, predict
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    m = copy.deepcopy(model).to(device)
    enc_p = [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": cfg["lr"] * fcfg["lr_mult"]},
                             {"params": m.head.parameters(), "lr": cfg["lr_head"] * fcfg["lr_mult"]}],
                            weight_decay=cfg["wd"])
    E, B = fcfg["epochs"], fcfg["batch"]
    steps = fcfg.get("sched_epochs", E) * int(np.ceil(len(Xs) / B))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    cw = torch.tensor(len(ys) / (3 * np.maximum(np.bincount(ys, minlength=3), 1)), dtype=torch.float32, device=device)
    Xt = Xs.to(device)
    yt = torch.as_tensor(ys, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    ar = torch.arange(CROP, device=device)
    params = [p for p in m.parameters() if p.requires_grad]
    out = {}
    for ep in range(1, E + 1):
        m.train()
        perm = torch.as_tensor(rng.permutation(len(Xt)), device=device)
        for s in range(0, len(perm), B):
            b = perm[s:s + B]
            if len(b) < 4:
                continue
            off = torch.as_tensor(rng.integers(0, N200 - CROP + 1, size=len(b)), device=device)
            xb = torch.gather(Xt[b], 2, (off[:, None, None] + ar[None, None, :]).expand(-1, Xt.shape[1], -1))
            lo, hi = cfg["amp"]
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(lo, hi)
            if cfg["ch_drop"] > 0:
                xb = xb * (torch.rand(len(b), xb.shape[1], 1, device=device) > cfg["ch_drop"]).float()
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                                enabled=device == "cuda"):
                logits = m(xb).float()
            loss = -(F.log_softmax(logits, -1) * Y1[b] * cw).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        if ep in fcfg["ckpts"] and Xte is not None:
            out[ep] = predict(m, Xte, device)
    return m, out


def run(model, fold, seeds, X, meta, ch_names, device="cuda", fcfg=FT, people=None, keep=False, log=print):
    """-> dict(idx, people, P_gen, P_ft={ckpt: {person: probs}}) (seed means of per-seed softmax), and with
    keep=True the per-person state dicts (fold "ALL")."""
    t0 = time.time()
    if fold == "ALL":
        tr, te = np.ones(len(meta["y"]), bool), np.zeros(len(meta["y"]), bool)
    else:
        tr, te = fold_masks(meta, fold)
    itr, ite, Atr, Ate, prior = align(X, meta, tr, te)
    sub_tr, y_tr = meta["subject"][itr], meta["y"][itr]
    people = people or sorted(set(sub_tr.tolist()))
    P_gen, P_ft, states = 0., {}, {s: [] for s in people}
    if model == "reve":
        from track2.deep_reve import DEFAULTS as RD, to_reve, train_one as reve_train
        cfg = {**RD, **REVE}
        Rtr, Rte = to_reve(Atr), (to_reve(Ate) if len(ite) else None)
    else:
        from track2.deep_cnn import DEFAULTS as CD, train_one as cnn_train
        from track2.personal_deep import finetune
        cfg = {**CD, **CNN[model]}
        Xte = Ate if len(ite) else Atr[:2]
    for seed in seeds:
        if model == "reve":
            gm, out = reve_train(cfg, ch_names, Rtr, y_tr, sub_tr, Rte, seed, device, log=lambda *a: None)
            gen = out.get(cfg["epochs"])
        else:
            gm, out = cnn_train({**cfg, "ckpts": (cfg["epochs"],)}, Atr, y_tr, sub_tr, Xte, seed, device)
            gm = gm.cpu()
            gen = out[cfg["epochs"]]
        if len(ite):
            P_gen = P_gen + gen / len(seeds)
        for s in people:
            own = sub_tr == s
            if model == "reve":
                m_s, o = reve_finetune(gm, cfg, fcfg, Rtr[torch.as_tensor(own)], y_tr[own], Rte, int(seed), device)
                st = m_s.trainable_state() if keep else None
                del m_s
            else:
                m_s, o = finetune(gm, cfg, fcfg, Atr[own], y_tr[own], Xte, int(seed), device)
                st = {k: v.detach().cpu().clone() for k, v in m_s.state_dict().items()} if keep else None
            if keep:
                states[s].append(st)
            if len(ite):
                for ep, p in o.items():
                    d = P_ft.setdefault(str(ep), {})
                    d[s] = d.get(s, 0.) + p / len(seeds)
        if model == "reve":
            del gm
            torch.cuda.empty_cache() if device == "cuda" else None
        log(f"{model} {fold} seed {seed} done {time.time() - t0:.0f}s")
    return dict(idx=ite, people=people, P_gen=P_gen, P_ft=P_ft, prior=prior, cfg=cfg,
                states=states if keep else None, seconds=time.time() - t0)


if __name__ == "__main__":  # CPU smoke test: tiny epochs on a subset
    import argparse
    from track2.deep_common import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="shallow")
    ap.add_argument("--fold", default="PR:P02")
    a = ap.parse_args()
    torch.set_num_threads(4)
    X, meta, ch, _ = load()
    keep = np.isin(meta["subject"], ["P01", "P02", "P04"])
    X, meta = X[keep], {k: v[keep] for k, v in meta.items()}
    REVE = dict(REVE, epochs=1, ckpts=[1])
    CNN = {k: dict(v, epochs=1) for k, v in CNN.items()}
    r = run(a.model, a.fold, [0], X, meta, ch, device="cpu", fcfg=dict(FT, epochs=2, sched_epochs=2, ckpts=(1, 2)))
    print(len(r["idx"]), r["people"], {k: list(v) for k, v in r["P_ft"].items()},
          np.asarray(r["P_gen"]).shape, f"{r['seconds']:.0f}s")
