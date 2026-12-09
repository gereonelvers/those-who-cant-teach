"""gated-v34: the night encoders trained on ALL ten released people (remote side; launcher track2/v34_night_modal.py).

The recipe is the night pipeline's `y1` recipe exactly (track2/night_core.train_fold with the configuration of
pnpl-track2-night:/done/y.json = track2/night_port_cfg.json train_cfg; seeds 0, 1, 2, 3). night_core.train_fold cannot
train the fold "ALL": after training it summarises the held-out person's test streams and fails when there are none
(KeyError on the few-shot keys) before it saves anything. train_seed() below is therefore the training part of
train_fold, line for line, for the options this recipe uses (rotation 0.8 and time-stretch 0.1 per session block,
session-centred head, label smoothing 0.1, no prototype loss, no external corpora); any other option is refused.
Data preparation is night_core.prepare itself (fold "ALL": night_core.test_mask holds out nothing).

Check (launcher, job "repro"): train_seed with a held-out person must reproduce that person's fold encoders y1
(pnpl-track2-night:/runs/y1/<person>_s<seed>.pt); night_core.train_fold itself is re-run for the same person and seed
as the GPU-determinism yardstick.
"""
import time

import numpy as np

USED = {"n_shuffle", "n_runshuffle", "task", "save_net", "ext", "kinds", "nS", "lam", "steps", "aug_rot", "aug_stretch", "arch"}


def train_seed(prep, person, seed, cfg, log=print):
    """One encoder of night_core.train_fold (same random streams, same operations). Returns (state dict on the CPU,
    arrays dict: prior, emb_mean, head_w, head_b, train_s)."""
    import torch
    import torch.nn.functional as F
    import night_core as NC
    extra = set(cfg) - USED - {"eps", "S", "F1", "k", "pool", "stride", "D", "drop", "k0"}
    if extra:
        raise ValueError(f"options outside the y1 recipe: {sorted(extra)}")
    dev = "cuda"
    P, XW, prior, sessions, y_t, ce_t, sch_t = (prep[k] for k in ("P", "XW", "prior", "sessions", "y_t", "ce_t", "sch_t"))
    te = NC.test_mask(P, person)
    m = cfg.get("m", 30)
    nS = cfg.get("nS", [6, 2, 6])
    kinds = cfg.get("kinds", ["pro", "sch", "ext"])
    steps, lr, wd, tau = cfg.get("steps", 3000), cfg.get("lr", 1e-3), cfg.get("wd", 1e-2), cfg.get("tau", 15.0)
    lam = cfg.get("lam", 1.0)
    w_sch = cfg.get("w_sch", 0.5)
    if lam != 0 or prep["n_aux"]:
        raise ValueError("the y1 recipe has no prototype loss and no external corpora")
    t1 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    net = NC.build_net(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    net.train()
    for step in range(steps):
        idx, gl, yl = [], [], []
        g = 0
        for kind, n in zip(kinds, nS):
            pool = sessions[kind]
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
                while len(yy) < m:
                    b = byc[cls[0]]
                    part.append(rng.choice(b, 1))
                    yy.append(0)
                idx.append(np.concatenate(part))
                gl += [g] * m
                yl += yy
                g += 1
        idx = torch.as_tensor(np.concatenate(idx), device=dev)
        x = XW[idx].float()
        if cfg.get("aug_rot", 0):
            A = torch.randn(g, 41, 41, device=dev)
            sig = cfg["aug_rot"] * (torch.rand(g, 1, 1, device=dev) if cfg.get("aug_rot_u", 0) else 1.0)
            Q = torch.linalg.matrix_exp(sig * (A - A.transpose(1, 2)) / 41 ** 0.5)
            x = (Q[:, None] @ x.view(g, m, 41, -1)).view(len(x), 41, -1)
        if cfg.get("aug_stretch", 0):
            xs = x.view(g, m, 41, -1)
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
        e, lg = net(x)
        lp = torch.zeros((), device=dev)
        if cfg.get("center", 1):
            ec = e.view(g, m, -1)
            lg = net.head((ec - ec.mean(1, keepdim=True)).view(len(e), -1))
        ok = ce_t[idx]
        wt = torch.where(sch_t[idx], w_sch, 1.0)[ok]
        lc = (F.cross_entropy(lg[ok], y_t[idx][ok], reduction="none", label_smoothing=cfg.get("ls", 0.1)) * wt).sum() / wt.sum()
        loss = lc + lam * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps - 1:
            log(person, seed, step, f"ce {lc.item():.3f} {time.time() - t1:.0f}s")
    train_s = round(time.time() - t1)
    net.eval()
    out = {}
    with torch.inference_mode():
        Qtta = [torch.eye(41, device=dev)]                      # tta = 1: the identity only, as in train_fold
        emb = lambda x: torch.stack([net(Qj @ x)[0] for Qj in Qtta]).mean(0)
        npro = int((~te).sum())
        out["prior"] = prior.cpu().numpy()
        out["emb_mean"] = torch.cat([emb(XW[i:i + 1024].float()) for i in range(0, npro, 1024)]).mean(0).cpu().numpy()
        out["head_w"] = net.head.weight.cpu().numpy()
        out["head_b"] = net.head.bias.cpu().numpy()
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}, out, train_s
