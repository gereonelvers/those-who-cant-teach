"""Encoders trained for WITHIN-SESSION separability (job F): episodic kernel-ridge training.

Goal: raise the true-label ceiling of the in-session heads (track2/pop_ceiling.py). The training
objective is the test-time head itself: for an episode drawn from ONE session stream, a kernel
ridge regression (linear kernel, centred and scaled as in track2/insession_stream3.py, ridge `lam`)
is fitted in closed form on the encoder features of a SUPPORT set (windows before a random cut point,
with their true labels) and must classify the QUERY windows that follow the cut; the cross-entropy of
the query predictions is back-propagated through the solve into the encoder.

Episodes come from the PROTEUS training people (three classes) and from the sessions of the
external corpus with each dataset's own classes (2-5; the objective only needs "classes inside a
session"), so the encoder for LOSO fold P never sees person P. Session-level augmentation: one
random spatial mixing, one spectral gain and one re-colouring per EPISODE (the same for its support
and query windows: a virtual new session), plus a small per-window amplitude jitter.

Encoders (cfg arch):
  "tri3"  the three streams of track2/pop_net.PopNet (osc 1152-d log-variance, sh 2280-d log-power,
          slow 640-d low-pass potentials); views osc / sh / slow
  "spd"   FFT filter bank (nine bands 4-40 Hz) -> per band a learned spatial map W_b (k x 41, for k = 41
          initialised at the inverse square root of the training mean band covariance) -> covariance
          -> shrinkage -> matrix logarithm -> upper triangle: views so (off-diagonal entries) and sd
          (diagonal entries), i.e. the tsg construction with a learned front end. steps = 0 gives the
          untrained construction as a control.
Every view passes a BatchNorm (learned per-feature scale) before the kernel; the dumped features are
its eval-mode output, mean over the three test crops (tri3) / the centre crop (spd).

run_fold(cfg, held_out, seeds, device, X, meta, corpus_root) -> dict(idx, feats {view: (seeds, n, d)
float16}, log). Modal: track2/pop_episodic_modal.py. Scoring: track2/pop_ceiling.py.
"""

import json
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from track2.pop_net import BANDS9, CROP, T_FULL, TEST_OFFSETS, PopNet, band_mask, prepare_full

TRI3_NET = dict(streams="osc+sh+slow", dc=True, joint=0.0, fusion="mean", slow_d=0, slow_jit=0, slow_pool=2)
DEFAULTS = dict(
    arch="tri3", net=TRI3_NET, steps=3000, episodes=8, n_s=(16, 96), n_q=24, lam=0.3, tau=5.0, lr=1e-3, wd=1e-2, k0=2.0,
    p_proteus=0.5, ext=True, ext_datasets=("dreyer2023", "lee2019", "physionet", "shin2017a", "shin2017b", "bnci2015004", "shin2018wg"),
    aug_spat=0.5, spat_eps=0.3, aug_spec=0.5, spec_sigma=0.3, aug_recol=0.5, amp=(0.9, 1.1), aux_ce=0.0,
    spd_k=41, spd_shrink=0.05, bands=BANDS9, calib=40,
    bn_affine=True,   # False: the per-feature scale after the BatchNorm is not learned (a learned diagonal metric on
                      # the tangent space over-fits the training people: track2/pop_metric.py)
    spd_pad=0,    # > 0: odd-reflection padding of that many samples before the FFT band-pass (no wrap-around
                  # transients at the window edges, as scipy's filtfilt); the covariance then uses the whole window
    resid=0.0,    # > 0: on PROTEUS episodes the encoder heads are trained ON TOP of the fixed tsg heads (O ridge 0.1,
                  # D ridge 0.3 x 0.3; track2/pop_metric.tsg_view): loss on s_O + 0.3 s_D + resid * sum_v s_v, so the
                  # encoder is pushed towards what the covariance view misses inside a session
    align="ea",   # "ea": causal per-session EA (the tri3 input); "fixed": one whitener for everybody (training
                  # mean covariance), so that the transform does not change inside a stream; "raw": no whitening
)


# ------------------------------------------------------------------ SPD front end
class _SymLog(torch.autograd.Function):
    """Matrix logarithm of SPD matrices on the CPU in float64 (eigh), Loewner-matrix backward."""

    @staticmethod
    def forward(ctx, M):
        w, V = torch.linalg.eigh(M)
        w = torch.clamp(w, min=1e-10)
        lw = torch.log(w)
        ctx.save_for_backward(w, V, lw)
        return (V * lw[..., None, :]) @ V.transpose(-1, -2)

    @staticmethod
    def backward(ctx, g):
        w, V, lw = ctx.saved_tensors
        dw = w[..., :, None] - w[..., None, :]
        dl = lw[..., :, None] - lw[..., None, :]
        same = dw.abs() < 1e-9 * (w.abs().max(-1, keepdim=True)[0][..., None] + 1e-12)
        inv = 1.0 / w
        Lw = torch.where(same, (inv[..., :, None] + inv[..., None, :]) / 2, dl / torch.where(same, torch.ones_like(dw), dw))
        gs = (g + g.transpose(-1, -2)) / 2
        return V @ (Lw * (V.transpose(-1, -2) @ gs @ V)) @ V.transpose(-1, -2)


def band_filter(x, fb, pad):
    """Zero-phase FFT band-pass of x (B, C, T) with the masks fb (nb, n_freq). pad = 0: circular, the
    central 440 samples are returned; pad > 0: odd-reflection padding, the whole window is returned."""
    T = x.shape[-1]
    if pad > 0:
        left = 2 * x[..., :1] - x[..., 1:pad + 1].flip(-1)
        right = 2 * x[..., -1:] - x[..., -pad - 1:-1].flip(-1)
        x = torch.cat([left, x, right], -1)
    xb = torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, None] * fb[None, :, None, :], n=x.shape[-1], dim=-1)
    return xb[..., pad:pad + T] if pad > 0 else xb[..., 20:20 + CROP]


class SPDEnc(nn.Module):
    def __init__(self, cfg, n_chans=41, sfreq=120.0, R=None):
        super().__init__()
        self.cfg = cfg
        f = np.fft.rfftfreq(T_FULL + 2 * cfg["spd_pad"], 1 / sfreq)
        self.register_buffer("fb", torch.tensor(np.stack([band_mask(f, lo, hi, "mne", 1.0, sfreq / 2) for lo, hi in cfg["bands"]]),
                                                dtype=torch.float32))
        nb, k = len(cfg["bands"]), cfg["spd_k"]
        W = torch.zeros(nb, k, n_chans)
        g = torch.Generator().manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,))))
        for b in range(nb):
            if R is not None:   # whitening by the training mean covariance of the band
                w, V = np.linalg.eigh(R[b] + 1e-6 * np.trace(R[b]) / n_chans * np.eye(n_chans))
                Wb = torch.tensor((V / np.sqrt(w)) @ V.T, dtype=torch.float32)
            else:
                Wb = torch.eye(n_chans)
            W[b] = Wb if k == n_chans else torch.linalg.qr(torch.randn(n_chans, k, generator=g))[0].T @ Wb
        self.W = nn.Parameter(W)
        iu = torch.triu_indices(k, k)
        self.register_buffer("iu", iu)
        self.register_buffer("off", iu[0] != iu[1])
        aff = cfg.get("bn_affine", True)
        self.bn = nn.ModuleDict({"so": nn.BatchNorm1d(nb * int((iu[0] != iu[1]).sum()), affine=aff), "sd": nn.BatchNorm1d(nb * k, affine=aff)})
        self.views = ["so", "sd"]

    def renorm(self):
        pass

    def features(self, x, off=None, joff=None):
        B, T = x.shape[0], x.shape[-1]
        x = x - x.mean(-1, keepdim=True)
        xb = band_filter(x, self.fb, self.cfg["spd_pad"])                                                   # (B, nb, C, T')
        y = torch.einsum("bkc,nbct->nbkt", self.W, xb)
        y = y - y.mean(-1, keepdim=True)
        C = y @ y.transpose(-1, -2) / y.shape[-1]
        k = C.shape[-1]
        mu = torch.diagonal(C, dim1=-2, dim2=-1).mean(-1)[..., None, None]
        s = self.cfg["spd_shrink"]
        C = (1 - s) * C + s * mu * torch.eye(k, device=C.device)
        L = _SymLog.apply(C.double().cpu()).to(x.device).float()                                              # (B, nb, k, k)
        v = L[..., self.iu[0], self.iu[1]]
        so = (v[..., self.off] * 2 ** 0.5).flatten(1)
        sd = v[..., ~self.off].flatten(1)
        return {"so": self.bn["so"](so), "sd": self.bn["sd"](sd)}


class Tri3Enc(nn.Module):
    def __init__(self, cfg, n_chans=41):
        super().__init__()
        self.net = PopNet(cfg["net"], n_chans, 3)
        self.views = list(self.net.feat_dims)
        self.bn = nn.ModuleDict({v: nn.BatchNorm1d(d, affine=cfg.get("bn_affine", True)) for v, d in self.net.feat_dims.items()})

    def renorm(self):
        self.net.renorm()

    def features(self, x, off=None, joff=None, raw=False):
        f = self.net.features(x, off, joff)
        out = {v: self.bn[v](f[v]) for v in self.views}
        return (out, f) if raw else out


# ------------------------------------------------------------------ episodes
def krr_scores(Zs, Ys, Zq, lam):
    """The in-session head: ridge regression in the dual on centred, scale-normalised linear kernels."""
    mu = Zs.mean(0, keepdim=True)
    Zs, Zq = Zs - mu, Zq - mu
    K = Zs @ Zs.T
    sc = torch.diagonal(K).mean().clamp_min(1e-8)
    A = torch.linalg.solve(K / sc + lam * torch.eye(len(Zs), device=Zs.device), Ys - Ys.mean(0, keepdim=True))
    return (Zq @ Zs.T / sc) @ A


def proteus_streams(meta, tr):
    from track2.deep_common import order_key, seg_session
    o, seg = order_key(meta), seg_session(meta)
    out = []
    for s in dict.fromkeys(seg[o].tolist()):
        rows = o[seg[o] == s]
        if tr[rows[0]]:
            out.append(dict(src="p", rows=rows, y=meta["y"][rows], n_cls=3))
    return out


def corpus_streams(root, datasets, min_len=40):
    """Session streams of the external corpus: rows in recording order, labels within the dataset."""
    m = np.load(f"{root}/sup1_meta.npz")
    st = np.load(f"{root}/sup1_streams.npz")
    info = json.load(open(f"{root}/sup1_info.json"))["info"]
    X = np.load(f"{root}/sup1_X.npy", mmap_mode="r")
    by_ds = {}
    for d_i, d in enumerate(info):
        if d["name"] not in datasets:
            continue
        rows_d = np.flatnonzero(m["ds"] == d_i)
        key = st["stream"][rows_d]
        lst = []
        for s in np.unique(key):
            rows = rows_d[key == s]
            rows = rows[np.argsort(st["order"][rows], kind="stable")]
            y = m["y"][rows] - d["offset"]
            if len(rows) >= min_len and len(np.unique(y)) >= 2:
                lst.append(dict(src="e", rows=rows, y=y.astype(np.int64), n_cls=d["n_cls"], ds=d["name"]))
        if lst:
            by_ds[d["name"]] = lst
    return X, by_ds


def sample_episode(st, cfg, rng):
    n = len(st["rows"])
    n_q = min(cfg["n_q"], n // 4)
    for _ in range(20):
        cut = int(rng.integers(max(12, min(cfg["n_s"][0], n // 3)), n - n_q + 1))
        n_s = min(int(rng.integers(cfg["n_s"][0], cfg["n_s"][1] + 1)), cut)
        sup = np.sort(rng.choice(cut, n_s, replace=False))
        if len(np.unique(st["y"][sup])) >= 2:
            break
    return sup, np.arange(cut, cut + n_q)


def augment_episode(x, cfg, rng, eig):
    """One virtual session: the same spectral gain, spatial mixing and re-colouring for all windows."""
    B, C, T = x.shape
    dev = x.device
    if rng.random() < cfg["aug_spec"]:
        ctrl = torch.as_tensor(rng.normal(0, cfg["spec_sigma"], (1, 1, 8)), dtype=x.dtype, device=dev)
        g = torch.exp(F.interpolate(ctrl, size=T // 2 + 1, mode="linear", align_corners=True))
        x = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * g, n=T, dim=-1)
    M = None
    if rng.random() < cfg["aug_spat"]:
        Sm = torch.as_tensor(rng.normal(0, 1, (C, C)), dtype=x.dtype, device=dev)
        M = torch.linalg.matrix_exp((Sm + Sm.T) / 2 * cfg["spat_eps"] / np.sqrt(C))
    if eig is not None and rng.random() < cfg["aug_recol"]:
        j = int(rng.integers(0, len(eig[0])))
        R = (eig[1][j] * (eig[0][j] ** (float(rng.uniform(0, 1)) / 2))[None, :]) @ eig[1][j].T
        M = R if M is None else R @ M
    if M is not None:
        x = M @ x
    lo, hi = cfg["amp"]
    return x * torch.empty(B, 1, 1, device=dev).uniform_(lo, hi)


# ------------------------------------------------------------------ training
def train_one(cfg, A, meta, tr, seed, device, corpus=None, log=print, Ztsg=None):
    cfg = {**DEFAULTS, **cfg}
    if cfg["resid"] > 0:
        from track2.pop_metric import DG
        Zt_o = torch.as_tensor(Ztsg[:, ~DG], device=device)
        Zt_d = torch.as_tensor(Ztsg[:, DG], device=device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    At = torch.as_tensor(A, device=device)
    P = proteus_streams(meta, tr)
    XC, E = corpus if (corpus is not None and cfg["ext"]) else (None, {})
    ds_names = sorted(E)
    if ds_names:
        n_d = np.array([sum(len(s["rows"]) for s in E[d]) for d in ds_names], float)
        p_ds = n_d ** 0.5 / (n_d ** 0.5).sum()
    tr_rows = np.flatnonzero(tr)
    sub = np.sort(rng.choice(tr_rows, min(1500, len(tr_rows)), replace=False))
    Xs = At[torch.as_tensor(sub, device=device)]
    Xd = Xs - Xs.mean(-1, keepdim=True)
    Cc = (Xd @ Xd.transpose(1, 2) / Xd.shape[-1]).double().cpu()
    Cc = Cc / torch.diagonal(Cc, dim1=1, dim2=2).mean(-1)[:, None, None]
    w, V = torch.linalg.eigh(Cc)
    eig = (torch.clamp(w, min=1e-3).float().to(device), V.float().to(device))
    if cfg["arch"] == "spd":
        f = np.fft.rfftfreq(T_FULL + 2 * cfg["spd_pad"], 1 / 120.0)
        fb = torch.tensor(np.stack([band_mask(f, lo, hi, "mne", 1.0, 60.0) for lo, hi in cfg["bands"]]), dtype=torch.float32, device=device)
        xb = band_filter(Xd[:600], fb, cfg["spd_pad"])
        xb = xb - xb.mean(-1, keepdim=True)
        R = (xb @ xb.transpose(-1, -2) / xb.shape[-1]).mean(0).double().cpu().numpy()
        model = SPDEnc(cfg, A.shape[1], R=R).to(device)
        del xb
    else:
        model = Tri3Enc(cfg, A.shape[1]).to(device)
    del Xs, Xd
    steps = cfg["steps"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=max(steps, 1), pct_start=0.1)
    hist, t0 = [], time.time()
    model.train()
    for step in range(max(steps, cfg["calib"] if steps == 0 else 0)):
        eps, xs = [], []
        for _ in range(cfg["episodes"]):
            st = P[int(rng.integers(len(P)))] if (not ds_names or rng.random() < cfg["p_proteus"]) else \
                (lambda L: L[int(rng.integers(len(L)))])(E[ds_names[int(rng.choice(len(ds_names), p=p_ds))]])
            sup, qry = sample_episode(st, cfg, rng)
            loc = np.concatenate([sup, qry])
            rows = st["rows"][loc]
            if st["src"] == "p":
                x = At[torch.as_tensor(rows, device=device)]
            else:
                srt = np.argsort(rows)
                x = torch.as_tensor(np.asarray(XC[rows[srt]]), device=device).float()[torch.as_tensor(np.argsort(srt), device=device)]
            xs.append(augment_episode(x, cfg, rng, eig))
            eps.append((st, len(sup), torch.as_tensor(st["y"][loc], device=device), rows))
        x = torch.cat(xs)
        B = len(x)
        off = torch.as_tensor(rng.integers(0, T_FULL - CROP + 1, size=B), device=device)
        if steps == 0:   # control: only the BatchNorm statistics are estimated
            with torch.no_grad():
                model.features(x, off)
            continue
        if cfg["arch"] == "tri3":
            feats, raw = model.features(x, off, raw=True)
        else:
            feats, raw = model.features(x, off), None
        loss, acc, pos, aux = 0.0, [], 0, 0.0
        for st, n_s, y, rows in eps:
            n = len(y)
            sl_s, sl_q = slice(pos, pos + n_s), slice(pos + n_s, pos + n)
            Y = F.one_hot(y[:n_s], st["n_cls"]).float()
            seen = Y.sum(0)[y[n_s:]] > 0   # query windows whose class is in the support
            tot = 0.0
            views = [v for v in model.views if not (v == "slow" and st["src"] == "e")]
            for v in views:
                s = krr_scores(feats[v][sl_s], Y, feats[v][sl_q], cfg["lam"])
                tot = tot + s
                loss = loss + F.cross_entropy(cfg["tau"] * s[seen], y[n_s:][seen]) / (len(views) + 1) / len(eps)
            if cfg["resid"] > 0 and st["src"] == "p":
                with torch.no_grad():
                    rt = torch.as_tensor(rows, device=device)
                    fixed = krr_scores(Zt_o[rt[:n_s]], Y, Zt_o[rt[n_s:]], 0.1) + 0.3 * krr_scores(Zt_d[rt[:n_s]], Y, Zt_d[rt[n_s:]], 0.3)
                tot = fixed + cfg["resid"] * tot
            loss = loss + F.cross_entropy(cfg["tau"] * tot[seen], y[n_s:][seen]) / (len(views) + 1) / len(eps)
            acc.append(float((tot[seen].argmax(1) == y[n_s:][seen]).float().mean()) if st["src"] == "p" else np.nan)
            if cfg["aux_ce"] > 0 and st["src"] == "p" and raw is not None:
                aux = aux + sum(F.cross_entropy(model.net.heads[v](raw[v][pos:pos + n]), y, label_smoothing=0.1) for v in model.views) / len(eps)
            pos += n
        if cfg["aux_ce"] > 0:
            loss = loss + cfg["aux_ce"] * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        model.renorm()
        hist.append((float(loss), float(np.nanmean(acc)) if not np.all(np.isnan(acc)) else np.nan))
        if (step + 1) % max(1, steps // 6) == 0:
            h = np.array(hist[-max(1, steps // 6):])
            log(f"  seed {seed} step {step + 1} loss {h[:, 0].mean():.3f} PROTEUS query acc {np.nanmean(h[:, 1]):.3f} {time.time() - t0:.0f}s")
    return model, hist


def dump_features(model, X, device, batch=128):
    """Eval-mode features of windows X (n, C, 480): mean over the three test crops (tri3) / centre crop (spd)."""
    model.eval()
    out = {}
    offs = TEST_OFFSETS if isinstance(model, Tri3Enc) else ((T_FULL - CROP) // 2,)
    with torch.inference_mode():
        for s in range(0, len(X), batch):
            xb = torch.as_tensor(X[s:s + batch], device=device)
            fs = [model.features(xb, torch.full((len(xb),), o, device=device, dtype=torch.long)) for o in offs]
            for v in fs[0]:
                out.setdefault(v, []).append((sum(f[v] for f in fs) / len(fs)).float().cpu())
    return {v: torch.cat(a).numpy() for v, a in out.items()}


def run_fold(cfg, held_out, seeds, device, X, meta, corpus_root=None, log=print):
    from track2.deep_common import train_mask
    cfg = {**DEFAULTS, **cfg}
    t0 = time.time()
    tr = train_mask(meta, held_out)
    if cfg["align"] == "raw":      # microvolt windows as they are (the tsg view's input); the spd front end
        A = np.asarray(X, np.float32)  # then whitens each band symmetrically in the channel basis
    elif cfg["align"] == "fixed":
        from track2.deep_common import covs, inv_sqrt
        Xd = X[tr] - X[tr].mean(-1, keepdims=True)
        A = np.einsum("cd,ndt->nct", inv_sqrt(covs(Xd).mean(0)).astype(np.float32), X).astype(np.float32)
        del Xd
    else:
        A, _ = prepare_full(X, meta, np.flatnonzero(tr), cfg["k0"])
    corpus = corpus_streams(corpus_root, cfg["ext_datasets"]) if (cfg["ext"] and corpus_root) else None
    if corpus is not None:
        log("external streams: " + ", ".join(f"{d} {len(v)}" for d, v in corpus[1].items()))
    feats, logs = {}, []
    Ztsg = None
    if cfg["resid"] > 0:
        from track2.pop_metric import tsg_view
        Ztsg = tsg_view(held_out, meta)
    for seed in seeds:
        model, hist = train_one(cfg, A, meta, tr, seed, device, corpus, lambda s: (log(s), logs.append(s)), Ztsg)
        f = dump_features(model, A[~tr], device)
        for v, a in f.items():
            feats.setdefault(v, []).append(a.astype(np.float16))
        del model
    log(f"fold {held_out} episodic {cfg['arch']} done in {time.time() - t0:.0f}s")
    return dict(idx=np.flatnonzero(~tr), feats={v: np.stack(a) for v, a in feats.items()}, log=logs, seconds=time.time() - t0)


if __name__ == "__main__":
    import argparse
    from track2.deep_common import ROOT, load
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--fold", default="P02")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save", default="", help="stem: writes .cache/track2/pop-feats/<stem>-<fold>.npz")
    a = ap.parse_args()
    torch.set_num_threads(6)
    X, meta, _, _ = load()
    r = run_fold(json.loads(a.cfg), a.fold, [0], a.device, X, meta, a.corpus)
    print({v: f.shape for v, f in r["feats"].items()}, round(r["seconds"]))
    if a.save:
        out = ROOT / f".cache/track2/pop-feats/{a.save}-{a.fold}.npz"
        np.savez(out, idx=r["idx"], **r["feats"])
        print("wrote", out)
