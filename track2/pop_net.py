"""Population decoder for Track 2 unseen people: a multi-stream network, late fusion.

Input: the causal per-session Euclidean alignment of track2/deep_cnn.py (prior = training mean
covariance, k0 = 2) applied to the full 4 s window (41 x 480). With cfg dc the window mean is NOT
removed first (prepare_full: W_n X_n); the power streams subtract it themselves, so they see
exactly deep_cnn.prepare()'s input, and the slow stream keeps the window's DC level.

Streams (plain torch, no braindecode), each with its own linear head:

  osc   oscillatory power, FBCNet-like. FFT filter bank on the full window (nine nominal 4 Hz
        bands 4-40 Hz with MNE's default transition bands, i.e. overlapping pass-bands, as in
        braindecode's FBCNet) -> per-band spatial convolution (m filters per band, max-norm 2) ->
        440-sample crop -> BatchNorm -> SiLU -> log-variance over `segs` segments.
  sh    ShallowNet-like: learned temporal filters (13 taps) on the crop -> spatial convolution ->
        BatchNorm -> square -> average pooling (36, stride 7) -> log -> dropout.
  slow  slow time-locked potentials, polarity kept. FFT low-pass (< slow_hi Hz; the DC bin is
        kept with cfg dc) on the full window -> decimation to sfreq / slow_step -> linear spatial
        convolution (slow_k filters) -> BatchNorm -> either (slow_d > 0) depthwise temporal
        convolution -> BatchNorm -> ELU -> average pooling, or (slow_d = 0, the final choice) only
        average pooling of the spatial-filter outputs, a low-rank bilinear model -> dropout.

Fusion (cfg fusion, stream_w): "mean" (final choice) = weighted mean of the streams' class
probabilities; "sum" = weighted sum of logits; "concat" = one head on the concatenated features.
Loss = joint * CE(fused) + aux * sum_s CE(stream s); joint = 0 (final choice) trains the streams
independently in one run, and every stream's own output is scored from the same run.

Final recipe (track2/pop_jobs.py "tri3"): streams osc+sh+slow, dc, joint 0, fusion mean with
stream_w slow 0.5, slow_d 0 / slow_jit 0 / slow_pool 2, aug_recol = aug_spat = aug_spec = 0.5,
balance person, ext shared 0.3; everything else DEFAULTS (120 epochs, AdamW 1e-3, OneCycle).

"More people" levers (all off by default; cfg keys):
  aug_recol / aug_spat / aug_spec  as in track2/tta_train.py (re-colouring with another person's
                                   covariance, near-identity spatial mixing, smooth spectral gain)
  recol_ext   share of the re-colouring covariances taken from people of the external corpus
  aug_freq    time warp about the window centre by U(1-d, 1+d) (frequency shift, latency jitter)
  slow_gain   random gain 2^U(-g, g) on the slow stream's input
  balance     "person" / "session": batches drawn with equal probability per person / session
  mix_mode    "any": mixup with a window of another person (labels mixed; deep_cnn default)
              "class": mixup with a same-class window of another person (label kept)
  ext         joint training with the external corpus on the Modal volume pnpl-track2-pretrain:
              after every PROTEUS step one external batch (one dataset, p ~ sqrt(n)) trains
              per-dataset output slices of every power stream; Scherer-2015 HAND / SUB / WORD
              windows also train the PROTEUS slice with weight ext["shared"]
  ema         exponential moving average of the weights (evaluated as "<E>ema" next to the raw net)
  centre      causal running-mean removal per stream (the classical views' recentring)
  deterministic  cuDNN deterministic algorithms, no autotuning (see reports: run-to-run differences)
  sw / poe    a teacher complementary to a covariance-based classifier (track2/pop_cov.py, LOSO folds
              only): sampling weights from its nested errors, or its log-probabilities as a logit
              offset during training (product-of-experts debiasing); sw kind "online" needs no file

run_fold(cfg, held_out, seeds, device) -> dict(idx, P={key: (n_test, 3)}), keys "<E>" (fused; per
stream the mean of logits over 3 crops, then softmax; mean over seeds), "<E>:osc", "<E>:sh",
"<E>:slow", "<E>ema", ... Fixed, pre-declared epochs; nothing is selected on the held-out person.
run_variant(...) runs all (fold, seed) trainings of a variant in a process pool on one device.
"""

import copy
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

T_FULL = 480
CROP = 440
TEST_OFFSETS = (0, 20, 40)
BANDS9 = [[4 + 4 * i, 8 + 4 * i] for i in range(9)]

DEFAULTS = dict(
    fft_pad=0,   # > 0: odd-reflection padding of that many samples on both sides before the FFT filters (osc filter
                 # bank, slow low-pass), so that the circular filtering leaves no wrap-around transients at the window edges
    streams="osc+slow", fusion="sum", aux=1.0, joint=1.0, stream_w=None,
    bands=BANDS9, band_design="mne", band_tw=1.0, m=32, segs=4, osc_drop=0.0,
    slow_hi=8.0, slow_tw=2.0, slow_step=6, slow_k=16, slow_d=2, slow_kt=9, slow_pool=4, slow_drop=0.5,
    slow_jit=12, slow_gain=0.0, slow_lin=False,
    sh_filt=40, sh_drop=0.5,
    dc=False, centre=0.0, centre_step=0.01,
    epochs=120, lr=1e-3, wd=1e-2, batch=64, k0=2.0, mixup=0.5, mix_alpha=0.4, mix_mode="any",
    ch_drop=0.1, amp=(0.8, 1.2), smooth=0.1,
    aug_recol=0.0, recol_ext=0.0, recol_ext_sets=("physionet", "wang2022"), aug_spat=0.0, spat_eps=0.3,
    aug_spec=0.0, spec_sigma=0.3, aug_freq=0.0, freq_d=0.08,
    balance="none", ema=0.0, ckpts=(), deterministic=False,
    sw=None,   # sampling weights: dict(kind="hard" | "soft" | "online", beta=...), see sample_weights()
    poe=0.0,   # > 0: training logits get the offset poe * log p_cov (covariance classifier, nested); none at test
    ext=None,  # dict(datasets=[...]|None, per=1, batch=64, w=1.0, shared=0.0, slow=False)
)
EXT_DEFAULTS = dict(datasets=None, per=1, batch=64, w=1.0, shared=0.0, slow=False)


# ------------------------------------------------------------------ model
def _rise(f, f0, tw):
    """Raised-cosine edge: 0 below f0 - tw/2, 1 above f0 + tw/2."""
    return np.sin(np.pi / 2 * np.clip((f - (f0 - tw / 2)) / tw, 0, 1)) ** 2


def band_mask(f, lo, hi, design="mne", tw=1.0, nyq=60.0):
    """Zero-phase band-pass magnitude. "mne": MNE's default FIR transition bands, the ones
    braindecode's FBCNet filter bank uses (transition min(max(0.25 f, 2), f) below `lo` and
    min(max(0.25 f, 2), nyq - f) above `hi`; a nominal 4-8 Hz band has -6 dB points 3 and 9 Hz, the
    36-40 Hz band 31.5 and 45 Hz, so neighbouring bands overlap). "sharp": edges of width `tw` at
    the nominal frequencies."""
    if design == "sharp":
        return _rise(f, lo, tw) * (1 - _rise(f, hi, tw))
    lt, ht = min(max(0.25 * lo, 2.0), lo), min(max(0.25 * hi, 2.0), nyq - hi)
    return _rise(f, lo - lt / 2, lt) * (1 - _rise(f, hi + ht / 2, ht))


class PopNet(nn.Module):
    def __init__(self, cfg, n_chans=41, n_out=3, sfreq=120.0):
        super().__init__()
        c = self.cfg = {**DEFAULTS, **cfg}
        self.streams = c["streams"].split("+")
        self.n_out = n_out
        f = np.fft.rfftfreq(T_FULL + 2 * c["fft_pad"], 1 / sfreq)
        feats = {}
        if "osc" in self.streams:
            nb, m = len(c["bands"]), c["m"]
            fb = np.stack([band_mask(f, lo, hi, c["band_design"], c["band_tw"], sfreq / 2) for lo, hi in c["bands"]])
            self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))
            self.o_spat = nn.Conv2d(nb, nb * m, (n_chans, 1), groups=nb)
            self.o_bn = nn.BatchNorm2d(nb * m)
            self.o_drop = nn.Dropout(c["osc_drop"])
            feats["osc"] = nb * m * c["segs"]
        if "slow" in self.streams:
            lp = (1 - _rise(f, c["slow_hi"], c["slow_tw"]))
            lp[0] = 1.0 if c["dc"] else 0.0
            self.register_buffer("lp", torch.tensor(lp, dtype=torch.float32))
            K, D = c["slow_k"], c["slow_d"]
            self.n_s = (T_FULL - 2 * c["slow_jit"]) // c["slow_step"]
            self.s_spat = nn.Conv1d(n_chans, K, 1, bias=False)
            self.s_bn1 = nn.BatchNorm1d(K)
            self.s_drop = nn.Dropout(c["slow_drop"])
            feats["slow"] = 0
            if D > 0:
                self.s_temp = nn.Conv1d(K, K * D, c["slow_kt"], groups=K, bias=False)
                self.s_bn2 = nn.BatchNorm1d(K * D)
                feats["slow"] += K * D * ((self.n_s - c["slow_kt"] + 1) // c["slow_pool"])
            if c["slow_lin"] or D == 0:  # linear path: pooled spatial-filter outputs (the only one if slow_d = 0)
                feats["slow"] += K * (self.n_s // c["slow_pool"])
        if "sh" in self.streams:
            nf = c["sh_filt"]
            self.h_time = nn.Conv2d(1, nf, (1, 13))
            self.h_spat = nn.Conv2d(nf, nf, (n_chans, 1), bias=False)
            self.h_bn = nn.BatchNorm2d(nf)
            self.h_drop = nn.Dropout(c["sh_drop"])
            feats["sh"] = nf * ((CROP - 13 + 1 - 36) // 7 + 1)
        self.feat_dims = feats
        if c["fusion"] == "concat":
            self.heads = nn.ModuleDict({"cat": nn.Linear(sum(feats.values()), n_out)})
        else:
            self.heads = nn.ModuleDict({s: nn.Linear(d, n_out) for s, d in feats.items()})

    def renorm(self):
        """FBCNet's max-norm constraints (spatial filters 2, osc head 0.5), applied after each step."""
        with torch.no_grad():
            if "osc" in self.streams:
                self.o_spat.weight.copy_(torch.renorm(self.o_spat.weight, 2, 0, 2.0))
                if "osc" in self.heads:
                    self.heads["osc"].weight.copy_(torch.renorm(self.heads["osc"].weight, 2, 0, 0.5))

    def features(self, x, off=None, joff=None, sgain=None):
        """x (B, C, 480) aligned windows; off (B,) crop start for osc / sh; joff (B,) first sample of
        the slow stream's decimation grid; sgain (B, 1, 1) gain on the slow input."""
        c = self.cfg
        B, C, T = x.shape
        dev = x.device
        if off is None:
            off = torch.full((B,), (T - CROP) // 2, device=dev, dtype=torch.long)
        pad = c["fft_pad"]
        if pad > 0:
            xp = torch.cat([2 * x[..., :1] - x[..., 1:pad + 1].flip(-1), x, 2 * x[..., -1:] - x[..., -pad - 1:-1].flip(-1)], -1)
            Xf = torch.fft.rfft(xp, dim=-1)
        else:
            Xf = torch.fft.rfft(x, dim=-1)
        Tp = T + 2 * pad
        out = {}
        if "osc" in self.streams:
            xb = torch.fft.irfft(Xf[:, None] * self.fb[None, :, None, :], n=Tp, dim=-1)[..., pad:pad + T]   # (B, nb, C, T)
            h = self.o_spat(xb).squeeze(2)                                               # (B, nb*m, T)
            idx = (off[:, None] + torch.arange(CROP, device=dev)[None])[:, None, :].expand(-1, h.shape[1], -1)
            h = F.silu(self.o_bn(torch.gather(h, 2, idx)[:, :, None, :])).squeeze(2)
            h = h.reshape(B, h.shape[1], c["segs"], CROP // c["segs"])
            out["osc"] = self.o_drop(torch.log(torch.clamp(h.var(-1), 1e-6, 1e6)).flatten(1))
        if "slow" in self.streams:
            xs = torch.fft.irfft(Xf * self.lp, n=Tp, dim=-1)[..., pad:pad + T]           # (B, C, T)
            if joff is None:
                joff = torch.full((B,), c["slow_jit"], device=dev, dtype=torch.long)
            idx = (joff[:, None] + c["slow_step"] * torch.arange(self.n_s, device=dev)[None])[:, None, :].expand(-1, C, -1)
            xs = torch.gather(xs, 2, idx)                                                # (B, C, n_s)
            if sgain is not None:
                xs = xs * sgain
            g = self.s_bn1(self.s_spat(xs))
            parts = []
            if c["slow_d"] > 0:
                parts.append(F.avg_pool1d(F.elu(self.s_bn2(self.s_temp(g))), c["slow_pool"]).flatten(1))
            if c["slow_lin"] or c["slow_d"] == 0:
                parts.append(F.avg_pool1d(g, c["slow_pool"]).flatten(1))
            out["slow"] = self.s_drop(torch.cat(parts, 1))
        if "sh" in self.streams:
            idx = (off[:, None] + torch.arange(CROP, device=dev)[None])[:, None, :].expand(-1, C, -1)
            x0 = x - x.mean(-1, keepdim=True) if c["dc"] else x  # power streams never see the DC level
            h = self.h_bn(self.h_spat(self.h_time(torch.gather(x0, 2, idx)[:, None])))
            h = torch.log(torch.clamp(F.avg_pool2d(h * h, (1, 36), stride=(1, 7)), min=1e-6))
            out["sh"] = self.h_drop(h.flatten(1))
        return out

    def forward(self, x, off=None, joff=None, sgain=None):
        """-> dict of logits: one per stream plus "all" (the fused output)."""
        f = self.features(x, off, joff, sgain)
        if self.cfg["fusion"] == "concat":
            return {"all": self.heads["cat"](torch.cat([f[s] for s in self.streams], 1))}
        z = {s: self.heads[s](f[s]) for s in self.streams}
        z["all"] = self.fuse(z)
        return z

    def fuse(self, z):
        """Late fusion of stream logits z[s] -> fused logits. "sum": weighted sum of logits (product
        of experts); "mean": log of the weighted mean of the streams' class probabilities."""
        w = self.cfg["stream_w"] or {}
        if self.cfg["fusion"] == "mean":
            p = sum(w.get(s, 1.0) * torch.softmax(z[s][:, :3].float(), -1) for s in self.streams)
            return torch.log(p / sum(w.get(s, 1.0) for s in self.streams))
        return sum(w.get(s, 1.0) * z[s] for s in self.streams)


def predict(model, X, device, batch=256):
    """Mean of logits over the three test crops (slow stream: fixed centre grid) -> softmax per output."""
    model.eval()
    out = {}
    with torch.inference_mode():
        for o in TEST_OFFSETS:
            for s in range(0, len(X), batch):
                xb = torch.as_tensor(X[s:s + batch], device=device)
                z = model(xb, torch.full((len(xb),), o, device=device, dtype=torch.long))
                for k, v in z.items():
                    out.setdefault(k, {}).setdefault(o, []).append(v[:, :3].float())
    zbar = {k: sum(torch.cat(v) for v in d.values()) / len(TEST_OFFSETS) for k, d in out.items()}
    if model.cfg["fusion"] == "mean":  # fuse the crop-averaged stream logits
        zbar["all"] = model.fuse({k: v for k, v in zbar.items() if k != "all"})
    return {k: torch.softmax(v, -1).cpu().numpy() for k, v in zbar.items()}


# ------------------------------------------------------------------ augmentation
def time_warp(x, s):
    """x (B, C, T); out[t] = x[c + (t - c) * s] with reflection outside the window; s (B,) numpy."""
    B, C, T = x.shape
    gx = torch.as_tensor(s, dtype=torch.float32, device=x.device)[:, None] * torch.linspace(-1, 1, T, device=x.device)[None]
    gy = torch.linspace(-1, 1, C, device=x.device)
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[None, :, None]), -1)
    return F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="reflection", align_corners=True)[:, 0]


def recolour_pools(x, b_subj, eig, subj_all, eig_ext, rng, p, p_ext):
    """tta_train.recolour with a second pool of covariances: with probability p a window is
    re-coloured by C^(g/2), g ~ U(0, 1), C the trace-normalised covariance of a random aligned
    window of another PROTEUS training person or, with probability p_ext, of an external person."""
    B = x.shape[0]
    g = torch.as_tensor(rng.uniform(0, 1, B) * (rng.random(B) < p), dtype=x.dtype, device=x.device)
    j = rng.integers(0, len(subj_all), B)
    same = subj_all[j] == b_subj
    j[same] = rng.integers(0, len(subj_all), same.sum())
    jt = torch.as_tensor(j, device=x.device)
    w, V = eig[0][jt], eig[1][jt]
    use = torch.as_tensor(rng.random(B) < p_ext, device=x.device)
    je = torch.as_tensor(rng.integers(0, len(eig_ext[0]), B), device=x.device)
    w = torch.where(use[:, None], eig_ext[0][je], w)
    V = torch.where(use[:, None, None], eig_ext[1][je], V)
    return ((V * (w ** (g[:, None] / 2))[:, None, :]) @ V.transpose(1, 2)) @ x


def augment(xb, rows_np, cfg, rng, eig, subj_np, device, eig_ext=None):
    from track2.tta_train import spec_gain, spatial_mix, recolour
    B = len(xb)
    if cfg["aug_freq"] > 0:
        d = cfg["freq_d"]
        s = np.where(rng.random(B) < cfg["aug_freq"], rng.uniform(1 - d, 1 + d, B), 1.0)
        xb = time_warp(xb, s)
    if cfg["aug_spec"] > 0:
        xb = spec_gain(xb, cfg["spec_sigma"], rng, torch.as_tensor(rng.random(B) < cfg["aug_spec"], device=device))
    if cfg["aug_spat"] > 0:
        xb = spatial_mix(xb, cfg["spat_eps"], rng, torch.as_tensor(rng.random(B) < cfg["aug_spat"], device=device))
    if eig is not None and eig_ext is not None:
        xb = recolour_pools(xb, subj_np[rows_np], eig, subj_np, eig_ext, rng, cfg["aug_recol"], cfg["recol_ext"])
    elif eig is not None:
        xb = recolour(xb, subj_np[rows_np], eig, subj_np, rng, cfg["aug_recol"])
    lo, hi = cfg["amp"]
    xb = xb * torch.empty(B, 1, 1, device=device).uniform_(lo, hi)
    if cfg["ch_drop"] > 0:
        xb = xb * (torch.rand(B, xb.shape[1], 1, device=device) > cfg["ch_drop"]).float()
    return xb


def _offsets(model, B, rng, device):
    c = model.cfg
    off = torch.as_tensor(rng.integers(0, T_FULL - CROP + 1, size=B), device=device)
    joff = torch.as_tensor(rng.integers(0, 2 * c["slow_jit"] + 1, size=B), device=device)
    sg = None
    if c["slow_gain"] > 0:
        sg = torch.as_tensor(2.0 ** rng.uniform(-c["slow_gain"], c["slow_gain"], (B, 1, 1)), dtype=torch.float32, device=device)
    return off, joff, sg


COV_PATHS = ("/data/pop_cov_nested.npz", ".cache/track2/pop-cov/cov_nested.npz")   # track2/pop_cov.py


def cov_nested(held_out, meta):
    """Nested class probabilities of the covariance classifier for the training rows of LOSO fold
    `held_out` (track2/pop_cov.py): (n_rows, 3), NaN on the held-out person's rows."""
    import os
    from track2.deep_common import PEOPLE, ROOT
    path = next(p for p in (COV_PATHS[0], str(ROOT / COV_PATHS[1])) if os.path.exists(p))
    P = np.load(path)["P_nested"][PEOPLE.index(held_out)]
    assert len(P) == len(meta["y"])
    return P


def sample_weights(cfg, held_out, meta, tr):
    """Per training row: sampling weight (cfg sw) and log p_cov (cfg poe), or None.
    sw kind "hard": 1 + beta * [the covariance classifier misclassifies the window];
       kind "soft": 1 + beta * (1 - p_cov(true class)), p_cov temperature-calibrated on the training people;
       kind "online": beta for windows of the online (feedback) runs, 1 for the acquisition runs.
    The weight multiplies the sampling probability (after the person balance)."""
    w = logq = None
    sw = cfg.get("sw")
    y = meta["y"][tr]
    if (sw and sw["kind"] in ("hard", "soft")) or cfg.get("poe", 0) > 0:
        Pc = cov_nested(held_out, meta)[tr].astype(np.float64)
        assert not np.isnan(Pc).any()
        # the logistic regression is over-confident on other people: one temperature, fitted on the
        # nested predictions and labels of the training people, makes its probabilities usable
        L = np.log(np.clip(Pc, 1e-12, 1.0))
        nll = []
        temps = np.logspace(0, 1.5, 31)
        for t in temps:
            q = L / t
            q = q - np.log(np.exp(q).sum(1, keepdims=True))
            nll.append(-q[np.arange(len(y)), y].mean())
        t = temps[int(np.argmin(nll))]
        Pc = np.exp(L / t)
        Pc = Pc / Pc.sum(1, keepdims=True)
        logq = np.log(Pc).astype(np.float32) if cfg.get("poe", 0) > 0 else None
    if sw:
        if sw["kind"] == "hard":
            w = 1.0 + sw["beta"] * (Pc.argmax(1) != y)
        elif sw["kind"] == "soft":
            w = 1.0 + sw["beta"] * (1.0 - Pc[np.arange(len(y)), y])
        elif sw["kind"] == "online":
            w = np.where(np.char.startswith(meta["task"][tr].astype(str), "Online"), float(sw["beta"]), 1.0)
        else:
            raise ValueError(sw["kind"])
        w = w.astype(np.float32)
    return w, logq


def _loss(z, yb, cw, aux, joint=1.0, sl=slice(0, 3), off=None):
    def ce(v):
        v = v[:, sl] if off is None else v[:, sl] + off
        return -(F.log_softmax(v, -1) * yb * cw).sum(-1).mean()
    if len(z) <= 2:  # one stream (or concat fusion): a single output
        return ce(z["all"])
    loss = aux * sum(ce(v) for k, v in z.items() if k != "all")
    if joint > 0:
        loss = loss + joint * ce(z["all"])
    return loss


# ------------------------------------------------------------------ training
def train_one(cfg, Xtr, ytr, subj_tr, sess_tr, Xte, seed, device, corpus=None, log=None, w_tr=None, logq_tr=None):
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ext = {**EXT_DEFAULTS, **cfg["ext"]} if cfg["ext"] else None
    S = corpus["n_out"] if ext else 0
    model = PopNet(cfg, Xtr.shape[1], 3 + S).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    E = cfg["epochs"]
    N = len(Xtr)
    steps_per = int(np.ceil(N / cfg["batch"]))
    total = E * steps_per * (1 + (ext["per"] if ext else 0))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.1)
    cw = torch.tensor(N / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    Xt = torch.as_tensor(Xtr, device=device)
    yt = torch.as_tensor(ytr, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    subj_np = np.unique(subj_tr, return_inverse=True)[1]
    subj_t = torch.as_tensor(subj_np, device=device)
    p_samp = None
    if cfg["balance"] != "none":
        g = subj_np if cfg["balance"] == "person" else np.unique(sess_tr, return_inverse=True)[1]
        p_samp = 1.0 / np.bincount(g)[g]
        p_samp = p_samp / p_samp.sum()
    if w_tr is not None:
        p_samp = (np.full(N, 1.0 / N) if p_samp is None else p_samp) * w_tr
        p_samp = p_samp / p_samp.sum()
    LQ = torch.as_tensor(logq_tr, device=device) * cfg["poe"] if (logq_tr is not None and cfg["poe"] > 0) else None
    eig = None
    if cfg["aug_recol"] > 0:
        C = torch.as_tensor(np.einsum("nct,ndt->ncd", Xtr, Xtr) / Xtr.shape[-1], dtype=torch.float64)
        C = C / (torch.diagonal(C, dim1=1, dim2=2).mean(-1)[:, None, None])
        w, V = torch.linalg.eigh(C)
        eig = (torch.clamp(w, min=1e-3).float().to(device), V.float().to(device))
    eig_ext = None
    if cfg["aug_recol"] > 0 and cfg["recol_ext"] > 0:
        # covariances of 6000 random windows of the fully measured external datasets (no
        # interpolated channels, so the covariances have full rank like PROTEUS windows)
        ok = [i for i, d in enumerate(corpus["info"]) if d["name"] in cfg["recol_ext_sets"]]
        cand = np.flatnonzero(np.isin(corpus["ds"], ok))
        rows_x = np.sort(np.random.default_rng(1000 + seed).choice(cand, min(6000, len(cand)), replace=False))
        Xx = torch.as_tensor(np.asarray(corpus["X"][rows_x]), device=device).float()
        C = (torch.einsum("nct,ndt->ncd", Xx, Xx) / Xx.shape[-1]).double().cpu()
        C = C / (torch.diagonal(C, dim1=1, dim2=2).mean(-1)[:, None, None])
        w, V = torch.linalg.eigh(C)
        eig_ext = (torch.clamp(w, min=1e-3).float().to(device), V.float().to(device))
        del Xx
    by_class = [np.flatnonzero(ytr == k) for k in range(3)]
    ema = None
    if cfg["ema"] > 0:
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
    if ext:
        info = corpus["info"]
        keep = [i for i, d in enumerate(info) if ext["datasets"] is None or d["name"] in ext["datasets"]]
        rows_e = [np.flatnonzero(corpus["ds"] == i) for i in range(len(info))]
        n_e = np.array([len(rows_e[i]) if i in keep else 0 for i in range(len(info))], float)
        p_ds = n_e ** 0.5 / (n_e ** 0.5).sum()
        cws = []
        for d_i, d in enumerate(info):
            cnt = np.bincount(corpus["y"][rows_e[d_i]] - d["offset"], minlength=d["n_cls"]).astype(float)
            cws.append(torch.tensor(cnt.sum() / (d["n_cls"] * np.maximum(cnt, 1)), dtype=torch.float32, device=device))
        bnci = next((i for i, d in enumerate(info) if d["name"] == "bnci2015004"), None)
        XC, yC, sC = corpus["X"], corpus["y_t"], corpus["subj_t"]
        ext_seen = np.zeros(len(info), np.int64)   # external batches drawn per dataset (returned as model.ext_counts)
        allowed = np.zeros(len(info), bool)
        allowed[keep] = True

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

    out, step = {}, 0
    for ep in range(1, E + 1):
        model.train()
        if p_samp is None:
            perm = rng.permutation(N)
        else:
            perm = rng.choice(N, steps_per * cfg["batch"], p=p_samp)
        for s in range(0, len(perm), cfg["batch"]):
            b_np = perm[s:s + cfg["batch"]]
            if len(b_np) < 4:
                continue
            B = len(b_np)
            if cfg["mix_mode"] == "class" and cfg["mixup"] > 0:
                # same-class partner from another person; label kept
                part = np.array([rng.choice(by_class[k]) for k in ytr[b_np]])
                for _ in range(3):
                    bad = subj_np[part] == subj_np[b_np]
                    if not bad.any():
                        break
                    part[bad] = [rng.choice(by_class[k]) for k in ytr[b_np][bad]]
                rows = np.concatenate([b_np, part])
                xa = augment(Xt[torch.as_tensor(rows, device=device)], rows, cfg, rng, eig, subj_np, device, eig_ext)
                lam = torch.as_tensor(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"], (B, 1, 1)), dtype=torch.float32, device=device)
                lam = torch.where(torch.as_tensor(rng.random((B, 1, 1)) < cfg["mixup"], device=device), lam, torch.ones_like(lam))
                xb, yb = lam * xa[:B] + (1 - lam) * xa[B:], Y1[torch.as_tensor(b_np, device=device)]
                off_b = None
            else:
                b = torch.as_tensor(b_np, device=device)
                xb = augment(Xt[b], b_np, cfg, rng, eig, subj_np, device, eig_ext)
                if LQ is None:
                    xb, (yb,) = mix(xb, [Y1[b]], subj_t[b])
                    off_b = None
                else:
                    xb, (yb, off_b) = mix(xb, [Y1[b], LQ[b]], subj_t[b])
            z = model(xb, *_offsets(model, B, rng, device))
            loss = _loss(z, yb, cw, cfg["aux"], cfg["joint"], off=off_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            model.renorm()
            for _ in range(ext["per"] if ext else 0):
                d_i = int(rng.choice(len(info), p=p_ds))
                d = info[d_i]
                be_np = np.sort(rng.choice(rows_e[d_i], ext["batch"]))
                # an excluded dataset must never contribute a window (licence: ext["datasets"])
                assert allowed[d_i] and allowed[corpus["ds"][be_np]].all(), "window of an excluded external dataset"
                ext_seen[d_i] += 1
                be = torch.as_tensor(be_np, device=device)
                yl = yC[be] - d["offset"]
                ya = F.one_hot(yl, d["n_cls"]).float() * (1 - cfg["smooth"]) + cfg["smooth"] / d["n_cls"]
                yp = F.one_hot(yl.clamp(max=2), 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
                xe = torch.as_tensor(np.asarray(XC[be_np]), device=device).float()
                lo, hi = cfg["amp"]
                xe = xe * torch.empty(len(be), 1, 1, device=device).uniform_(lo, hi)
                if cfg["ch_drop"] > 0:
                    xe = xe * (torch.rand(len(be), xe.shape[1], 1, device=device) > cfg["ch_drop"]).float()
                xe, (ya, yp) = mix(xe, [ya, yp], sC[be])
                ze = model(xe, *_offsets(model, len(be), rng, device))
                # one loss per stream (the slow stream only if ext["slow"]: most external windows
                # are not time-locked like PROTEUS windows)
                sl = slice(3 + d["offset"], 3 + d["offset"] + d["n_cls"])
                le = 0.0
                for key in [k for k in ze if k != "all" and (k != "slow" or ext["slow"])] or ["all"]:
                    le = le + -(F.log_softmax(ze[key][:, sl], -1) * ya * cws[d_i]).sum(-1).mean()
                    if ext["shared"] > 0 and d_i == bnci:
                        m = (yl < 3).float()
                        lp = -(F.log_softmax(ze[key][:, :3], -1) * yp).sum(-1)
                        le = le + ext["shared"] * (lp * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                (ext["w"] * le).backward()
                opt.step()
                sched.step()
                model.renorm()
            step += 1
            if ema is not None:
                with torch.no_grad():
                    dcy = min(cfg["ema"], (1 + step) / (10 + step))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
                    for be_, bm in zip(ema.buffers(), model.buffers()):
                        be_.copy_(bm)
        if ep in cfg["ckpts"] or ep == E:
            for k, p in predict(model, Xte, device).items():
                out[f"{ep}" if k == "all" else f"{ep}:{k}"] = p
            if ema is not None:
                for k, p in predict(ema, Xte, device).items():
                    out[f"{ep}ema" if k == "all" else f"{ep}ema:{k}"] = p
            if log:
                log(f"  seed {seed} ep {ep} loss {loss.item():.3f}")
    if ext:
        model.ext_counts = {d["name"]: int(ext_seen[i]) for i, d in enumerate(info)}
    return model, out


def prepare_full(X, meta, train_rows, k0):
    """deep_cnn.prepare without removing the window mean: W_n X_n, W_n the causal EA whitener
    (covariances from the demeaned windows, as in prepare). Subtracting each channel's mean over
    time gives prepare()'s output; the mean itself is the window's DC level (the potential over
    the 4 s window relative to the 0.1 Hz high-pass baseline), which only the slow stream uses."""
    from track2.deep_common import covs, causal_ea
    C = covs(X - X.mean(-1, keepdims=True))
    prior = C[train_rows].mean(0)
    return causal_ea(X, C, meta, np.arange(len(X)), prior, k0=k0), prior


def causal_centre(A, meta, prior, k, min_step=0.01):
    """Subtract a causal running mean window per session stream (worker order), the rule of the
    classical views (track2/proteus_stream.causal_center): m starts at `prior` (mean training
    window), m += max(1 / (k + n), min_step) * (A_n - m), output A_n - m (current window included)."""
    from track2.deep_common import order_key, seg_session
    o, seg = order_key(meta), seg_session(meta)
    out = np.empty_like(A)
    m, n, last = None, 0, None
    for j in o:
        if seg[j] != last:
            m, n, last = prior.astype(np.float64).copy(), 0, seg[j]
        n += 1
        m += max(1.0 / (k + n), min_step) * (A[j] - m)
        out[j] = A[j] - m
    return out


def _load_corpus(root, tag, device):
    import json
    m = np.load(f"{root}/{tag}_meta.npz")
    info = json.load(open(f"{root}/{tag}_info.json"))
    X = np.load(f"{root}/{tag}_X.npy", mmap_mode="r")
    # X stays on the CPU (memory-mapped, shared between worker processes); batches go to the device
    return dict(y=m["y"], ds=m["ds"], subj=m["subj"], info=info["info"], n_out=info["n_out"], X=X,
                y_t=torch.as_tensor(m["y"], device=device),
                subj_t=torch.as_tensor(m["subj"] + 10 ** 6, device=device))


def stream_features(model, X, device, batch=256):
    """Input of each stream's linear head (eval mode), averaged over the three test crops:
    {stream: (n, d) float32}. The heads are linear, so head(mean features) = the crop-mean logits."""
    model.eval()
    out = {}
    with torch.inference_mode():
        for s in range(0, len(X), batch):
            xb = torch.as_tensor(X[s:s + batch], device=device)
            f = [model.features(xb, torch.full((len(xb),), o, device=device, dtype=torch.long)) for o in TEST_OFFSETS]
            for k in f[0]:
                out.setdefault(k, []).append((sum(fo[k] for fo in f) / len(TEST_OFFSETS)).float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def _seed_worker(args):
    """One seed in its own process (several seeds share one GPU). -> dict(out, state, feats)."""
    cfg, seed, device, d, corpus_root, want = args
    if cfg.get("deterministic"):  # bit-reproducible training on one GPU type (slower convolutions)
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
    a = np.load(d)
    corpus = _load_corpus(corpus_root, "sup1", device) if (cfg.get("ext") or cfg.get("recol_ext")) else None
    model, out = train_one(cfg, a["Xtr"], a["ytr"], a["subj"], a["sess"], a["Xte"], seed, device, corpus,
                           w_tr=a["w"] if "w" in a.files else None, logq_tr=a["logq"] if "logq" in a.files else None)
    r = dict(out=out, ext_counts=getattr(model, "ext_counts", None))
    if "state" in want:
        r["state"] = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    if "feats" in want:
        r["feats"] = stream_features(model, a["Xte"], device)
    return r


def run_fold(cfg, held_out, seeds, device="cpu", X=None, meta=None, corpus_root=None, par=1, log=print,
             tmp=None, want=()):
    """One fold: held_out = a person (LOSO: all of that person's sessions are the test rows),
    "SPLIT:<name>" (deep_common.KNOWN_SPLITS), "EXCL:<P>+<P>" (those people are the test rows) or
    None (final fit on every row; no test rows).
    par > 1: seeds in parallel processes. want: "state" -> states (one numpy state dict per seed,
    in the order of `seeds`); "feats" -> feats {stream: (seeds, n_test, d) float16} (head inputs,
    crop mean) and P_seed {key: (seeds, n_test, 3)}. prior = the EA prior covariance (float64)."""
    from track2.deep_cnn import prepare
    from track2.deep_common import load, train_mask, seg_session
    cfg = {**DEFAULTS, **cfg}
    if X is None:
        X, meta, _, _ = load()
    t0 = time.time()
    if isinstance(held_out, str) and held_out.startswith("EXCL:"):  # "EXCL:P04+P09": several people held out
        tr = ~np.isin(meta["subject"], held_out[5:].split("+"))
    else:
        tr = train_mask(meta, held_out)
    if cfg["dc"]:
        A, prior = prepare_full(X, meta, np.flatnonzero(tr), cfg["k0"])
    else:
        A, prior = prepare(X, meta, np.flatnonzero(tr), cfg["k0"], False)
    if cfg["centre"] > 0:
        A = causal_centre(A, meta, A[tr].mean(0, dtype=np.float64), cfg["centre"], cfg["centre_step"])
    sess = seg_session(meta)
    Xte = A[~tr] if (~tr).any() else A[:2]
    if tmp is None:
        import os
        import tempfile
        tmp = os.path.join(tempfile.gettempdir(), f"pop_fold_{os.getpid()}.npz")
    extra = {}
    if cfg["sw"] or cfg["poe"] > 0:
        w, logq = sample_weights(cfg, held_out, meta, tr)
        extra = {k: v for k, v in (("w", w), ("logq", logq)) if v is not None}
    np.savez(tmp, Xtr=A[tr], ytr=meta["y"][tr], subj=meta["subject"][tr], sess=sess[tr], Xte=Xte, **extra)
    args = [(cfg, s, device, tmp, corpus_root, tuple(want)) for s in seeds]
    if par > 1:
        import torch.multiprocessing as mp
        with mp.get_context("spawn").Pool(min(par, len(seeds))) as pool:
            res = pool.map(_seed_worker, args)
    else:
        res = [_seed_worker(a) for a in args]
    P = {}
    if (~tr).any():
        for r in res:
            for k, p in r["out"].items():
                P[k] = P.get(k, 0.0) + p / len(seeds)
    import os
    os.remove(tmp)
    ret = dict(idx=np.flatnonzero(~tr), P=P, prior=prior, people=sorted(set(meta["subject"][tr].tolist())))
    if "state" in want:
        ret["states"] = [r["state"] for r in res]
    if "feats" in want:
        ret["feats"] = {k: np.stack([r["feats"][k] for r in res]).astype(np.float16) for k in res[0]["feats"]}
        ret["P_seed"] = {k: np.stack([r["out"][k] for r in res]).astype(np.float32) for k in res[0]["out"]}
    if res[0].get("ext_counts"):   # external batches per dataset, summed over the seeds
        ret["ext_counts"] = {k: int(sum(r["ext_counts"][k] for r in res)) for k in res[0]["ext_counts"]}
    ret["seconds"] = time.time() - t0
    log(f"fold {held_out} done in {ret['seconds']:.0f}s")
    return ret


def _fold_arrays(cfg, held_out, X, meta):
    from track2.deep_cnn import prepare
    from track2.deep_common import train_mask, seg_session
    tr = train_mask(meta, held_out)
    if cfg["dc"]:
        A, _ = prepare_full(X, meta, np.flatnonzero(tr), cfg["k0"])
    else:
        A, _ = prepare(X, meta, np.flatnonzero(tr), cfg["k0"], False)
    if cfg["centre"] > 0:
        A = causal_centre(A, meta, A[tr].mean(0, dtype=np.float64), cfg["centre"], cfg["centre_step"])
    return dict(Xtr=A[tr], ytr=meta["y"][tr], subj=meta["subject"][tr], sess=seg_session(meta)[tr], Xte=A[~tr],
                idx=np.flatnonzero(~tr))


def _prep_worker(args):
    cfg, fold, data_path, out = args
    from track2.deep_common import load
    torch.set_num_threads(1)
    X, meta, _, _ = load(data_path) if data_path else load()
    np.savez(out, **_fold_arrays(cfg, fold, X, meta))
    return fold


def _task_worker(args):
    cfg, fold, seed, device, npz, corpus_root = args
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    a = np.load(npz)
    corpus = _load_corpus(corpus_root, "sup1", device) if (cfg.get("ext") or cfg.get("recol_ext")) else None
    _, out = train_one(cfg, a["Xtr"], a["ytr"], a["subj"], a["sess"], a["Xte"], seed, device, corpus)
    return fold, seed, out, time.time() - t0


def run_variant(cfg, folds, seeds, device="cuda", data_path=None, corpus_root=None, par=10, tmp="/tmp/pop",
                on_fold=None, log=print):
    """All (fold, seed) trainings of one variant in `par` worker processes sharing one device.
    on_fold(fold, idx, P, seconds) is called as soon as every seed of a fold is finished.
    -> {fold: dict(idx, P={key: mean softmax over seeds}, seconds=summed training seconds)}."""
    import os
    import torch.multiprocessing as mp
    cfg = {**DEFAULTS, **cfg}
    os.makedirs(tmp, exist_ok=True)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(min(par, len(folds), 10)) as pool:
        pool.map(_prep_worker, [(cfg, f, data_path, f"{tmp}/{f}.npz") for f in folds])
    log(f"prepared {len(folds)} folds in {time.time() - t0:.0f}s")
    res = {f: dict(P={}, n=0, seconds=0.0) for f in folds}
    tasks = [(cfg, f, s, device, f"{tmp}/{f}.npz", corpus_root) for f in folds for s in seeds]
    with ctx.Pool(min(par, len(tasks))) as pool:
        for fold, seed, out, secs in pool.imap_unordered(_task_worker, tasks):
            r = res[fold]
            for k, p in out.items():
                r["P"][k] = r["P"].get(k, 0.0) + p / len(seeds)
            r["n"] += 1
            r["seconds"] += secs
            if r["n"] == len(seeds):
                r["idx"] = np.load(f"{tmp}/{fold}.npz")["idx"]
                log(f"fold {fold} done at {time.time() - t0:.0f}s ({r['seconds'] / len(seeds):.0f}s per seed)")
                if on_fold:
                    on_fold(fold, r["idx"], r["P"], r["seconds"])
    return res


def stream_cost(cfg, device="cpu", n_models=1, n=100):
    """Streaming inference cost per window: n_models seeds, each one forward pass on the three
    test crops of one window (batch 3), logits averaged; the causal EA update is not included
    (one 41 x 41 eigendecomposition, shared with the other deep branches)."""
    nets = [PopNet(cfg).to(device).eval() for _ in range(n_models)]
    off = torch.tensor(TEST_OFFSETS, device=device)
    x = torch.randn(1, 41, T_FULL, device=device)
    with torch.inference_mode():
        for i in range(n + 10):
            if i == 10:
                if device == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
            p = sum(torch.softmax(net(x.expand(3, -1, -1), off)["all"].mean(0), -1) for net in nets)
        p.cpu()
    return dict(ms_per_window=round((time.time() - t) / n * 1e3, 2), n_models=n_models, device=device,
                params_per_model=sum(q.numel() for q in nets[0].parameters()))


if __name__ == "__main__":
    import argparse
    import json
    from track2.deep_common import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--fold", default="P01")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--time", action="store_true", help="streaming inference cost of one model")
    ap.add_argument("--loso", help="run name: all ten folds locally -> <raw-dir>/<name>.json (as track2/pop_modal.py)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--raw-dir", default=".")
    a = ap.parse_args()
    if a.loso:
        from track2.deep_common import PEOPLE
        cfg = json.loads(a.cfg)
        seeds = [int(v) for v in a.seeds.split(",")]
        X, meta, _, _ = load()
        res, t0 = [], time.time()
        for f in PEOPLE:
            r = run_fold(cfg, f, seeds, a.device, X, meta, log=lambda m: None, par=1)
            res.append(dict(fold=f, idx=r["idx"].tolist(), P={k: v.round(5).tolist() for k, v in r["P"].items()},
                            seconds=r["seconds"]))
            print(a.loso, f, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(dict(name=a.loso, cfg=cfg, seeds=seeds, gpu="local-" + a.device, results=res,
                       gpu_seconds=time.time() - t0, est_usd=0.0, when=time.strftime("%Y-%m-%d %H:%M")),
                  open(f"{a.raw_dir}/{a.loso}.json", "w"))
        raise SystemExit
    torch.set_num_threads(6)
    cfg = {**json.loads(a.cfg), "epochs": a.epochs}
    if a.time:
        print(stream_cost(cfg, a.device, len(a.seeds.split(","))))
    else:
        X, meta, _, _ = load()
        r = run_fold(cfg, a.fold, [0], a.device, X, meta)
        from track2.deep_common import score_rows
        for k, p in r["P"].items():
            Pf = np.full((len(X), 3), 1 / 3)
            Pf[r["idx"]] = p
            print(k, p.shape, f"{score_rows(meta, Pf, r['idx'])[0]:.1f}", f"{r['seconds']:.0f}s")
