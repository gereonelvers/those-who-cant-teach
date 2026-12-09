"""Track 2 test-time adaptation / subject-invariant training for ShallowNet and FBCNet (LOSO).

Same recipe as track2/deep_cnn.py (causal per-session EA, 440-sample crops, amplitude scaling,
channel dropout, mixup across people, class-weighted label-smoothed loss, OneCycle, 120 epochs),
plus options (all off by default, so the default reproduces deep_cnn):

  bn_groups  G > 1: domain-specific BatchNorm in training. Each batch is G blocks of batch/G
             windows from one subject|session stream; the BN layer normalises each block with its
             own statistics. Running stats then estimate the average per-session statistics, the
             prior for causal per-stream BN at test time.
  fc_group   True: a feature-centring layer before the classifier (ShallowNet: log-power map,
             FBCNet: log-variance vector) subtracts each block's mean feature in training; at test
             it subtracts the causal running mean of the stream (prior weight k).
  dann       lambda > 0: gradient-reversal subject classifier on the pre-classifier features.
  centre     weight > 0: class-conditional centre alignment across people (pulls each person's
             class mean towards the batch class mean).
  aug_freq   p: time rescaling by U(1-d, 1+d) (frequency shift), d = freq_d.
  aug_spec   p: random smooth spectral gain (sigma spec_sigma in log units), same over channels.
  aug_spat   p: random near-identity spatial mixing expm(eps * S), S symmetric Gaussian.
  aug_recol  p: re-colouring with another person's aligned window covariance C^(g/2), g~U(0,1).

Model surgery: braindecode's BatchNorm2d is replaced by StreamNorm (same state-dict keys) and a
FeatCentre module is inserted in front of the classifier (identity unless used). Both have a
causal stream mode used by track2/tta_eval.py and the deployable track2/tta_branch.py.
"""

import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from track2.deep_cnn import make_model, prepare, CROP, TEST_OFFSETS, DEFAULTS as BASE_DEFAULTS
from track2.deep_common import train_mask, seg_session

DEFAULTS = dict(BASE_DEFAULTS, model="shallow", lr=6e-4, ckpts=(), bn_groups=1, fc_group=False,
                dann=0., dann_hidden=64, centre=0., aug_freq=0., freq_d=0.08, aug_spec=0.,
                spec_sigma=0.3, aug_spat=0., spat_eps=0.3, aug_recol=0.)
LR = {"shallow": 6e-4, "fbcnet": 1e-3, "tsmnet": 1e-3}


# ---------------------------------------------------------------- stream-aware normalisation
class StreamNorm(nn.Module):
    """BatchNorm2d replacement with the same parameters/buffers.

    train, groups>1 : per-block batch statistics (domain-specific BN)
    train           : ordinary batch statistics
    eval, k is None : running statistics (ordinary eval)
    eval, k = float : causal stream statistics. The input batch must be K crops x N consecutive
                      windows of ONE stream (crop-major). Window n is normalised with
                      mean = (k*m0 + sum_{j<=n} m_j)/(k + cnt), second moment likewise, where m_j
                      are per-window moments (over crops and time) and (m0, q0) the prior.
                      State (s1, s2, cnt) carries over between calls until reset_stream().
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        self.eps, self.momentum = eps, momentum
        self.groups, self.k, self.n_crops = 1, None, 1
        self.prior_m, self.prior_q = None, None   # optional recalibrated prior moments
        self.fixed, self.sel, self.last = None, None, None
        self.reset_stream()

    def reset_stream(self):
        self.s1, self.s2, self.cnt = 0., 0., 0.

    def _b(self, x, v):
        return v.view(1, -1, *([1] * (x.dim() - 2)))

    def forward(self, x):
        C = x.shape[1]
        if self.training:
            G = self.groups or 1
            if G <= 1:
                return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                    True, self.momentum, self.eps)
            xs = x.reshape(G, -1, *x.shape[1:])
            dims = (1,) + tuple(range(3, xs.dim()))
            mu = xs.mean(dims, keepdim=True)
            var = xs.var(dims, keepdim=True, unbiased=False)
            y = ((xs - mu) / torch.sqrt(var + self.eps)).reshape(x.shape)
            with torch.no_grad():
                n = xs[0].numel() / C
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mu.reshape(G, C).mean(0))
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var.reshape(G, C).mean(0) * n / (n - 1))
                self.num_batches_tracked += 1
            return y * self._b(x, self.weight) + self._b(x, self.bias)
        if self.fixed is not None:  # (mu, var) per window of the stream, rows chosen by self.sel
            K = self.n_crops
            N = x.shape[0] // K
            xs = x.reshape(K, N, C, -1)
            mu, var = self.fixed[0][self.sel], self.fixed[1][self.sel]
            y = (xs - mu[None, :, :, None]) / torch.sqrt(var[None, :, :, None] + self.eps)
            y = y * self.weight[None, None, :, None] + self.bias[None, None, :, None]
            return y.reshape(x.shape)
        if self.k is None:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                False, 0., self.eps)
        K = self.n_crops
        N = x.shape[0] // K
        xs = x.reshape(K, N, C, -1)
        m = xs.mean((0, 3))
        q = (xs * xs).mean((0, 3))
        m0 = self.running_mean if self.prior_m is None else self.prior_m
        q0 = self.running_var + self.running_mean ** 2 if self.prior_q is None else self.prior_q
        c1 = self.s1 + torch.cumsum(m, 0)
        c2 = self.s2 + torch.cumsum(q, 0)
        cnt = self.cnt + torch.arange(1, N + 1, device=x.device, dtype=x.dtype)[:, None]
        mu = (self.k * m0 + c1) / (self.k + cnt)
        var = torch.clamp((self.k * q0 + c2) / (self.k + cnt) - mu ** 2, min=0.)
        self.s1, self.s2, self.cnt = c1[-1].detach(), c2[-1].detach(), self.cnt + N
        self.last = (mu.detach(), var.detach())
        y = (xs - mu[None, :, :, None]) / torch.sqrt(var[None, :, :, None] + self.eps)
        y = y * self.weight[None, None, :, None] + self.bias[None, None, :, None]
        return y.reshape(x.shape)


class FeatCentre(nn.Module):
    """Feature centring in front of the classifier.

    mode "group" (trained with fc_group): train -> subtract each block's mean feature;
        eval k None -> subtract the running mean; eval stream -> subtract the causal stream mean
        (k*prior + sum_{j<=n} f_j)/(k + n).
    mode "off": train/eval k None -> identity; eval stream -> f - stream mean + prior
        (test-time-only re-centring of a model trained without it).
    The prior is running_mean unless `prior` is set (recalibrated on training streams).
    """

    def __init__(self, shape, momentum=0.1, mode="off"):
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(shape))
        self.momentum, self.mode = momentum, mode
        self.groups, self.k, self.n_crops, self.prior, self.frozen = 1, None, 1, None, False
        self.reset_stream()

    def reset_stream(self):
        self.s, self.cnt = 0., 0.

    def forward(self, x):
        if self.training:
            G = self.groups or 1
            if self.mode == "group" and G > 1:
                xs = x.reshape(G, -1, *x.shape[1:])
                gm = xs.mean(1, keepdim=True)
                with torch.no_grad():
                    self.running_mean.mul_(1 - self.momentum).add_(self.momentum * gm.mean((0, 1)))
                return (xs - gm).reshape(x.shape)
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * x.mean(0))
            return x
        p = self.running_mean if self.prior is None else self.prior
        if self.k is None:
            return x - p if self.mode == "group" else x
        if self.frozen:
            mu = (self.k * p + self.s) / (self.k + self.cnt)
            return x - mu + (p if self.mode != "group" else 0.)
        K = self.n_crops
        N = x.shape[0] // K
        xs = x.reshape(K, N, *x.shape[1:])
        c = self.s + torch.cumsum(xs.mean(0), 0)
        cnt = (self.cnt + torch.arange(1, N + 1, device=x.device, dtype=x.dtype)).view(N, *([1] * (x.dim() - 1)))
        mu = (self.k * p + c) / (self.k + cnt)
        self.s, self.cnt = c[-1].detach(), self.cnt + N
        y = xs - mu[None]
        if self.mode != "group":
            y = y + p
        return y.reshape(x.shape)


_FUNS = {  # name -> (f, f')
    "log": (lambda w: torch.log(torch.clamp(w, min=1e-10)), lambda w: 1. / torch.clamp(w, min=1e-10)),
    "isqrt_exp": (lambda w: torch.exp(-w / 2), lambda w: -0.5 * torch.exp(-w / 2)),
    "reeig": (lambda w: torch.clamp(w, min=1e-4), lambda w: (w > 1e-4).to(w.dtype)),
}


class _SymFn(torch.autograd.Function):
    """Spectral function of a symmetric matrix with the Loewner-matrix backward (stable for
    repeated eigenvalues, as in TSMNet/SPDNet)."""

    @staticmethod
    def forward(ctx, M, name):
        f, df = _FUNS[name]
        w, V = torch.linalg.eigh(M)
        fw = f(w)
        ctx.save_for_backward(w, V, fw)
        ctx.name = name
        return (V * fw[..., None, :]) @ V.transpose(-1, -2)

    @staticmethod
    def backward(ctx, g):
        w, V, fw = ctx.saved_tensors
        df = _FUNS[ctx.name][1]
        dw = w[..., :, None] - w[..., None, :]
        dfw = fw[..., :, None] - fw[..., None, :]
        same = dw.abs() < 1e-8 * (w.abs().max(-1, keepdim=True)[0][..., None] + 1e-12)
        dfd = df(w)
        Lw = torch.where(same, (dfd[..., :, None] + dfd[..., None, :]) / 2, dfw / torch.where(same, torch.ones_like(dw), dw))
        gs = (g + g.transpose(-1, -2)) / 2
        return V @ (Lw * (V.transpose(-1, -2) @ gs @ V)) @ V.transpose(-1, -2), None


def sym_fn(M, name):
    return _SymFn.apply(M, name)


class SPDNorm(nn.Module):
    """TSMNet-style domain-specific SPD batch norm (Kobler et al. 2022), log-Euclidean means and
    scalar dispersion. Input SPD (B, d, d) float64; output logm of the whitened, re-scaled matrix
    (i.e. BN followed by LogEig). Modes as StreamNorm: train groups>1 -> per-block mean/dispersion;
    eval k None -> running (average per-session) statistics; eval k -> causal per-stream mean
    M_n = (k*M0 + sum_{j<=n} logm X_j)/(k+n) and dispersion likewise (K crops x N windows)."""

    def __init__(self, d, momentum=0.1, eps=1e-5):
        super().__init__()
        self.register_buffer("running_logmean", torch.zeros(d, d, dtype=torch.float64))
        self.register_buffer("running_var", torch.ones((), dtype=torch.float64))
        self.std = nn.Parameter(torch.ones((), dtype=torch.float64))
        self.momentum, self.eps = momentum, eps
        self.groups, self.k, self.n_crops = 1, None, 1
        self.reset_stream()

    def reset_stream(self):
        self.s1, self.s2, self.cnt = 0., 0., 0.

    def _white(self, X, M):
        Gi = sym_fn(M, "isqrt_exp")
        return sym_fn(Gi @ X @ Gi.transpose(-1, -2), "log")

    def forward(self, X):
        d = X.shape[-1]
        if self.training:
            G = max(self.groups or 1, 1)
            L = sym_fn(X, "log").reshape(G, -1, d, d)
            M = L.mean(1)                                                   # (G, d, d)
            Lw = self._white(X.reshape(G, -1, d, d), M[:, None])
            var = (Lw ** 2).sum((-1, -2)).mean(1)                           # (G,)
            with torch.no_grad():
                self.running_logmean.mul_(1 - self.momentum).add_(self.momentum * M.mean(0))
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var.mean())
            return (Lw * (self.std / torch.sqrt(var + self.eps))[:, None, None, None]).reshape(X.shape)
        if self.k is None:
            Lw = self._white(X, self.running_logmean)
            return Lw * self.std / torch.sqrt(self.running_var + self.eps)
        K = self.n_crops
        N = X.shape[0] // K
        Xs = X.reshape(K, N, d, d)
        l = sym_fn(Xs, "log").mean(0)
        c1 = self.s1 + torch.cumsum(l, 0)
        cnt = self.cnt + torch.arange(1, N + 1, device=X.device, dtype=X.dtype)
        M = (self.k * self.running_logmean + c1) / (self.k + cnt)[:, None, None]
        Lw = self._white(Xs, M[None])
        dd = (Lw ** 2).sum((-1, -2)).mean(0)
        c2 = self.s2 + torch.cumsum(dd, 0)
        var = (self.k * self.running_var + c2) / (self.k + cnt)
        self.s1, self.s2, self.cnt = c1[-1].detach(), c2[-1].detach(), self.cnt + N
        return (Lw * (self.std / torch.sqrt(var + self.eps))[None, :, None, None]).reshape(X.shape)


class TSMNet(nn.Module):
    """Tensor-CNN + SPD network with domain-specific SPD batch norm (Kobler et al., NeurIPS 2022):
    temporal conv (4 filters, 25 taps, reflect 'same') -> spatial conv to 40 -> covariance ->
    BiMap 40->20 (orthogonal) -> ReEig -> SPDNorm (+LogEig) -> upper triangle (210) -> linear."""

    def __init__(self, n_chans=41, n_out=3, tf=4, sf=40, sub=20, ktime=25):
        super().__init__()
        self.temporal = nn.Conv2d(1, tf, (1, ktime), padding="same", padding_mode="reflect")
        self.spatial = nn.Conv2d(tf, sf, (n_chans, 1))
        self.bimap_raw = nn.Parameter(torch.linalg.qr(torch.randn(sf, sub))[0])  # orthonormalised by QR
        self.spdbn = SPDNorm(sub)
        iu = torch.triu_indices(sub, sub)
        self.register_buffer("iu", iu)
        self.register_buffer("tw", torch.where(iu[0] == iu[1], 1., np.sqrt(2.)).double())
        self.feat = nn.Sequential(nn.Identity(), FeatCentre((len(iu[0]),)))
        self.head = nn.Linear(len(iu[0]), n_out)
        # covariance scale, fixed from the first training batch (data-dependent init) so that the
        # BiMap output sits well above the ReEig threshold
        self.register_buffer("cscale", torch.zeros((), dtype=torch.float64))

    def forward(self, x):
        h = self.spatial(self.temporal(x[:, None])).flatten(2)             # (B, 40, T)
        h = (h - h.mean(-1, keepdim=True)).double()
        C = h @ h.transpose(1, 2) / (h.shape[-1] - 1)
        if self.training and self.cscale == 0:
            self.cscale.fill_(1. / float(torch.diagonal(C.detach(), dim1=1, dim2=2).mean()))
        C = C * self.cscale
        W = torch.linalg.qr(self.bimap_raw.double())[0].T                  # (20, 40), orthonormal rows
        Y = W @ C @ W.T
        Y = sym_fn(Y, "reeig")
        L = self.spdbn(Y)
        f = (L[:, self.iu[0], self.iu[1]] * self.tw).float()
        return self.head(self.feat(f))


def build(cfg, n_chans=41):
    """braindecode model with StreamNorm in place of its BatchNorm and a FeatCentre before the head."""
    if cfg["model"] == "tsmnet":
        m = TSMNet(n_chans)
        if cfg.get("fc_group"):
            m.feat[1].mode = "group"
        return m
    m = make_model(cfg["model"], n_chans, CROP)
    if cfg["model"] == "shallow":
        bn = m.bnorm
        m.bnorm = StreamNorm(bn.num_features, bn.eps, bn.momentum)
        feat_parent, feat_name = m, "pool_nonlin_exp"
    elif cfg["model"] == "fbcnet":
        bn = m.spatial_conv[1]
        m.spatial_conv[1] = StreamNorm(bn.num_features, bn.eps, bn.momentum)
        feat_parent, feat_name = m, "flatten_layer"
    else:
        raise ValueError(cfg["model"])
    shape = {}
    h = getattr(feat_parent, feat_name).register_forward_hook(lambda mod, i, o: shape.update(s=o.shape[1:]))
    m.eval()
    with torch.no_grad():
        m(torch.zeros(2, n_chans, CROP))
    h.remove()
    fc = FeatCentre(tuple(shape["s"]), mode="group" if cfg.get("fc_group") else "off")
    setattr(feat_parent, feat_name, nn.Sequential(getattr(feat_parent, feat_name), fc))
    return m


def norm_modules(m):
    return [x for x in m.modules() if isinstance(x, (StreamNorm, FeatCentre, SPDNorm))]


def set_mode(m, k_bn=None, k_fc=None, n_crops=1, groups=1):
    for x in m.modules():
        if isinstance(x, (StreamNorm, SPDNorm)):
            x.k, x.n_crops, x.groups = k_bn, n_crops, groups
            x.reset_stream()
        elif isinstance(x, FeatCentre):
            x.k, x.n_crops, x.groups = k_fc, n_crops, groups
            x.reset_stream()


def reset_streams(m):
    for x in norm_modules(m):
        x.reset_stream()


def feat_module(m):
    return next(x for x in m.modules() if isinstance(x, FeatCentre))


# ---------------------------------------------------------------- augmentation
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def crop_batch(Xt, b, rng, cfg, device):
    """Random 440-sample crops; with prob aug_freq a time-rescaled crop (frequency shift)."""
    B, C, T = len(b), Xt.shape[1], Xt.shape[2]
    xs = Xt[b]
    if cfg["aug_freq"] > 0:
        d = cfg["freq_d"]
        s = np.where(rng.random(B) < cfg["aug_freq"], rng.uniform(1 - d, 1 + d, B), 1.)
        L = np.minimum(np.round(CROP * s).astype(int), T)
        off = (rng.random(B) * (T - L + 1)).astype(int)
        # sample positions off + linspace(0, L-1, CROP) via grid_sample over (B, 1, C, T)
        pos = off[:, None] + np.linspace(0, 1, CROP)[None] * (L[:, None] - 1)
        gx = torch.as_tensor(2 * pos / (T - 1) - 1, dtype=torch.float32, device=device)
        gy = torch.linspace(-1, 1, C, device=device)
        grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[None, :, None]), -1)
        return F.grid_sample(xs[:, None], grid, mode="bilinear", align_corners=True)[:, 0]
    off = torch.as_tensor(rng.integers(0, T - CROP + 1, size=B), device=device)
    ar = torch.arange(CROP, device=device)
    return xs[torch.arange(B, device=device)[:, None, None], torch.arange(C, device=device)[None, :, None],
              (off[:, None, None] + ar[None, None, :])]


def spec_gain(x, sigma, rng, mask):
    B, C, T = x.shape
    nf = T // 2 + 1
    ctrl = torch.as_tensor(rng.normal(0, sigma, (B, 1, 8)), dtype=x.dtype, device=x.device)
    g = torch.exp(F.interpolate(ctrl, size=nf, mode="linear", align_corners=True))  # (B, 1, nf)
    g = torch.where(mask[:, None, None], g, torch.ones_like(g))
    return torch.fft.irfft(torch.fft.rfft(x, dim=-1) * g, n=T, dim=-1)


def spatial_mix(x, eps, rng, mask):
    B, C, _ = x.shape
    S = torch.as_tensor(rng.normal(0, 1, (B, C, C)), dtype=x.dtype, device=x.device)
    S = (S + S.transpose(1, 2)) / 2 * eps / np.sqrt(C)
    M = torch.linalg.matrix_exp(S)
    M = torch.where(mask[:, None, None], M, torch.eye(C, device=x.device, dtype=x.dtype)[None])
    return M @ x


def recolour(x, b_subj, eig, subj_all, rng, p):
    """x' = C_j^(g/2) x with C_j the (trace-normalised) aligned covariance of a random training
    window of another person, g ~ U(0, 1); applied with prob p."""
    w, V = eig
    B = x.shape[0]
    j = rng.integers(0, len(subj_all), B)
    same = subj_all[j] == b_subj
    j[same] = rng.integers(0, len(subj_all), same.sum())
    g = torch.as_tensor(rng.uniform(0, 1, B) * (rng.random(B) < p), dtype=x.dtype, device=x.device)
    jt = torch.as_tensor(j, device=x.device)
    M = (V[jt] * (w[jt] ** (g[:, None] / 2))[:, None, :]) @ V[jt].transpose(1, 2)
    return M @ x


def batches(rng, sess_codes, batch, groups):
    n = len(sess_codes)
    if groups <= 1:
        perm = rng.permutation(n)
        return [perm[s:s + batch] for s in range(0, n, batch) if len(perm[s:s + batch]) >= 4]
    m = batch // groups
    blocks = []
    for s in np.unique(sess_codes):
        idx = rng.permutation(np.flatnonzero(sess_codes == s))
        blocks += [idx[i:i + m] for i in range(0, len(idx) - m + 1, m)]
    order = rng.permutation(len(blocks))
    return [np.concatenate([blocks[o] for o in order[i:i + groups]])
            for i in range(0, len(order) - groups + 1, groups)]


# ---------------------------------------------------------------- training
def train_one(cfg, Xtr, ytr, subj_tr, sess_tr, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(cfg, Xtr.shape[1]).to(device)
    G = int(cfg["bn_groups"])
    set_mode(model, groups=G)
    fm = feat_module(model)
    feats = {}
    fm.register_forward_hook(lambda mod, i, o: feats.update(f=o))
    subj_codes_np = np.unique(subj_tr, return_inverse=True)[1]
    sess_codes = np.unique(sess_tr, return_inverse=True)[1]
    n_subj = subj_codes_np.max() + 1
    params = list(model.parameters())
    head = None
    if cfg["dann"] > 0:
        D = int(np.prod(fm.running_mean.shape))
        head = nn.Sequential(nn.Linear(D, cfg["dann_hidden"]), nn.ReLU(), nn.Linear(cfg["dann_hidden"], n_subj)).to(device)
        params += list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    E = cfg["epochs"]
    steps_per = len(batches(np.random.default_rng(0), sess_codes, cfg["batch"], G))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=E * steps_per + 1, pct_start=0.1)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=device)
    Xt = torch.as_tensor(Xtr, device=device)
    yt = torch.as_tensor(ytr, device=device)
    Y1 = F.one_hot(yt, 3).float() * (1 - cfg["smooth"]) + cfg["smooth"] / 3
    subj_codes = torch.as_tensor(subj_codes_np, device=device)
    S1 = F.one_hot(subj_codes, n_subj).float()
    eig = None
    if cfg["aug_recol"] > 0:
        C = torch.as_tensor(np.einsum("nct,ndt->ncd", Xtr, Xtr) / Xtr.shape[-1], dtype=torch.float64)
        C = C / (torch.diagonal(C, dim1=1, dim2=2).mean(-1)[:, None, None])
        w, V = torch.linalg.eigh(C)
        eig = (torch.clamp(w, min=1e-3).float().to(device), V.float().to(device))
    step, total = 0, E * steps_per
    for ep in range(1, E + 1):
        model.train()
        for b_np in batches(rng, sess_codes, cfg["batch"], G):
            b = torch.as_tensor(b_np, device=device)
            xb = crop_batch(Xt, b, rng, cfg, device)
            B = len(b)
            if cfg["aug_spec"] > 0:
                xb = spec_gain(xb, cfg["spec_sigma"], rng, torch.as_tensor(rng.random(B) < cfg["aug_spec"], device=device))
            if cfg["aug_spat"] > 0:
                xb = spatial_mix(xb, cfg["spat_eps"], rng, torch.as_tensor(rng.random(B) < cfg["aug_spat"], device=device))
            if eig is not None:
                xb = recolour(xb, subj_codes_np[b_np], eig, subj_codes_np, rng, cfg["aug_recol"])
            lo, hi = cfg["amp"]
            xb = xb * torch.empty(B, 1, 1, device=device).uniform_(lo, hi)
            if cfg["ch_drop"] > 0:
                xb = xb * (torch.rand(B, xb.shape[1], 1, device=device) > cfg["ch_drop"]).float()
            yb, sb1 = Y1[b], S1[b]
            if cfg["mixup"] > 0 and rng.random() < cfg["mixup"]:
                sb = subj_codes[b]
                p2 = torch.randperm(B, device=device)
                same = sb == sb[p2]
                if same.any():
                    p2 = torch.where(same, torch.roll(p2, 1), p2)
                lam = float(rng.beta(cfg["mix_alpha"], cfg["mix_alpha"]))
                xb = lam * xb + (1 - lam) * xb[p2]
                yb = lam * yb + (1 - lam) * yb[p2]
                sb1 = lam * sb1 + (1 - lam) * sb1[p2]
            logits = model(xb)
            loss = -(F.log_softmax(logits, -1) * yb * cw).sum(-1).mean()
            f = feats["f"].flatten(1)
            if head is not None:
                p = step / max(total, 1)
                lam_d = cfg["dann"] * (2. / (1. + np.exp(-10 * p)) - 1.)
                sl = head(GradReverse.apply(f, lam_d))
                loss = loss + (-(F.log_softmax(sl, -1) * sb1).sum(-1).mean())
            if cfg["centre"] > 0:
                # class-conditional centre alignment across people (soft labels from mixup)
                w_cs = yb[:, :, None] * sb1[:, None, :]                       # (B, 3, S)
                cnt = w_cs.sum(0)                                             # (3, S)
                mu_cs = torch.einsum("bks,bd->ksd", w_cs, f) / (cnt[..., None] + 1e-6)
                mu_c = torch.einsum("bk,bd->kd", yb, f) / (yb.sum(0)[:, None] + 1e-6)
                wt = (cnt > 0.5).float()
                d2 = ((mu_cs - mu_c[:, None]) ** 2).mean(-1)
                loss = loss + cfg["centre"] * (d2 * wt).sum() / (wt.sum() + 1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
    model.eval()
    set_mode(model)
    return model


def predict_std(model, X, device, batch=256):
    """Ordinary eval (running statistics), mean logits over the 3 test crops."""
    model.eval()
    set_mode(model)
    out = 0.
    with torch.inference_mode():
        for o in TEST_OFFSETS:
            out = out + torch.cat([model(torch.as_tensor(X[s:s + batch, :, o:o + CROP], device=device)).float()
                                   for s in range(0, len(X), batch)])
    return torch.softmax(out / len(TEST_OFFSETS), -1).cpu().numpy()


def run_fold(cfg, held_out, seeds, device="cpu", X=None, meta=None, log=print):
    """Train one fold; returns state dicts (for test-time variants in tta_eval) and the ordinary
    eval probabilities on the held-out rows (control)."""
    cfg = {**DEFAULTS, "lr": LR.get(cfg.get("model", "shallow"), 1e-3), **cfg}
    t0 = time.time()
    tr = train_mask(meta, held_out)
    A, prior = prepare(X, meta, np.flatnonzero(tr), cfg["k0"], cfg["chz"], cfg.get("car", False))
    te = ~tr if held_out is not None else np.zeros(len(X), bool)
    sess = seg_session(meta)
    states, P = [], 0.
    for seed in seeds:
        model = train_one(cfg, A[tr], meta["y"][tr], meta["subject"][tr], sess[tr], seed, device)
        if te.any():
            P = P + predict_std(model, A[te], device) / len(seeds)
        states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        log(f"  {held_out} seed {seed} {time.time() - t0:.0f}s")
    return dict(cfg=cfg, idx=np.flatnonzero(te), P=P, prior=prior, states=states, seconds=time.time() - t0,
                people=sorted(set(meta["subject"][tr].tolist())))


if __name__ == "__main__":
    import argparse
    import json
    from track2.deep_common import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default='{"model":"shallow"}')
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--fold", default="P04")
    a = ap.parse_args()
    torch.set_num_threads(6)
    X, meta, _, _ = load()
    r = run_fold({**json.loads(a.cfg), "epochs": a.epochs}, a.fold, [0], "cpu", X, meta)
    print(r["P"].shape, r["seconds"])
