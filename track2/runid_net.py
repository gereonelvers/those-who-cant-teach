"""Run-identity encoder (plain torch): one raw window (41 channels, 120 Hz, 480 samples, microvolts) -> an L2-normalised embedding in which
windows of the same recording run of a session are close and windows of the session's other runs are far.

Three front ends, one head (features -> centring with the statistics of the recording device -> MLP -> L2 norm):
  'ts'   fixed: covariance of the FFT-masked signal per band, whitened with a reference of the device (log-Euclidean mean of training windows),
         matrix logarithm, upper triangle (sqrt 2 on the off-diagonals): the tangent vector, 861 numbers per band.  No learned filter.
  'lv'   learned: temporal filter bank (shared over channels, initialised as band-passes) -> per filter, m learned spatial filters ->
         log variance over time, plus the log variance of every channel per temporal filter.
  'spd'  learned temporal filter bank -> full covariance per filter -> whitening with the device reference -> matrix logarithm -> tangent vector.
No re-referencing, no alignment, no per-window normalisation: channel-wise noise level and high-frequency content stay in.
Training loss (`supcon_within`): supervised contrastive, positives = same run, negatives = the other runs of the SAME session only.

  enc = RunEncoder(**cfg); enc.set_reference(dom, X)   device statistics from training windows (domain 0 = PROTEUS)
  z = enc(x, dom)                                      x (B, 41, 480) float32 uV, dom (B,) long -> (B, d)
Heads: 'mlp' | 'lin' | 'res' (the centred features re-weighted per coordinate, starting at the plain Euclidean metric, plus a low-rank map) |
'eye' (no learned map: the Euclidean metric on the tangent vectors with one weight per band and one for the diagonal entries; with 'spd' the
temporal filters and the covariance shrinkage are then the only things learned, so nothing can memorise a training session).
Metric: 'cos' (unit vectors) or 'euclid' (plain vectors; a session's own offset cancels in the differences, which a unit-norm embedding
cannot offer for a session it has not seen: the first trials with 'cos' reached 0.99 on training sessions and 0.38 on a new person).
  export(enc) / load_plain(blob)                       weights for inference on PROTEUS only (domain 0); `embed(blob_model, x)`"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

SF = 120.0
BANDS_TS = ((13., 30.), (30., 45.), (38., 58.))
BANDS_LV = ((1., 4.), (4., 8.), (8., 13.), (13., 20.), (20., 30.), (30., 38.), (38., 48.), (45., 58.))
IU = np.triu_indices(41)


def _bandpass(lo, hi, klen):
    """windowed-sinc band-pass, unit gain in the pass band."""
    t = np.arange(klen) - (klen - 1) / 2
    h = (2 * hi / SF) * np.sinc(2 * hi / SF * t) - (2 * lo / SF) * np.sinc(2 * lo / SF * t)
    return (h * np.hamming(klen)).astype(np.float32)


def band_cov(x, bands, shrink=0.05):
    """x (B, C, T) -> (B, nb, C, C): covariance of the FFT-masked signal per band, shrunk towards its mean variance."""
    x = x - x.mean(-1, keepdim=True)
    F = torch.fft.rfft(x, dim=-1)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / SF).to(x.device)
    out = []
    for lo, hi in bands:
        Fm = F * ((f >= lo) & (f <= hi)).to(F.dtype)
        C = torch.einsum("bcf,bdf->bcd", Fm, Fm.conj()).real * (2.0 / x.shape[-1] ** 2)
        out.append(C)
    C = torch.stack(out, 1)
    mu = torch.diagonal(C, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    return (1 - shrink) * C + shrink * mu * torch.eye(C.shape[-1], device=C.device, dtype=C.dtype)


def _logm(C):
    w, v = torch.linalg.eigh(C)
    return (v * torch.log(w.clamp_min(1e-10))[..., None, :]) @ v.transpose(-1, -2)


def _isqrt(R, eps=1e-3):
    R = R + eps * torch.diagonal(R, dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(R.shape[-1], device=R.device, dtype=R.dtype)
    w, v = torch.linalg.eigh(R)
    return (v * w.clamp_min(1e-12).rsqrt()[..., None, :]) @ v.transpose(-1, -2)


class RunEncoder(nn.Module):
    def __init__(self, kind="ts", n_dom=1, d=64, hid=256, drop=0.2, in_drop=0.1, bands=None, klen=65, m=32, n_ch=41, scale=20.0, shrink=0.05, layers=2, norm_in=True, head="mlp", metric="cos", bimap=False, pairw=False):
        super().__init__()
        self.bimap, self.pairw = bimap, pairw
        self.kind, self.n_ch, self.scale, self.shrink, self.n_dom, self.head_kind, self.metric = kind, n_ch, scale, shrink, n_dom, head, metric
        self.bands = tuple(tuple(b) for b in (bands or (BANDS_TS if kind == "ts" else BANDS_LV)))
        nb = len(self.bands)
        ntri = n_ch * (n_ch + 1) // 2
        if kind in ("lv", "spd"):
            self.temp = nn.Conv2d(1, nb, (1, klen), bias=False)
            with torch.no_grad():
                self.temp.weight.copy_(torch.as_tensor(np.stack([_bandpass(lo, hi, klen) for lo, hi in self.bands]))[:, None, None, :])
        if kind == "lv":
            self.spat = nn.Conv2d(nb, nb * m, (n_ch, 1), groups=nb, bias=False)
            nfeat = nb * m + nb * n_ch
        else:
            nfeat = nb * ntri
            self.register_buffer("isq", torch.eye(n_ch, dtype=torch.float64).repeat(n_dom, nb, 1, 1))
        self.nfeat = nfeat
        self.register_buffer("mu", torch.zeros(n_dom, nfeat))          # device statistics of the features (centring)
        self.register_buffer("sd", torch.ones(n_dom, 1 if not norm_in else nfeat))
        self.norm_in = norm_in
        self.register_buffer("out_scale", torch.ones(()))               # metric 'euclid': mean squared distance between two windows of a training session = 1
        self.in_drop = nn.Dropout(in_drop)
        self.bw = nn.Parameter(torch.zeros(nb), requires_grad=head == "eye")       # head 'eye': log weight per band / filter ...
        self.dw = nn.Parameter(torch.zeros(nb), requires_grad=head == "eye")       # ... and of the diagonal (whitened log power) against the off-diagonal entries
        self.log_shrink = nn.Parameter(torch.tensor(math.log(shrink)), requires_grad=head == "eye" and kind == "spd")
        if bimap:                    # a learned congruence W' C W of the whitened covariance before the logarithm (starts at the identity)
            self.W = nn.Parameter(torch.eye(n_ch, dtype=torch.float64).repeat(nb, 1, 1))
        if pairw:                    # head 'eye': one more weight (1 + delta) per tangent coordinate (channel pair)
            self.pdelta = nn.Parameter(torch.zeros(nfeat))
        if head == "eye":            # no learned map at all: the plain Euclidean metric on the (band-weighted) tangent vectors; only the front end is learned
            assert kind in ("ts", "spd")
            self.register_buffer("isdiag", torch.as_tensor(IU[0] == IU[1]))
            self.head = nn.Identity()
        elif head == "res":          # the features themselves, re-weighted per coordinate (1 + delta, starts at the plain Euclidean metric), plus a learned low-rank map
            self.delta = nn.Parameter(torch.zeros(nfeat))
            self.head = nn.Linear(nfeat, d, bias=False)
            nn.init.normal_(self.head.weight, std=1e-3 / math.sqrt(nfeat))
        else:
            seq = []
            last = nfeat
            for _ in range((layers if head == "mlp" else 1) - 1):
                seq += [nn.Linear(last, hid), nn.GELU(), nn.Dropout(drop)]
                last = hid
            seq += [nn.Linear(last, d, bias=head == "mlp")]
            self.head = nn.Sequential(*seq)

    def project(self, f):
        """centred features (B, nfeat) -> embedding.  metric 'cos': unit vectors; 'euclid': plain vectors (squared distances are what counts)."""
        f = self.in_drop(f)
        if self.head_kind == "eye":
            w = torch.exp(self.bw)[:, None] * torch.where(self.isdiag[None], torch.exp(self.dw)[:, None], torch.ones((), device=f.device))
            z = (f.view(len(f), len(self.bands), -1) * w[None]).flatten(1) / math.sqrt(self.nfeat)
            if self.pairw:
                z = z * (1.0 + self.pdelta)
            return Fn.normalize(z, dim=-1) if self.metric == "cos" else z * self.out_scale
        z = torch.cat([f * (1.0 + self.delta) / math.sqrt(self.nfeat), self.head(f)], 1) if self.head_kind == "res" else self.head(f)
        return Fn.normalize(z, dim=-1) if self.metric == "cos" else z * self.out_scale

    # ---- features
    def features(self, x, dom):
        """x (B, C, T) uV, dom (B,) long -> (B, nfeat) before centring."""
        if self.kind == "ts":
            return self._tan(band_cov(x.double(), self.bands, self.shrink), dom)
        h = self.temp((x / self.scale)[:, None])                         # (B, nb, C, T')
        if self.kind == "lv":
            g = self.spat(h).squeeze(2)                                  # (B, nb * m, T')
            return torch.cat([torch.log(g.var(-1) + 1e-6), torch.log(h.var(-1) + 1e-6).flatten(1)], 1)
        return self._tan(self._fcov(h), dom)

    def _fcov(self, h):
        hc = h - h.mean(-1, keepdim=True)
        C = (hc @ hc.transpose(-1, -2)).double() / h.shape[-1]
        mu = torch.diagonal(C, dim1=-2, dim2=-1).mean(-1)[..., None, None]
        sh = torch.exp(self.log_shrink).clamp(1e-5, 0.5).double()
        return (1 - sh) * C + sh * mu * torch.eye(self.n_ch, device=C.device, dtype=C.dtype)

    def _tan(self, C, dom):
        isq = self.isq[dom]                                              # (B, nb, C, C)
        Cw = isq @ C @ isq
        L = _logm(self.W.transpose(-1, -2) @ Cw @ self.W if self.bimap else Cw)
        iu = torch.as_tensor(np.stack(IU), device=C.device)
        sc = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2.0)).to(L.dtype)
        return (L[..., iu[0], iu[1]] * sc).flatten(1).float()

    @torch.no_grad()
    def set_reference(self, dom, X, chunk=2048):
        """device statistics of domain `dom` from training windows X (n, C, T) (tensor on the module's device): whitening reference of the
        covariance front ends (log-Euclidean mean per band / filter), then mean and sd of the features."""
        was = self.training
        self.eval()
        d = torch.full((1,), dom, dtype=torch.long, device=X.device)
        if self.kind in ("ts", "spd"):
            acc, n = 0.0, 0
            self.isq[dom] = torch.eye(self.n_ch, dtype=torch.float64, device=X.device)
            for i in range(0, len(X), chunk):
                x = X[i:i + chunk].float()
                if self.kind == "ts":
                    C = band_cov(x.double(), self.bands, self.shrink)
                else:
                    C = self._fcov(self.temp((x / self.scale)[:, None]))
                acc = acc + _logm(C).sum(0); n += len(x)
            w, v = torch.linalg.eigh(acc / n)
            R = (v * torch.exp(w)[..., None, :]) @ v.transpose(-1, -2)
            self.isq[dom] = _isqrt(R)
        s1, s2, n = 0.0, 0.0, 0
        for i in range(0, len(X), chunk):
            f = self.features(X[i:i + chunk].float(), d.expand(len(X[i:i + chunk]))).double()
            s1 = s1 + f.sum(0); s2 = s2 + (f * f).sum(0); n += len(f)
        m = s1 / n
        self.mu[dom] = m.float()
        sd = (s2 / n - m * m).clamp_min(0).sqrt()
        self.sd[dom] = (sd.clamp_min(1e-3 * float(sd.mean())) if self.norm_in else sd.pow(2).mean().sqrt()[None]).float()
        self.train(was)

    def forward(self, x, dom=None):
        if dom is None:
            dom = torch.zeros(len(x), dtype=torch.long, device=x.device)
        return self.project((self.features(x, dom) - self.mu[dom]) / self.sd[dom])


def supcon_within(z, sess, run, tau=0.1, metric="cos", nca=False):
    """supervised contrastive loss inside sessions: for every window, positives = the other windows of its run, the denominator = all other
    windows of its SESSION (other sessions never enter).  metric 'cos': similarity = cosine / tau; 'euclid': - squared distance / (tau x the
    batch's mean squared distance between two windows of one session), so that a session's own offset cancels and the scale is free.
    nca=True: the neighbourhood-components form, -log of the SUMMED probability of the positives: a window needs some windows of its run
    nearby, not all of them (the plain form asks for compact runs and, even with ten parameters, lowered the nearest-neighbour purity on
    held-out sessions)."""
    same_s = sess[:, None] == sess[None]
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    den = same_s & ~eye
    if metric == "cos":
        sim = z @ z.T / tau
    else:
        g = z @ z.T
        dg = torch.diagonal(g)
        d2 = (dg[:, None] + dg[None] - 2 * g).clamp_min(0)
        sim = -d2 / (tau * d2[den].mean().detach().clamp_min(1e-12))
    pos = den & (run[:, None] == run[None])
    sim = sim.masked_fill(~den, float("-inf"))
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    npos = pos.sum(1)
    ok = (npos > 0) & (den.sum(1) > npos)
    if nca:
        return -torch.logsumexp(logp.masked_fill(~pos, float("-inf"))[ok], 1).mean()
    return -(logp.masked_fill(~pos, 0.0).sum(1)[ok] / npos[ok]).mean()


# ---------------------------------------------------------------- export / inference (PROTEUS only, domain 0)
def export(enc, dom=0):
    """-> blob (plain dict of tensors and config) holding one device's statistics; float32 except the whitening reference."""
    sd = {k: v.detach().cpu() for k, v in enc.state_dict().items() if k not in ("mu", "sd", "isq")}
    lins = [m for m in enc.head.modules() if isinstance(m, nn.Linear)]
    blob = dict(cfg=dict(kind=enc.kind, bands=enc.bands, n_ch=enc.n_ch, scale=enc.scale, shrink=enc.shrink, norm_in=enc.norm_in, head=enc.head_kind, metric=enc.metric, bimap=enc.bimap, pairw=enc.pairw, d=lins[-1].weight.shape[0] if lins else 0,
                         hid=lins[0].weight.shape[0] if lins else 0, layers=max(len(lins), 1)), state=sd, mu=enc.mu[dom:dom + 1].detach().cpu().clone(), sd=enc.sd[dom:dom + 1].detach().cpu().clone())
    if enc.kind in ("ts", "spd"):
        blob["isq"] = enc.isq[dom:dom + 1].detach().cpu().clone()
    if enc.kind == "lv":
        blob["cfg"]["m"] = enc.spat.weight.shape[0] // len(enc.bands)
    if enc.kind in ("lv", "spd"):
        blob["cfg"]["klen"] = enc.temp.weight.shape[-1]
    return blob


def load_plain(blob, device="cpu"):
    """blob -> RunEncoder in eval mode with one domain (the PROTEUS device)."""
    enc = RunEncoder(n_dom=1, **blob["cfg"])
    enc.load_state_dict(blob["state"], strict=False)
    enc.mu.copy_(blob["mu"]); enc.sd.copy_(blob["sd"])
    if "isq" in blob:
        enc.isq.copy_(blob["isq"])
    return enc.to(device).eval()


@torch.no_grad()
def embed(enc, X, chunk=1024):
    """X (n, 41, 480) numpy uV -> (n, d) numpy float64 embedding (domain 0)."""
    dev = next(enc.parameters()).device
    out = [enc(torch.as_tensor(np.asarray(X[i:i + chunk], np.float32), device=dev)).double().cpu().numpy() for i in range(0, len(X), chunk)]
    return np.concatenate(out)
