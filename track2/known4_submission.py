"""Track 2 PROTEUS submission: causally re-centred, person-routed filter-bank decoder with label-free in-session heads.

Everything is causal and label-free: each answer uses the current and previously delivered windows of the
current stream only, and reset_state() clears every running statistic and every in-session fit, so nothing
learned in one stream reaches the next. From gated-v16 the package output is refined by kernel-ridge heads
fitted within the stream (InSessionHead, CoTaughtHeads, RobustHeads below; docs/track2/METHOD.md items 6-12).

This file is copied verbatim into the submission ZIP as ``submission.py`` and
is imported by track2/proteus_package.py for training, so train and test
features come from the same code. It holds all Python inference code (the
contract allows no other module): the classical decoder, and the ShallowNet,
FBCNet, InceptionMI and REVE-LoRA branches as plain torch.

Per window, in arrival order:
  1. channels are mapped by name to the checkpoint montage (extra EEG/EMG/EOG
     channels are ignored, missing ones are filled from their nearest
     neighbours); input is resampled if meta["sfreq"] differs;
  2. classical feature views: filter-bank log-Euclidean covariances + log power
     ("le"), filter-bank tangent space at the training Riemannian mean
     ("tsg"), decimated slow potentials below 6 Hz ("erp"), each optionally on
     common-average-referenced input ("_car") or a sub-window ("@0-2");
  3. each block is re-centred with a causal running mean
     m_n = m_{n-1} + max(1/(k0+n), min_step) (x_n - m_{n-1}), prior = training
     mean; the current window updates m before it is centred;
  4. per-person heads (one LR per calibrated person) are averaged into an
     experts ensemble; a person router (LR on raw "le" or "le_car") accumulates
     evidence E_n = decay E_{n-1} + log p_n(person) [+ b_person, optional config
     "router_bias": a per-person log-prior, absent by default], and its posterior-weighted
     head is mixed in with weight w_max * clip((max post - g0) / (1 - g0), 0, 1)^g_pow
     (w_max = 0: experts only, robust for people without calibration data);
     optionally blended with a pooled head (w_pool);
  5. deep branches (causal per-session Euclidean alignment, seed ensembles run
     as one batched pass on meta["device"]) are added with fixed weights; an
     inference budget (_Budget) drops the most expensive ones only if the
     measured throughput would not finish the remaining windows in time;
  6. online label-shift correction: every run presents the three cues equally
     often, so the output is divided by a causal running mean of past outputs
     (step max(1/(3+n), bal_step)) and renormalised.
State persists across predict() calls within a stream (the delivery order of a
stream's windows is not assumed) and is cleared by ``reset_state()``; windows are processed one at a time,
so predictions do not depend on how the input is batched.

Weights: ``weights.npz`` of plain arrays (allow_pickle=False) and a JSON config;
deep branches in fbcnet*.pt / inceptionmi.pt / reve_lora.pt (plain tensors).
"""
from fractions import Fraction
from functools import lru_cache
import glob
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt

from benchmark_utils.base_solver import CompetSolver

FORMAT_VERSION = 4
LE_BANDS = ((4., 8.), (8., 12.), (12., 16.), (16., 22.), (22., 30.), (30., 40.), (8., 30.))
TS_BANDS = ((4., 8.), (8., 12.), (12., 16.), (16., 20.), (20., 24.), (24., 30.), (30., 38.))
ERP_LOWPASS, ERP_STEP = 6., 6
DEFAULT_VIEWS = ("le", "tsg", "erp")
CHANNEL_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8",
                   "T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


# ------------------------------------------------------------------ features
@lru_cache(maxsize=None)
def _sos(lo, hi, sfreq):
    """Band-pass design, cached: designing costs as much as filtering one window."""
    if not 0 < lo < hi < sfreq / 2:
        raise ValueError(f"Band {(lo, hi)} incompatible with sfreq={sfreq}")
    return butter(4, (lo, hi), fs=sfreq, btype="bandpass", output="sos")


@lru_cache(maxsize=None)
def _sos_low(hi, sfreq):
    return butter(4, hi, fs=sfreq, btype="lowpass", output="sos")


@lru_cache(maxsize=None)
def _filt_matrix(band, sfreq, n):
    """sosfiltfilt (odd padding, steady-state initial conditions) is linear in its input, so for
    windows of n samples it is one fixed n x n matrix: filtfilt(x) = x @ G. A matrix product is
    one multithreaded BLAS call, about 3x faster than sosfiltfilt on server CPUs, and equal to it
    to ~1e-12. band = (lo, hi) band-pass or (None, hi) low-pass."""
    sos = _sos_low(band[1], sfreq) if band[0] is None else _sos(band[0], band[1], sfreq)
    return np.ascontiguousarray(sosfiltfilt(sos, np.eye(n), axis=-1))


def filtfilt(X, band, sfreq):
    """Zero-phase filter along the last axis (see _filt_matrix)."""
    return X @ _filt_matrix(band, float(sfreq), X.shape[-1])


def _upper(c):
    iu = np.triu_indices(c)
    return iu, np.where(iu[0] == iu[1], 1., np.sqrt(2.))


def spd_fn(C, fn):
    w, v = np.linalg.eigh(C)
    return (v * fn(np.maximum(w, 1e-12))[..., None, :]) @ np.swapaxes(v, -1, -2)


def le_features(X, sfreq, bands=LE_BANDS, shrinkage=0.05):
    X = np.array(X, dtype=np.float64, copy=True)
    n, c, _ = X.shape
    X -= X.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(X * X, axis=-1, keepdims=True))
    floor = np.maximum(scale.max(axis=1, keepdims=True) * 1e-6, 1e-30)
    X /= np.maximum(scale, floor)
    X = np.clip(X, -12., 12.)
    iu, wts = _upper(c)
    eye = np.eye(c)
    out = []
    for lo, hi in bands:
        f = filtfilt(X, (lo, hi), sfreq)
        f -= f.mean(axis=-1, keepdims=True)
        cov = f @ f.swapaxes(-1, -2) / f.shape[-1]
        power = np.diagonal(cov, axis1=-2, axis2=-1).copy()
        tr = np.trace(cov, axis1=-2, axis2=-1)[:, None, None]
        cov = cov * c / np.maximum(tr, 1e-30)
        cov = (1. - shrinkage) * cov + shrinkage * eye
        logc = spd_fn(cov, np.log)
        out.extend([logc[:, iu[0], iu[1]] * wts, np.log(np.maximum(power, 1e-12))])
    return np.concatenate(out, axis=1)


def band_covs(X, sfreq, bands=TS_BANDS):
    X = np.asarray(X, dtype=np.float64)
    n, c, t = X.shape
    eye = np.eye(c)
    out = np.empty((n, len(bands), c, c))
    for b, (lo, hi) in enumerate(bands):
        f = filtfilt(X, (lo, hi), sfreq)
        f -= f.mean(axis=-1, keepdims=True)
        S = f @ f.swapaxes(-1, -2) / t
        mu = np.trace(S, axis1=-2, axis2=-1) / c
        alpha = np.mean(S ** 2, axis=(-2, -1))
        den = (t + 1.) * (alpha - mu ** 2 / c)
        shr = np.where(den > 0, np.minimum((alpha + mu ** 2) / np.maximum(den, 1e-300), 1.), 1.)
        C = (1. - shr)[:, None, None] * S + (shr * mu)[:, None, None] * eye
        C += (1e-8 * np.maximum(mu, 1e-30))[:, None, None] * eye
        out[:, b] = C
    return out


def ts_features(covs, isqrt_ref):
    c = covs.shape[-1]
    iu, wts = _upper(c)
    L = spd_fn(isqrt_ref @ covs @ isqrt_ref, np.log)
    return L[..., iu[0], iu[1]].reshape(len(covs), -1) * np.tile(wts, covs.shape[1])


def erp_features(X, sfreq, hi=ERP_LOWPASS, step=ERP_STEP):
    return filtfilt(np.asarray(X, np.float64), (None, float(hi)), sfreq)[..., ::step].reshape(len(X), -1)


def parse_view(view):
    """'tsg_car@0-2' -> ('tsg', 'car', (0., 2.)); reference 'car' = common average."""
    crop = None
    if "@" in view:
        view, rng = view.split("@")
        crop = tuple(float(v) for v in rng.split("-"))
    base, _, ref = view.partition("_")
    if base not in ("le", "tsg", "erp") or ref not in ("", "car"):
        raise ValueError(f"Unknown view {view}")
    return base, ref, crop


def view_input(X, sfreq, view):
    base, ref, crop = parse_view(view)
    if crop is not None:
        X = X[..., int(crop[0] * sfreq):int(crop[1] * sfreq)]
    if ref == "car":
        X = X - X.mean(1, keepdims=True)
    return base, X


def view_covs(X, sfreq, view):
    """Band covariances of a tsg view's input (used to fit its reference)."""
    base, Xv = view_input(X, sfreq, view)
    return band_covs(Xv, sfreq)


def view_features(X, sfreq, view, ts_isqrt=None):
    base, Xv = view_input(X, sfreq, view)
    if base == "le":
        return le_features(Xv, sfreq)
    if base == "erp":
        return erp_features(Xv, sfreq)
    return ts_features(band_covs(Xv, sfreq), ts_isqrt)


_POOL = {}


def block_features(X, sfreq, views, ts_isqrt, threads=4):
    """All views of a batch; views run in a small thread pool (their BLAS calls release the GIL),
    each view's result is computed exactly as on its own."""
    if threads <= 1 or len(views) < 2:
        return {v: view_features(X, sfreq, v, ts_isqrt.get(v)) for v in views}
    if threads not in _POOL:
        from concurrent.futures import ThreadPoolExecutor
        _POOL[threads] = ThreadPoolExecutor(threads, thread_name_prefix="pnpl-views")
    out = _POOL[threads].map(lambda v: view_features(X, sfreq, v, ts_isqrt.get(v)), views)
    return dict(zip(views, out))


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _norm(name):
    return str(name).strip().upper().replace("EEG", "").strip(" -_")


def _base(name):
    """Electrode name without a reference/derivation suffix: 'C3-M1', 'FCz-REF', 'Cz:A1' -> 'C3'."""
    n = _norm(name)
    for sep in ("-", ":", "/", " "):
        n = n.split(sep)[0]
    return n.strip()


# Missing checkpoint channels are interpolated from their nearest neighbours rather
# than refusing to run (a refused load forfeits a sealed day); only a montage with
# fewer than MIN_MATCHED of our channels is refused.
MAX_MISSING = 1000
MIN_MATCHED = 8


def neighbour_fill(ckpt_names, missing, k=4):
    """For each missing checkpoint channel, the k nearest available ones (standard_1020)."""
    try:
        import mne
        pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
        P = {c: np.asarray(pos[c]) for c in ckpt_names if c in pos}
    except Exception:  # no positions: fall back to the mean of all available channels
        P = {}
    avail = [i for i, c in enumerate(ckpt_names) if c not in missing]
    fill = {}
    for c in missing:
        i = list(ckpt_names).index(c)
        if c in P and all(ckpt_names[j] in P for j in avail):
            d = [np.linalg.norm(P[c] - P[ckpt_names[j]]) for j in avail]
            fill[i] = [avail[j] for j in np.argsort(d)[:k]]
        else:
            fill[i] = avail
    return fill


def channel_order(meta_names, ckpt_names):
    """Input index per checkpoint channel (-1 = missing), and the missing names."""
    lookup = {}
    for i, n in enumerate(meta_names):
        lookup.setdefault(_norm(n), i)
    for i, n in enumerate(meta_names):  # second pass: suffix-stripped names, never overriding exact ones
        lookup.setdefault(_base(n), i)
    order, missing = [], []
    for ch in ckpt_names:
        k, alias = _norm(ch), _norm(CHANNEL_ALIASES.get(str(ch).strip(), ch))
        if k in lookup:
            order.append(lookup[k])
        elif alias in lookup:
            order.append(lookup[alias])
        else:
            missing.append(ch)
            order.append(-1)
    if len(ckpt_names) - len(missing) < MIN_MATCHED or len(missing) > MAX_MISSING:
        raise ValueError(f"Input lacks checkpoint channels {missing}; retrain for this montage")
    return order, missing


# ------------------------------------------------------------------ deep branch
SHALLOW_KEYS = ("conv_time_w", "conv_time_b", "conv_spat_w", "bn_w", "bn_b", "bn_mean", "bn_var",
                "cls_w", "cls_b")


def shallow_logits(T, i, x):
    """Plain-torch ShallowFBCSPNet (braindecode 1.8.1 layout, eval mode) of seed i; x (B, C, T).
    T: dict of stacked per-seed tensors keyed by SHALLOW_KEYS."""
    import torch.nn.functional as F
    t = lambda k: T[k][i]
    h = x.unsqueeze(1).transpose(2, 3)
    h = F.conv2d(h, t("conv_time_w"), t("conv_time_b"))
    h = F.conv2d(h, t("conv_spat_w"))
    h = F.batch_norm(h, t("bn_mean"), t("bn_var"), t("bn_w"), t("bn_b"), training=False, eps=1e-5)
    h = F.avg_pool2d(h * h, (36, 1), (7, 1))
    h = torch.log(torch.clamp(h, min=1e-6))
    return F.conv2d(h, t("cls_w"), t("cls_b"))[:, :, 0, 0]


def fuse_shallow(T):
    """Stack a ShallowNet seed ensemble into one grouped network (same outputs as looping
    shallow_logits over seeds, one forward pass instead of n_seeds)."""
    S = len(T["cls_b"])
    q = {k: T[k].flatten(0, 1).contiguous() for k in SHALLOW_KEYS}
    q["S"] = S
    return q


def shallow_logits_fused(q, x):
    """x (B, C, T) -> (B, S, 3) logits of every seed of fuse_shallow() output q (eval mode)."""
    import torch.nn.functional as F
    S = q["S"]
    h = x.unsqueeze(1).transpose(2, 3)
    h = F.conv2d(h, q["conv_time_w"], q["conv_time_b"])                     # (B, S*40, T', C)
    h = F.conv2d(h, q["conv_spat_w"], groups=S)                             # (B, S*40, T', 1)
    h = F.batch_norm(h, q["bn_mean"], q["bn_var"], q["bn_w"], q["bn_b"], training=False, eps=1e-5)
    h = F.avg_pool2d(h * h, (36, 1), (7, 1))
    h = torch.log(torch.clamp(h, min=1e-6))
    return F.conv2d(h, q["cls_w"], q["cls_b"], groups=S)[:, :, 0, 0].reshape(len(x), S, -1)


def _inv_sqrt(R, eps=1e-3):
    R = R + eps * np.trace(R) / len(R) * np.eye(len(R))
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


def available_cpus():
    """CPUs this process may really use (affinity and cgroup quota), not the host's count."""
    import os
    n = os.cpu_count() or 1
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except AttributeError:
        pass
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(float(quota) / float(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def limit_threads(max_threads=4):
    """Small batch-1 ops slow down badly when torch/BLAS spread them over more threads than
    the container has cores; cap both."""
    n = min(max_threads, available_cpus())
    torch.set_num_threads(n)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except Exception:
        pass
    return n


def _process_age():
    """Seconds since this process started (Linux /proc), i.e. worker time spent before
    load_model (data loading); 0 where /proc is unavailable."""
    import os
    try:
        with open("/proc/self/stat") as f:
            start = float(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/uptime") as f:
            up = float(f.read().split()[0])
        return max(0., up - start / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError, AttributeError):
        return 0.


class _Budget:
    """Inference-time budget shared by every per-stream copy (deepcopy returns the same object).

    The sealed pass must finish inside the worker's time limit (80 min on one A100; 70 min budgeted),
    and the number of sealed windows is unknown. Instead of fixed cut-off times, the budget
    measures the real throughput -- wall time per window between successive windows, so worker
    overhead (loading, per-stream copies) is included -- and projects the finish time of the
    remaining windows (cfg expected_windows, floor min_remaining) under the current tier.
    Tiers drop branches in cfg budget_drop_order, cheapest-to-lose first, and only ever go up:
    a dropped branch never comes back mid-run (its causal state would be stale). The rate is
    measured from window `warmup` on, and projections start after min_windows windows of the
    current tier; past the hard limit everything but
    the classical part is dropped regardless. PNPL_BUDGET_OFF=1 disables it (offline checks)."""

    def __init__(self, cfg, active):
        import os
        import time
        self.time = time
        self.limit = float(cfg.get("time_budget_s", 4200.))
        self.expected = int(cfg.get("expected_windows", 22000))
        self.min_remaining = int(cfg.get("min_remaining", 2000))
        self.min_windows = int(cfg.get("budget_min_windows", 100))
        self.warmup = int(cfg.get("budget_warmup", 20))
        # InceptionMI ("inc") goes before REVE: it is the newest and smallest gain (v12 = v11 + inc), so
        # dropping it first falls back to exactly v11; configs without it are unaffected (filtered by active).
        self.order = [b for b in cfg.get("budget_drop_order", ["revel", "inc", "reve", "personal", "deep"])
                      if b in active]
        # cfg "budget_off" (opt-in; absent in every package shipped up to gated-v15-cal): never drop a
        # branch. A sealed run that overruns is Failed and costs no upload slot, whereas a silent drop
        # costs score: one 15 s worker stall at window 60 drops every deep branch for the whole pass
        # (reports/track2/fullscale-rehearsal.json).
        self.off = os.environ.get("PNPL_BUDGET_OFF") == "1" or bool(cfg.get("budget_off", False))
        self.t0 = time.monotonic() - min(_process_age(), float(cfg.get("max_preload_s", 1200.)))
        self.n = 0
        self.tier = 0
        self.tier_t, self.tier_n = None, 0
        self.cost = {b: 0. for b in self.order}
        self.cost_n = {b: 0 for b in self.order}
        self.log_every = int(cfg.get("log_every", 2000))

    def elapsed(self):
        return self.time.monotonic() - self.t0

    def active(self, branch):
        return branch not in self.order[:self.tier]

    def record(self, branch, seconds):
        """Running mean cost of one branch call (seconds per window)."""
        if branch in self.cost:
            self.cost_n[branch] += 1
            self.cost[branch] += (seconds - self.cost[branch]) / min(self.cost_n[branch], 200)

    def tick(self):
        """Called once per window, before its branches run; may raise the tier."""
        t = self.elapsed()
        self.n += 1
        if self.tier_t is None or self.n == self.warmup:  # rate excludes the first windows (lazy init)
            self.tier_t, self.tier_n = t, self.n
        if self.off or self.tier >= len(self.order):
            return
        remaining = max(self.expected - self.n, self.min_remaining)
        if t > self.limit:
            self._set(len(self.order), t, "hard limit")
            return
        done = self.n - self.tier_n
        if done < self.min_windows:
            return
        rate = (t - self.tier_t) / done
        k = self.tier
        while k < len(self.order) and t + remaining * rate > self.limit:
            rate -= self.cost[self.order[k]]
            k += 1
        if k > self.tier:
            self._set(k, t, f"projected {t + remaining * ((t - self.tier_t) / done):.0f}s > {self.limit:.0f}s")
        if self.log_every and self.n % self.log_every == 0:
            print(f"[PNPL] {self.n} windows, {t:.0f}s, {1000 * (t - self.tier_t) / max(done, 1):.1f} ms/window, "
                  f"dropped {self.order[:self.tier]}", flush=True)

    def _set(self, k, t, why):
        print(f"[PNPL] budget: dropping {self.order[self.tier:k]} at window {self.n}, {t:.0f}s ({why})", flush=True)
        self.tier = k
        self.tier_t, self.tier_n = t, self.n

    def __deepcopy__(self, memo):
        return self


class _Shared:
    """Holder whose deep copies share the object: the worker deep-copies the model for every
    stream, and REVE's read-only base weights should not be copied each time. Its state is
    still cleared at every stream start, because the fresh copy's reset_state() resets it."""

    def __init__(self, obj):
        self.obj = obj

    def __deepcopy__(self, memo):
        return self


def load_fbcnet_branch(submission_dir, n_crops, device="cpu"):
    """FBCNet branch: plain weights fbcnet.pt next to this file."""
    return FBCNetBranch(Path(submission_dir) / "fbcnet.pt", n_crops=int(n_crops), device=device)


def load_personal_fbcnet(submission_dir, people, n_crops, device="cpu"):
    """Per-person FBCNet models shipped as fbcnet_<person>.pt (same plain format)."""
    d = Path(submission_dir)
    return [FBCNetBranch(d / f"fbcnet_{str(p).split('/')[-1]}.pt", n_crops=int(n_crops), device=device)
            for p in people]


def load_inception_branch(submission_dir, n_crops, device="cpu"):
    """InceptionMI branch: plain weights inceptionmi.pt next to this file."""
    return InceptionBranch(Path(submission_dir) / "inceptionmi.pt", n_crops=int(n_crops), device=device)


def load_personal_inception(submission_dir, people, n_crops, prior, device="cpu"):
    """Per-person InceptionMI seed ensembles shipped as inceptionmi_<person>.pt (plain format, v13). They were
    fine-tuned on the general branch's aligned windows, so they share its EA (asserted: same prior)."""
    d = Path(submission_dir)
    out = []
    for p in people:
        b = InceptionBranch(d / f"inceptionmi_{str(p).split('/')[-1]}.pt", n_crops=int(n_crops), device=device)
        if not np.allclose(b.prior, prior, rtol=1e-6, atol=1e-9):
            raise ValueError(f"personal InceptionMI {p}: EA prior differs from the general branch")
        out.append(b)
    return out


def _to_dev(v, device):
    """Nested tensors -> device; float16 (v13 personal files) upcast to float32."""
    if torch.is_tensor(v):
        return (v.float() if v.dtype == torch.float16 else v).to(device)
    if isinstance(v, list):
        return [_to_dev(t, device) for t in v]
    if isinstance(v, dict):
        return {k: _to_dev(t, device) for k, t in v.items()}
    return v


def fuse_personal_inception(submission_dir, people, device="cpu"):
    """v13 personal_mix: per person one grouped network holding the general seeds followed by the person's
    seeds, so (1 - m) general + m personal costs one forward pass. -> (list of fused nets, n general seeds)."""
    d = Path(submission_dir)
    gen = torch.load(d / "inceptionmi.pt", map_location="cpu", weights_only=False)["plain"]
    out = []
    for p in people:
        pers = torch.load(d / f"inceptionmi_{str(p).split('/')[-1]}.pt", map_location="cpu", weights_only=False)["plain"]
        out.append(_to_dev(fuse_inception(_to_dev(gen, "cpu") + _to_dev(pers, "cpu")), device))
    return out, len(gen)


def load_personal_reve(submission_dir, people, general, device="cpu"):
    """Per-person REVE-LoRA seed stacks shipped as reve_lora_<person>.pt (v13): LoRA factors and heads only;
    the encoder and the causal EA are those of the general REVE branch `general` (asserted: same prior)."""
    d = Path(submission_dir)
    out = []
    for p in people:
        blob = torch.load(d / f"reve_lora_{str(p).split('/')[-1]}.pt", map_location="cpu", weights_only=False)
        if not np.allclose(np.asarray(blob["prior"], np.float64), general.prior, rtol=1e-6, atol=1e-9):
            raise ValueError(f"personal REVE {p}: EA prior differs from the general branch")
        if float(blob["cfg"].get("alpha", 16)) / float(blob["cfg"].get("rank", 8)) != general.scale:
            raise ValueError(f"personal REVE {p}: LoRA scale differs from the general branch")
        out.append(stack_loras([{k: v.float().to(general.device) for k, v in st.items()} for st in blob["states"]]))
    return out


def load_reve_branch(submission_dir, n_crops, device="cpu", name="reve"):
    """REVE-LoRA branch: LoRA/head weights <name>_lora.pt next to this file; encoder weights from
    <name>_base.safetensors if shipped (e.g. reve-large, which the worker does not stage), else from
    the worker's Hugging Face cache."""
    d = Path(submission_dir)
    base = d / f"{name}_base.safetensors"
    return ReveBranch(d / f"{name}_lora.pt", base_path=base if base.exists() else None,
                      n_crops=int(n_crops), device=device)


# ------------------------------------------------------------------ FBCNet branch
# Plain-torch braindecode 1.8.1 FBCNet inference (export and verification tools: track2/deep_fbcnet_branch.py).
# Per window: demean channels -> causal per-session EA (prior weight k0, prior from the blob) ->
# crops of 440 samples at offsets (0, 20, 40) [n_crops=3] or (20,) [1] -> mean logits over crops
# and seeds -> softmax. All seeds run as one grouped forward pass (fuse_seeds).
FBC_CROP = 440
FBC_OFFSETS = {3: (0, 20, 40), 1: (20,)}




def fftconvolve_same(x, h, H=None):
    """torchaudio.functional.fftconvolve(x, h, mode="same") along the last axis.
    H: optional precomputed rfft(h, n) for n = len(x) + len(h) - 1."""
    n = x.shape[-1] + h.shape[-1] - 1
    full = torch.fft.irfft(torch.fft.rfft(x, n=n) * (torch.fft.rfft(h, n=n) if H is None else H), n=n)
    start = (n - x.shape[-1]) // 2
    return full[..., start:start + x.shape[-1]]


def fbcnet_forward(p, x):
    """p: plain parameter dict of one seed; x: (B, C, T) -> (B, 3) logits (eval mode)."""
    B, C, T = x.shape
    bands = torch.stack([fftconvolve_same(x, h) for h in p["fir"]], 1)          # (B, 9, C, T)
    nb = bands.shape[1]
    y = F.conv2d(bands, p["conv_w"], p["conv_b"], groups=nb)                    # (B, 9*32, 1, T)
    y = F.batch_norm(y, p["bn_mean"], p["bn_var"], p["bn_w"], p["bn_b"], False, 0.0, p["bn_eps"])
    y = F.silu(y)
    s = p["stride_factor"]
    pad = (s - T % s) % s
    if pad:
        y = F.pad(y, (0, pad))
    y = y.reshape(B, y.shape[1], s, (T + pad) // s)
    y = torch.log(torch.clamp(torch.var(y, dim=3, keepdim=True), 1e-6, 1e6))
    return y.flatten(1) @ p["lin_w"].t() + p["lin_b"]


def fuse_seeds(seeds):
    """Stack all seeds into one grouped model. With one shared FIR bank (general exports) the
    spatial-conv channels are reordered band-major (band, seed, filter), so one grouped conv over
    the 9 band signals serves every seed; with per-seed banks (fine-tuned FIR, personal models)
    each seed filters its own copy and channels stay seed-major (seed, band, filter)."""
    S, nb = len(seeds), len(seeds[0]["fir"])
    if len({(p["bn_eps"], p["stride_factor"], len(p["fir"])) for p in seeds}) != 1:
        return None
    if any(tuple(a.shape) != tuple(b.shape) for p in seeds for a, b in zip(seeds[0]["fir"], p["fir"])):
        return None
    shared = all(torch.equal(a, b) for p in seeds for a, b in zip(seeds[0]["fir"], p["fir"]))
    m = seeds[0]["conv_w"].shape[0] // nb
    keys = ("conv_w", "conv_b", "bn_mean", "bn_var", "bn_w", "bn_b")
    if shared:
        def band_major(key):
            t = torch.stack([p[key] for p in seeds])                            # (S, nb*m, ...)
            t = t.reshape(S, nb, m, *t.shape[2:]).transpose(0, 1)
            return t.reshape(nb * S * m, *t.shape[3:]).contiguous()
        q = {k: band_major(k) for k in keys}
        q["fir"] = [h[None] for h in seeds[0]["fir"]]                            # (1, L_k)
    else:
        q = {k: torch.cat([p[k] for p in seeds]) for k in keys}
        q["fir"] = [torch.stack([p["fir"][k] for p in seeds]) for k in range(nb)]  # (S, L_k)
    q.update(shared=shared, lin_w=torch.stack([p["lin_w"] for p in seeds]),
             lin_b=torch.stack([p["lin_b"] for p in seeds]), bn_eps=seeds[0]["bn_eps"],
             stride_factor=seeds[0]["stride_factor"], S=S, nb=nb, m=m)
    return q


def fbcnet_forward_fused(q, x, spectra):
    """q: fuse_seeds() output; x: (B, C, T); spectra: per band rfft of q["fir"] at
    n = T + L_k - 1, shape (1 or S, F_k) -> (B, S, 3) logits of every seed (eval mode)."""
    B, C, T = x.shape
    S, nb = q["S"], q["nb"]
    out = []
    for h, H in zip(q["fir"], spectra):
        n = T + h.shape[-1] - 1
        full = torch.fft.irfft(torch.fft.rfft(x, n=n)[:, None] * H[None, :, None], n=n)  # (B, S|1, C, n)
        start = (n - T) // 2
        out.append(full[..., start:start + T])
    if q["shared"]:
        bands, groups = torch.cat(out, 1), nb                                   # (B, nb, C, T)
    else:
        bands, groups = torch.stack(out, 2).reshape(B, S * nb, C, T), S * nb    # (B, S*nb, C, T)
    y = F.conv2d(bands, q["conv_w"], q["conv_b"], groups=groups)                # (B, nb*S*m, 1, T)
    y = F.batch_norm(y, q["bn_mean"], q["bn_var"], q["bn_w"], q["bn_b"], False, 0.0, q["bn_eps"])
    y = F.silu(y)
    s = q["stride_factor"]
    pad = (s - T % s) % s
    if pad:
        y = F.pad(y, (0, pad))
    y = y.reshape(B, y.shape[1], s, (T + pad) // s)
    y = torch.log(torch.clamp(torch.var(y, dim=3), 1e-6, 1e6))                  # (B, ch, s)
    if q["shared"]:
        y = y.reshape(B, nb, S, q["m"], s).transpose(1, 2)
    y = y.reshape(B, S, -1)
    return torch.einsum("bsf,skf->bsk", y, q["lin_w"]) + q["lin_b"]


class FBCNetBranch:
    def __init__(self, path, n_crops=3, device="cpu", fuse=True):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        assert blob.get("format") == "fbcnet-plain-v1", "run export() on the training blob first"
        self.k0 = float(blob["cfg"].get("k0", 2.))
        self.prior = np.asarray(blob["prior"], np.float64)
        self.car = bool(blob["cfg"].get("car", False))
        self.device = torch.device(device)
        mv = lambda v: v.to(self.device) if torch.is_tensor(v) else [t.to(self.device) for t in v] if isinstance(v, list) else v
        self.seeds = [{k: mv(v) for k, v in p.items()} for p in blob["plain"]]
        self.fused = fuse_seeds(self.seeds) if fuse else None
        self._spectra = {}
        self.offsets = FBC_OFFSETS[n_crops]
        self.reset_state()

    def spectra(self, T):
        """rfft of the FIR bank for windows of T samples (cached)."""
        if T not in self._spectra:
            self._spectra[T] = [torch.fft.rfft(h, n=T + h.shape[-1] - 1) for h in self.fused["fir"]]  # (S|1, F)
        return self._spectra[T]

    def reset_state(self):
        self.S, self.n = self.k0 * self.prior, self.k0

    def align(self, x):
        x = np.asarray(x, np.float64)
        if self.car:
            x = x - x.mean(0, keepdims=True)
        x = x - x.mean(-1, keepdims=True)
        self.S = self.S + x @ x.T / x.shape[-1]
        self.n += 1
        return (_inv_sqrt(self.S / self.n) @ x).astype(np.float32)

    @torch.inference_mode()
    def logits_aligned(self, a, offsets=None):
        """a: (B, 41, 480) aligned -> (B, 3) logits averaged over crops and seeds."""
        offs = offsets or self.offsets
        xa = torch.as_tensor(a).to(self.device)
        crops = torch.cat([xa[..., o:o + FBC_CROP] for o in offs])
        if self.fused is not None:
            lg = fbcnet_forward_fused(self.fused, crops, self.spectra(crops.shape[-1]))
            return lg.reshape(len(offs), len(a), self.fused["S"], 3).mean(0).mean(1)
        out = 0.
        for p in self.seeds:
            out = out + fbcnet_forward(p, crops).reshape(len(offs), len(a), 3).mean(0)
        return out / len(self.seeds)

    def step(self, x):
        """x: (41, 480) microvolt window in checkpoint channel order -> probs (3,)."""
        return torch.softmax(self.logits_aligned(self.align(x)[None])[0], -1).cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------ person-conditioned branch (opt-in "pcond")
# Jointly trained person-conditioned ShallowNet and FBCNet (track2/pcond_core.py, reports/track2/pcond.md), in
# place of the general ShallowNet/FBCNet terms. Each seed: trunk features f, shared head final(f), per-person
# head final(f_p) + <dW_p, f_p> + db_p with FiLM f_p = f (1 + gamma_p) + beta_p, and a person classifier on f.
# Per window and network: one causal EA (prior and k0 from pcond.pt) -> crops -> per seed the crop-mean logits
# (softmax, then the seed mean) and the crop-mean person log-probabilities (seed mean); the person evidence
# accumulates as E = decay E + log p(person) per stream; post = softmax(E); g = clip((max post - g0) / (1 - g0),
# 0, 1) ** g_pow; output (1 - g) shared + g sum_sel post_p person_p over the people with post >= prune (always
# the arg-max, renormalised), exactly the scoring of track2/pcond_confirm.py.
def shallow_features_fused(q, x):
    """x (B, C, T) -> (B, S, 40, T') trunk features (input of the classifier) of every seed of fuse_shallow(q)."""
    S = q["S"]
    h = x.unsqueeze(1).transpose(2, 3)
    h = F.conv2d(h, q["conv_time_w"], q["conv_time_b"])
    h = F.conv2d(h, q["conv_spat_w"], groups=S)
    h = F.batch_norm(h, q["bn_mean"], q["bn_var"], q["bn_w"], q["bn_b"], training=False, eps=1e-5)
    h = F.avg_pool2d(h * h, (36, 1), (7, 1))
    h = torch.log(torch.clamp(h, min=1e-6))
    return h[..., 0].reshape(len(x), S, -1, h.shape[2])


def fbcnet_features_fused(q, x, spectra):
    """As fbcnet_forward_fused up to the linear layer: (B, S, n_features) of every seed."""
    B, C, T = x.shape
    S, nb = q["S"], q["nb"]
    out = []
    for h, H in zip(q["fir"], spectra):
        n = T + h.shape[-1] - 1
        full = torch.fft.irfft(torch.fft.rfft(x, n=n)[:, None] * H[None, :, None], n=n)
        start = (n - T) // 2
        out.append(full[..., start:start + T])
    if q["shared"]:
        bands, groups = torch.cat(out, 1), nb
    else:
        bands, groups = torch.stack(out, 2).reshape(B, S * nb, C, T), S * nb
    y = F.conv2d(bands, q["conv_w"], q["conv_b"], groups=groups)
    y = F.batch_norm(y, q["bn_mean"], q["bn_var"], q["bn_w"], q["bn_b"], False, 0.0, q["bn_eps"])
    y = F.silu(y)
    s = q["stride_factor"]
    pad = (s - T % s) % s
    if pad:
        y = F.pad(y, (0, pad))
    y = y.reshape(B, y.shape[1], s, (T + pad) // s)
    y = torch.log(torch.clamp(torch.var(y, dim=3), 1e-6, 1e6))
    if q["shared"]:
        y = y.reshape(B, nb, S, q["m"], s).transpose(1, 2)
    return y.reshape(B, S, -1)


def pcond_heads(H, f):
    """H: stacked heads of S seeds (W (S,3,C,R), b (S,3), gamma/beta (S,P,C), dW (S,P,3,C*R), db (S,P,3), id_w
    (S,P,C*R), id_b (S,P)); f (B, S, C, R) -> shared logits (B,S,3), person logits (B,S,P,3), id log-probs (B,S,P)."""
    B, S, C, R = f.shape
    P = H["gamma"].shape[1]
    shared = torch.einsum("bscr,skcr->bsk", f, H["W"]) + H["b"]
    fp = f[:, :, None] * (1 + H["gamma"])[None, ..., None] + H["beta"][None, ..., None]       # (B,S,P,C,R)
    Wp = H["W"][:, None] + H["dW"].reshape(S, P, 3, C, R)
    person = torch.einsum("bspcr,spkcr->bspk", fp, Wp) + H["b"][:, None] + H["db"]
    idl = torch.log_softmax(torch.einsum("bsd,spd->bsp", f.reshape(B, S, C * R), H["id_w"]) + H["id_b"], -1)
    return shared, person, idl


class PCondBranch:
    """Person-conditioned ShallowNet + FBCNet (pcond.pt, format pcond-plain-v1); per-stream state: EA and the
    two networks' person evidence. Weights are shared by the stream copies."""

    def __init__(self, path, device="cpu"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("format") != "pcond-plain-v1":
            raise ValueError("pcond.pt: run track2/pcond_final.py export first")
        self.k0, self.prior = float(blob["k0"]), np.asarray(blob["prior"], np.float64)
        self.crop, self.offsets = int(blob["crop"]), tuple(int(o) for o in blob["offsets"])
        self.decay, self.g0, self.g_pow, self.prune = (float(blob[k]) for k in ("decay", "g0", "g_pow", "prune"))
        self.device = torch.device(device)
        dev = lambda d: {k: v.to(self.device) for k, v in d.items()}
        sq = fuse_shallow(dev(blob["shallow"]["trunk"]))
        fseeds = [{k: (v.to(self.device) if torch.is_tensor(v) else [t.to(self.device) for t in v]
                       if isinstance(v, list) else v) for k, v in p.items()} for p in blob["fbcnet"]["plain"]]
        fq = fuse_seeds(fseeds)
        if fq is None:
            raise ValueError("pcond.pt: FBCNet seeds cannot be fused")
        self.w = _Shared(dict(sq=sq, sh=dev(blob["shallow"]["heads"]), fq=fq, fh=dev(blob["fbcnet"]["heads"]),
                              spectra={}))
        self.P = int(blob["shallow"]["heads"]["gamma"].shape[1])
        self.reset_state()

    def reset_state(self):
        self.A, self.n = self.k0 * self.prior, self.k0
        self.E = {"S": np.zeros(self.P), "F": np.zeros(self.P)}

    def align(self, x):
        x = np.asarray(x, np.float64)
        x = x - x.mean(-1, keepdims=True)
        self.A = self.A + x @ x.T / x.shape[-1]
        self.n += 1
        return (_inv_sqrt(self.A / self.n) @ x).astype(np.float32)

    def _mix(self, key, shared, person, idl):
        """shared (n_crops,S,3) / person (n_crops,S,P,3) logits, idl (n_crops,S,P) -> probs (3,) (float64)."""
        sh = torch.softmax(shared.mean(0), -1).mean(0).double().cpu().numpy()
        pe = torch.softmax(person.mean(0), -1).mean(0).double().cpu().numpy()
        lp = idl.mean(0).mean(0).double().cpu().numpy()
        self.E[key] = self.decay * self.E[key] + lp
        post = np.exp(self.E[key] - self.E[key].max())
        post = post / post.sum()
        keep = (post >= self.prune) | (post == post.max())
        pw = np.where(keep, post, 0.)
        pw = pw / pw.sum()
        g = np.clip((post.max() - self.g0) / (1. - self.g0), 0., 1.) ** self.g_pow
        return (1. - g) * sh + g * (pw @ pe)

    @torch.inference_mode()
    def step(self, x):
        """x: (41, 480) microvolt window in checkpoint channel order -> (ShallowNet probs, FBCNet probs)."""
        w = self.w.obj
        xa = torch.as_tensor(self.align(x))[None].to(self.device)
        crops = torch.cat([xa[..., o:o + self.crop] for o in self.offsets])          # (n_crops, C, crop)
        fs = shallow_features_fused(w["sq"], crops)                                  # (n, S, 40, T')
        pS = self._mix("S", *pcond_heads(w["sh"], fs))
        T = crops.shape[-1]
        if T not in w["spectra"]:
            w["spectra"][T] = [torch.fft.rfft(h, n=T + h.shape[-1] - 1) for h in w["fq"]["fir"]]
        ff = fbcnet_features_fused(w["fq"], crops, w["spectra"][T])                  # (n, S, D)
        pF = self._mix("F", *pcond_heads(w["fh"], ff[..., None]))
        return pS, pF


# ------------------------------------------------------------------ InceptionMI branch
# Plain-torch braindecode 1.8.1 EEGInceptionMI inference (export and verification tools:
# track2/deep_inception_branch.py). Training (track2/deep_cnn.py, model "inceptionmi"): n_chans 41,
# n_times 440, sfreq 120, so kernel unit 12 samples, five convs per inception module with kernels
# 12/36/60/84/108 (padding "same"), max-pool branch (1 x 12, stride 1, padding 6, truncated), BatchNorm,
# ReLU; 1 + 2 inception modules + residual 1, 3 modules + residual 2, average pool over the 440
# samples, linear -> 3 logits. No weight parametrisations. Per window: demean channels -> causal
# per-session EA (prior weight k0, prior from the blob) -> crops of 440 samples at offsets (0, 20, 40)
# [n_crops=3] or (20,) [1] -> per seed softmax of the crop-mean logits -> mean over seeds. That is the
# eval path of deep_cnn.predict / run_fold exactly (seeds are averaged as probabilities, unlike the
# ShallowNet/FBCNet branches). All seeds run as one grouped forward pass (fuse_inception).
INC_CROP = 440
INC_OFFSETS = {3: (0, 20, 40), 1: (20,)}


def _inc_bn(h, d):
    return F.batch_norm(h, d["bn_mean"], d["bn_var"], d["bn_w"], d["bn_b"], False, 0.0, d["bn_eps"])


def _inc_module(d, x, ku, groups=1):
    """One _InceptionModuleMI (eval). x (B, Cin, 1, T); groups = number of fused seeds whose
    channels x holds seed-major (1 for the shared network input). Returns (B, S*6*m, 1, T),
    seed-major (seed, [conv_0..conv_4, pool], filter)."""
    S = d["S"]
    b = F.conv2d(x, d["bott_w"], d["bott_b"], groups=groups)
    outs = [F.conv2d(b, w, bb, padding="same", groups=S) for w, bb in zip(d["conv_w"], d["conv_b"])]
    p = F.max_pool2d(x, (1, ku), stride=1, padding=(0, ku // 2))
    p = F.conv2d(p, d["pool_w"], d["pool_b"], groups=groups)[..., :outs[0].shape[-1]]
    outs.append(p)
    B, _, _, T = outs[0].shape
    h = torch.stack(outs, 1)                                                   # (B, 6, S*m, 1, T)
    h = h.reshape(B, len(outs), S, -1, 1, T).transpose(1, 2).reshape(B, -1, 1, T)
    return F.relu(_inc_bn(h, d))


def _inc_residual(d, x, groups=1):
    return F.relu(_inc_bn(F.conv2d(x, d["conv_w"], d["conv_b"], groups=groups), d))


def inception_logits_fused(q, x):
    """q: fuse_inception() output; x (B, C, T) aligned crops -> (B, S, 3) logits of every seed."""
    S, ku = q["S"], q["kernel_unit"]
    h0 = x.unsqueeze(2)                                                        # (B, C, 1, T)
    res1 = _inc_residual(q["res"][0], h0)
    out = _inc_module(q["mods"][0], h0, ku)
    for d in q["mods"][1:3]:
        out = _inc_module(d, out, ku, groups=S)
    out = out + res1
    res2 = _inc_residual(q["res"][1], out, groups=S)
    for d in q["mods"][3:]:
        out = _inc_module(d, out, ku, groups=S)
    out = res2 + out
    out = F.avg_pool2d(out, (1, q["n_times"])).flatten(1)                      # (B, S*F)
    return torch.einsum("bsf,skf->bsk", out.reshape(len(x), S, -1), q["fc_w"]) + q["fc_b"]


def fuse_inception(seeds):
    """Stack the plain per-seed parameter dicts (export format inceptionmi-plain-v1) into one
    grouped network: every layer's output channels are concatenated seed-major, so after the
    first layer each seed only sees its own channels (grouped convs, groups = n_seeds). Equals
    looping over seeds up to float rounding; one seed is the plain single network."""
    S = len(seeds)
    cat = lambda xs: torch.cat(xs).contiguous()
    bn_keys = ("bn_mean", "bn_var", "bn_w", "bn_b")

    def fuse(ds, lists=()):
        d = {k: cat([p[k] for p in ds]) for k in ds[0] if k not in lists and torch.is_tensor(ds[0][k])}
        for k in lists:
            d[k] = [cat([p[k][i] for p in ds]) for i in range(len(ds[0][k]))]
        d.update(S=S, bn_eps=ds[0]["bn_eps"])
        assert all(k in d for k in bn_keys)
        return d
    p0 = seeds[0]
    if len({(p["kernel_unit"], p["n_times"], len(p["mods"])) for p in seeds}) != 1:
        raise ValueError("InceptionMI seeds differ in architecture")
    return dict(S=S, kernel_unit=int(p0["kernel_unit"]), n_times=int(p0["n_times"]),
                mods=[fuse([p["mods"][i] for p in seeds], lists=("conv_w", "conv_b")) for i in range(len(p0["mods"]))],
                res=[fuse([p["res"][i] for p in seeds]) for i in range(len(p0["res"]))],
                fc_w=torch.stack([p["fc_w"] for p in seeds]), fc_b=torch.stack([p["fc_b"] for p in seeds]))


class InceptionBranch:
    """EEGInceptionMI seed ensemble with its own causal per-session EA (blob prior and k0)."""

    def __init__(self, path, n_crops=3, device="cpu"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        assert blob.get("format") == "inceptionmi-plain-v1", "run deep_inception_branch export first"
        self.k0 = float(blob["cfg"].get("k0", 2.))
        self.prior = np.asarray(blob["prior"], np.float64)
        self.car = bool(blob["cfg"].get("car", False))
        self.device = torch.device(device)

        def mv(v):
            if torch.is_tensor(v):
                return (v.float() if v.dtype == torch.float16 else v).to(self.device)
            if isinstance(v, list):
                return [mv(t) for t in v]
            if isinstance(v, dict):
                return {k: mv(t) for k, t in v.items()}
            return v
        self.fused = mv(fuse_inception(blob["plain"]))
        self.n_seeds = self.fused["S"]
        self.offsets = INC_OFFSETS[n_crops]
        self.reset_state()

    def reset_state(self):
        self.S, self.n = self.k0 * self.prior, self.k0

    def align(self, x):
        x = np.asarray(x, np.float64)
        if self.car:
            x = x - x.mean(0, keepdims=True)
        x = x - x.mean(-1, keepdims=True)
        self.S = self.S + x @ x.T / x.shape[-1]
        self.n += 1
        return (_inv_sqrt(self.S / self.n) @ x).astype(np.float32)

    @torch.inference_mode()
    def probs_aligned(self, a, offsets=None):
        """a: (B, 41, 480) aligned -> (B, 3) mean over seeds of softmax(mean logits over crops)."""
        offs = offsets or self.offsets
        xa = torch.as_tensor(a).to(self.device)
        crops = torch.cat([xa[..., o:o + INC_CROP] for o in offs])
        lg = inception_logits_fused(self.fused, crops).reshape(len(offs), len(a), self.n_seeds, 3).mean(0)
        return torch.softmax(lg, -1).mean(1)

    def step(self, x):
        """x: (41, 480) microvolt window in checkpoint channel order -> probs (3,)."""
        return self.probs_aligned(self.align(x)[None])[0].cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------ REVE-LoRA branch
# Vendored braindecode 1.8.1 REVE forward pass (track2/reve_branch.py has the offline tools):
# patching (200 samples, overlap 20), 4D Fourier + MLP position embedding, 22 pre-norm (RMSNorm)
# transformer blocks with SDPA attention and GEGLU feed-forward; LoRA deltas on to_qkv / to_out /
# FF linears (unmerged, base weights shared across seeds; all seeds in one batched pass) and the
# spatial head. Per window: demean -> causal per-session EA -> linear resample 480 -> 800 samples
# (120 -> 200 Hz) -> per-channel z-score, clamp +-15 -> crops of 740 samples -> mean logits over
# crops and seeds -> softmax. Base weights ("brain-bzh/reve-base" model.safetensors) are read from
# $REVE_BASE_WEIGHTS or the local Hugging Face cache (staged by the worker); no network access.
SF_REVE_N = 800          # 480 samples @120 Hz -> 800 @200 Hz
REVE_CROP = 740               # 4 REVE patches
REVE_OFFSETS = {3: (0, 30, 60), 1: (30,)}
PATCH, OVERLAP = 200, 20
EMBED, DEPTH, HEADS, HEAD_DIM, FREQS = 512, 22, 8, 64, 4   # reve-base; other sizes: REVE_SIZES
MLP_DIM = int(EMBED * 2.66)
# Encoder sizes by Hugging Face repo (their config.json); depth, width and heads are also checked
# against the weight shapes when loading.
REVE_SIZES = {"brain-bzh/reve-base": dict(embed=512, depth=22, heads=8, head_dim=64, freqs=4, mlp_ratio=2.66),
              "brain-bzh/reve-large": dict(embed=1216, depth=22, heads=19, head_dim=64, freqs=5, mlp_ratio=2.66)}


# ---------------------------------------------------------------- resources
def _hub_cache_dirs():
    out = []
    for env in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(env):
            out.append(os.environ[env])
    if os.environ.get("HF_HOME"):
        out.append(os.path.join(os.environ["HF_HOME"], "hub"))
    out.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    return out


def _from_hub(repo, filename):
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:
        pass
    for d in _hub_cache_dirs():
        hits = sorted(glob.glob(os.path.join(d, "models--" + repo.replace("/", "--"), "snapshots", "*", filename)))
        if hits:
            return hits[-1]
    return None


def find_base_weights(base_path=None, repo="brain-bzh/reve-base"):
    """A shipped file (base_path) first, then $REVE_BASE_WEIGHTS (reve-base only), then the HF cache."""
    for p in (base_path, os.environ.get("REVE_BASE_WEIGHTS") if repo == "brain-bzh/reve-base" else None):
        if p:
            p = Path(p)
            if p.is_dir():
                p = p / "model.safetensors"
            if p.exists():
                return str(p)
    p = _from_hub(repo, "model.safetensors")
    if p is None:
        raise FileNotFoundError(f"{repo} model.safetensors not found (not shipped, not in the local HF cache)")
    return p


def load_position_bank():
    cands = []
    for env in ("REVE_POSITIONS_PATH", "MNE_DATA"):
        if os.environ.get(env):
            cands.append(os.path.join(os.environ[env], "reve_positions.json"))
    try:  # mne config may set REVE_POSITIONS_PATH / MNE_DATA (braindecode's _get_path lookup)
        cfg = json.load(open(os.path.join(os.path.expanduser("~"), ".mne", "mne-python.json")))
        for k in ("REVE_POSITIONS_PATH", "MNE_DATA"):
            if cfg.get(k):
                cands.append(os.path.join(cfg[k], "reve_positions.json"))
    except Exception:
        pass
    cands.append(os.path.join(os.path.expanduser("~"), "mne_data", "reve_positions.json"))
    hub = _from_hub("brain-bzh/reve-positions", "positions.json")
    if hub:
        cands.append(hub)
    for c in cands:
        try:
            with open(c) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
    raise FileNotFoundError("REVE position bank not found offline; embed positions in the blob")


def positions_for(ch_names, bank=None):
    bank = bank or load_position_bank()
    missing = [c for c in ch_names if c not in bank]
    if missing:
        raise ValueError(f"REVE positions missing for {missing}")
    return torch.tensor([bank[c] for c in ch_names], dtype=torch.float32)


# ---------------------------------------------------------------- model
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def fourier4d(positions_, freqs=FREQS, dimension=EMBED, increment_time=0.1, margin=0.4):
    positions = positions_.clone()
    positions[:, :, -1] *= increment_time
    batch_dims = list(positions.shape[:-1])
    freqs_w = torch.arange(freqs).to(positions)
    freqs_z = freqs_w[:, None]
    freqs_y = freqs_z[:, None]
    freqs_x = freqs_y[:, None]
    width = 1 + 2 * margin
    positions = positions + margin
    p_x = 2 * math.pi * freqs_x / width
    p_y = 2 * math.pi * freqs_y / width
    p_z = 2 * math.pi * freqs_z / width
    p_w = 2 * math.pi * freqs_w / width
    positions = positions[..., None, None, None, None, :]
    loc = (positions[..., 0] * p_x + positions[..., 1] * p_y
           + positions[..., 2] * p_z + positions[..., 3] * p_w)
    batch_dims.append(-1)
    loc = loc.view(batch_dims)[..., :dimension // 2]
    return torch.cat([torch.cos(loc), torch.sin(loc)], dim=-1)


def add_time_patch(pos, num_patches):
    batch, nchans, _ = pos.shape
    rep = pos.unsqueeze(2).repeat(1, 1, num_patches, 1)
    t = torch.arange(0, num_patches, 1, device=pos.device).float().view(1, 1, num_patches, 1)
    t = t.expand(batch, nchans, num_patches, 1)
    return torch.cat((rep, t), dim=-1).view(batch, nchans * num_patches, 4)


class ReveBase(nn.Module):
    """Parameter names match braindecode REVE / the HF safetensors keys. Defaults: reve-base."""

    def __init__(self, embed=EMBED, depth=DEPTH, heads=HEADS, head_dim=HEAD_DIM, freqs=FREQS, mlp_ratio=2.66):
        super().__init__()
        self.embed, self.heads, self.head_dim, self.freqs = embed, heads, head_dim, freqs
        mlp = int(embed * mlp_ratio)
        self.to_patch_embedding = nn.Sequential(nn.Linear(PATCH, embed))
        self.mlp4d = nn.Sequential(nn.Linear(4, embed, bias=False), nn.GELU(), nn.LayerNorm(embed))
        self.ln = nn.LayerNorm(embed)
        layers = []
        for _ in range(depth):
            attn = nn.Module()
            attn.norm = RMSNorm(embed)
            attn.to_qkv = nn.Linear(embed, heads * head_dim * 3, bias=False)
            attn.to_out = nn.Linear(heads * head_dim, embed, bias=False)
            ff = nn.Module()
            ff.net = nn.Sequential(RMSNorm(embed), nn.Linear(embed, mlp * 2, bias=False), nn.Identity(),
                                   nn.Linear(mlp, embed, bias=False))
            layers.append(nn.ModuleList([attn, ff]))
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(layers)


def _reve_lin(x, W, lora, key, scale):
    y = x @ W.t()
    if lora is not None:
        A, B = lora[key + ".A"], lora[key + ".B"]
        y = y + (x @ A.t() @ B.t()) * scale
    return y


def reve_features(base, eeg, pos, lora=None, scale=1.0):
    """eeg (B, C, T) normalised at 200 Hz; pos (C, 3) -> (B, C, P, E)."""
    patches = eeg.unfold(dimension=2, size=PATCH, step=PATCH - OVERLAP)
    B, C, P, _ = patches.shape
    p4 = add_time_patch(pos.expand(B, -1, -1), P)
    pos_embed = base.ln(fourier4d(p4, base.freqs, base.embed) + base.mlp4d(p4))
    E, H, D = base.embed, base.heads, base.head_dim
    x = base.to_patch_embedding(patches).reshape(B, C * P, E) + pos_embed
    for i, (attn, ff) in enumerate(base.transformer.layers):
        k = f"enc.transformer.layers.{i}"
        h = attn.norm(x)
        qkv = _reve_lin(h, attn.to_qkv.weight, lora, f"{k}.0.to_qkv", scale)
        q, kk, v = (t.reshape(B, -1, H, D).transpose(1, 2) for t in qkv.chunk(3, dim=-1))
        o = F.scaled_dot_product_attention(q, kk, v).transpose(1, 2).reshape(B, -1, H * D)
        x = _reve_lin(o, attn.to_out.weight, lora, f"{k}.0.to_out", scale) + x
        h = ff.net[0](x)
        h = _reve_lin(h, ff.net[1].weight, lora, f"{k}.1.net.1", scale)
        a, gates = h.chunk(2, dim=-1)
        h = F.gelu(gates) * a
        x = _reve_lin(h, ff.net[3].weight, lora, f"{k}.1.net.3", scale) + x
    return x.reshape(B, C, P, E)


LORA_KEYS = ("0.to_qkv", "0.to_out", "1.net.1", "1.net.3")


def stack_loras(states):
    """Per-seed LoRA factors and heads stacked on a leading seed axis (for reve_features_multi)."""
    out = {}
    for k in states[0]:
        out[k] = torch.stack([st[k] for st in states])
    return out


def _reve_lin_multi(x, W, L, key, scale):
    """x (S, M, in): shared base weight W plus each seed's own LoRA delta."""
    y = x @ W.t()
    A, B = L[key + ".A"], L[key + ".B"]                                    # (S, r, in), (S, out, r)
    return y + torch.bmm(torch.bmm(x, A.transpose(1, 2)), B.transpose(1, 2)) * scale


def reve_features_multi(base, eeg, pos, L, scale):
    """reve_features() for all S LoRA seeds in one batched pass: the patch/position embedding is
    computed once and the S seed streams share every base matmul. eeg (B, C, T) ->
    (S, B, C, P, E)."""
    S = L["head.0.weight"].shape[0]
    patches = eeg.unfold(dimension=2, size=PATCH, step=PATCH - OVERLAP)
    B, C, P, _ = patches.shape
    p4 = add_time_patch(pos.expand(B, -1, -1), P)
    pos_embed = base.ln(fourier4d(p4, base.freqs, base.embed) + base.mlp4d(p4))
    E, H, D = base.embed, base.heads, base.head_dim
    x0 = base.to_patch_embedding(patches).reshape(B, C * P, E) + pos_embed
    N = C * P
    x = x0.reshape(1, B * N, E).expand(S, -1, -1).contiguous()              # (S, B*N, E)
    for i, (attn, ff) in enumerate(base.transformer.layers):
        k = f"enc.transformer.layers.{i}"
        h = attn.norm(x)
        qkv = _reve_lin_multi(h, attn.to_qkv.weight, L, f"{k}.0.to_qkv", scale)
        q, kk, v = (t.reshape(S * B, N, H, D).transpose(1, 2) for t in qkv.chunk(3, dim=-1))
        o = F.scaled_dot_product_attention(q, kk, v).transpose(1, 2).reshape(S, B * N, H * D)
        x = _reve_lin_multi(o, attn.to_out.weight, L, f"{k}.0.to_out", scale) + x
        h = ff.net[0](x)
        h = _reve_lin_multi(h, ff.net[1].weight, L, f"{k}.1.net.1", scale)
        a, gates = h.chunk(2, dim=-1)
        h = F.gelu(gates) * a
        x = _reve_lin_multi(h, ff.net[3].weight, L, f"{k}.1.net.3", scale) + x
    return x.reshape(S, B, C, P, E)


def reve_head_forward_multi(L, f):
    """reve_head_forward for every seed: f (S, B, C, P, E) -> (S, B, 3)."""
    h = F.layer_norm(f.mean(3), (f.shape[-1],), eps=1e-5) * L["head.0.weight"][:, None, None] + L["head.0.bias"][:, None, None]
    h = F.gelu(torch.einsum("sbce,sde->sbcd", h, L["head.1.weight"]) + L["head.1.bias"][:, None, None])
    return torch.einsum("sbf,skf->sbk", h.flatten(2), L["head.5.weight"]) + L["head.5.bias"][:, None]


def reve_head_forward(st, f):
    """Spatial head of track2.deep_reve.ReveClf (eval mode)."""
    h = F.layer_norm(f.mean(2), (f.shape[-1],), st["head.0.weight"], st["head.0.bias"], 1e-5)
    h = F.gelu(h @ st["head.1.weight"].t() + st["head.1.bias"])
    return h.flatten(1) @ st["head.5.weight"].t() + st["head.5.bias"]


# ---------------------------------------------------------------- preprocessing


def to_reve(a):
    """(B, C, 480) aligned float32 -> (B, C, 800) resampled, z-scored, clamped."""
    X = F.interpolate(torch.as_tensor(a), size=SF_REVE_N, mode="linear", align_corners=False)
    X = (X - X.mean(-1, keepdim=True)) / X.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return X.clamp(-15, 15).float()


# ---------------------------------------------------------------- branch
class ReveBranch:
    def __init__(self, blob_path, base_path=None, n_crops=1, device="cpu", fuse=True):
        blob = torch.load(blob_path, map_location="cpu", weights_only=False)
        cfg = blob["cfg"]
        assert cfg.get("mode", "lora") == "lora", "only LoRA blobs are supported"
        self.k0 = float(cfg.get("k0", 2.))
        self.scale = float(cfg.get("alpha", 16)) / float(cfg.get("rank", 8))
        self.prior = np.asarray(blob["prior"], np.float64)
        self.ch_names = list(blob["ch_names"])
        self.pos = (torch.as_tensor(blob["positions"], dtype=torch.float32) if "positions" in blob
                    else positions_for(self.ch_names))
        self.states = [{k: v.float() for k, v in st.items()} for st in blob["states"]]
        from safetensors.torch import load_file
        self.repo = str(cfg.get("base", "brain-bzh/reve-base"))
        sd = {k: v.float() for k, v in load_file(find_base_weights(base_path, self.repo)).items()}  # fp16 files upcast
        size = dict(REVE_SIZES.get(self.repo, REVE_SIZES["brain-bzh/reve-base"]))
        size.update(embed=sd["to_patch_embedding.0.weight"].shape[0],
                    depth=len({k.split(".")[2] for k in sd if k.startswith("transformer.layers.")}),
                    heads=sd["transformer.layers.0.0.to_qkv.weight"].shape[0] // (3 * size["head_dim"]))
        self.base = ReveBase(**size)
        missing, unexpected = self.base.load_state_dict(sd, strict=False)
        missing = [m for m in missing if "net.2" not in m]
        if missing:
            raise RuntimeError(f"base weights missing {missing[:5]}")
        self.base.eval().requires_grad_(False)
        self.device = torch.device(device)
        self.base.to(self.device)
        self.pos = self.pos.to(self.device)
        self.states = [{k: v.to(self.device) for k, v in st.items()} for st in self.states]
        self.stacked = stack_loras(self.states) if fuse else None
        self.offsets = REVE_OFFSETS[n_crops]
        self.reset_state()

    def reset_state(self):
        self.S, self.n = self.k0 * self.prior, self.k0

    def align(self, x):
        x = np.asarray(x, np.float64)
        x = x - x.mean(-1, keepdims=True)
        self.S = self.S + x @ x.T / x.shape[-1]
        self.n += 1
        return (_inv_sqrt(self.S / self.n) @ x).astype(np.float32)

    @torch.inference_mode()
    def logits_aligned(self, a, offsets=None):
        """a: (B, 41, 480) EA-aligned windows -> (B, 3) logits averaged over crops and seeds."""
        xb = to_reve(a).to(self.device)
        offs = offsets or self.offsets
        crops = torch.cat([xb[..., o:o + REVE_CROP] for o in offs])
        if self.stacked is not None:
            lg = reve_head_forward_multi(self.stacked, reve_features_multi(self.base, crops, self.pos, self.stacked, self.scale))
            return lg.reshape(len(self.states), len(offs), len(a), 3).mean(1).mean(0)
        out = 0.
        for st in self.states:
            lg = reve_head_forward(st, reve_features(self.base, crops, self.pos, st, self.scale))
            out = out + lg.reshape(len(offs), len(a), 3).mean(0)
        return out / len(self.states)

    def step(self, x):
        """x: (41, 480) microvolt window in checkpoint channel order -> probs (3,)."""
        a = self.align(x)[None]
        return torch.softmax(self.logits_aligned(a)[0], -1).cpu().numpy().astype(np.float64)

    @torch.inference_mode()
    def probs_stacked(self, a, stacks, wts):
        """v13 personal path: a (1, 41, 480) aligned window, stacks = per-person stacked LoRA seeds (same
        encoder), wts = mixing weights -> sum_k wts[k] * softmax(mean logits over crops and seeds of stack k)."""
        xb = to_reve(a).to(self.device)
        crops = torch.cat([xb[..., o:o + REVE_CROP] for o in self.offsets])
        out = 0.
        for wk, L in zip(wts, stacks):
            lg = reve_head_forward_multi(L, reve_features_multi(self.base, crops, self.pos, L, self.scale)).float()
            lg = lg.reshape(lg.shape[0], len(self.offsets), len(a), 3).mean(1).mean(0)
            out = out + wk * torch.softmax(lg[0], -1).cpu().numpy().astype(np.float64)
        return out


# ------------------------------------------------------------------ v15 person-conditioned branches (opt-in "pcond2")
# Person-conditioned ShallowNet, FBCNet, InceptionMI and REVE-LoRA (track2/v15_core.py, reports/track2/v15.md), file
# pcond.pt in format pcond-plain-v2 (track2/v15_final.py export). One causal EA (prior and k0 from the file) feeds all
# four networks. Per network and seed: trunk features f of the window's crops; optional causal feature re-centring
# (variant "frc": f - (mu_t - mu_train), mu_t the stream's running mean of the crop-mean features with prior mu_train
# of weight frc_k0); shared head, all person heads and the person classifier (always on the plain f) via
# pcond_heads; per seed the softmax of the crop-mean logits, then the seed mean. Routing: ShallowNet and FBCNet by
# their own person evidence (as PCondBranch), InceptionMI and REVE by the summed ShallowNet + FBCNet evidence
# ("SF"); output (1 - g) shared + g sum_sel post_p person_p as in PCondBranch.
def _bn_plain(h, d, eps):
    return F.batch_norm(h, d["bn_mean"], d["bn_var"], d["bn_w"], d["bn_b"], False, 0.0, eps)


def shallow_features_bn(q, x, bn=None):
    """shallow_features_fused with a replaceable BatchNorm bn(h, q, eps) (v15 adabn); bn None = plain."""
    bn = bn or _bn_plain
    S = q["S"]
    h = x.unsqueeze(1).transpose(2, 3)
    h = F.conv2d(h, q["conv_time_w"], q["conv_time_b"])
    h = F.conv2d(h, q["conv_spat_w"], groups=S)
    h = bn(h, q, 1e-5)
    h = F.avg_pool2d(h * h, (36, 1), (7, 1))
    h = torch.log(torch.clamp(h, min=1e-6))
    return h[..., 0].reshape(len(x), S, -1, h.shape[2])


def fbcnet_features_bn(q, x, spectra, bn=None):
    """fbcnet_features_fused with a replaceable BatchNorm (v15 adabn); bn None = plain."""
    bn = bn or _bn_plain
    B, C, T = x.shape
    S, nb = q["S"], q["nb"]
    out = []
    for h, H in zip(q["fir"], spectra):
        n = T + h.shape[-1] - 1
        full = torch.fft.irfft(torch.fft.rfft(x, n=n)[:, None] * H[None, :, None], n=n)
        start = (n - T) // 2
        out.append(full[..., start:start + T])
    if q["shared"]:
        bands, groups = torch.cat(out, 1), nb
    else:
        bands, groups = torch.stack(out, 2).reshape(B, S * nb, C, T), S * nb
    y = F.conv2d(bands, q["conv_w"], q["conv_b"], groups=groups)
    y = bn(y, q, q["bn_eps"])
    y = F.silu(y)
    s = q["stride_factor"]
    pad = (s - T % s) % s
    if pad:
        y = F.pad(y, (0, pad))
    y = y.reshape(B, y.shape[1], s, (T + pad) // s)
    y = torch.log(torch.clamp(torch.var(y, dim=3), 1e-6, 1e6))
    if q["shared"]:
        y = y.reshape(B, nb, S, q["m"], s).transpose(1, 2)
    return y.reshape(B, S, -1)


def _inc_module_bn(d, x, ku, groups, bn):
    S = d["S"]
    b = F.conv2d(x, d["bott_w"], d["bott_b"], groups=groups)
    outs = [F.conv2d(b, w, bb, padding="same", groups=S) for w, bb in zip(d["conv_w"], d["conv_b"])]
    p = F.max_pool2d(x, (1, ku), stride=1, padding=(0, ku // 2))
    p = F.conv2d(p, d["pool_w"], d["pool_b"], groups=groups)[..., :outs[0].shape[-1]]
    outs.append(p)
    B, _, _, T = outs[0].shape
    h = torch.stack(outs, 1)
    h = h.reshape(B, len(outs), S, -1, 1, T).transpose(1, 2).reshape(B, -1, 1, T)
    return F.relu(bn(h, d, d["bn_eps"]))


def inception_features_fused(q, x, bn=None):
    """As inception_logits_fused up to the classifier: (B, S, F) pooled features of every seed (bn as above)."""
    bn = bn or _bn_plain
    S, ku = q["S"], q["kernel_unit"]
    res = lambda d, h, g: F.relu(bn(F.conv2d(h, d["conv_w"], d["conv_b"], groups=g), d, d["bn_eps"]))
    h0 = x.unsqueeze(2)
    res1 = res(q["res"][0], h0, 1)
    out = _inc_module_bn(q["mods"][0], h0, ku, 1, bn)
    for d in q["mods"][1:3]:
        out = _inc_module_bn(d, out, ku, S, bn)
    out = out + res1
    res2 = res(q["res"][1], out, S)
    for d in q["mods"][3:]:
        out = _inc_module_bn(d, out, ku, S, bn)
    out = res2 + out
    out = F.avg_pool2d(out, (1, q["n_times"])).flatten(1)
    return out.reshape(len(x), S, -1)


def reve_pcond_features(L, f):
    """REVE spatial head up to its last linear layer, every seed: f (S, B, C, P, E) -> (B, S, C*proj)."""
    h = F.layer_norm(f.mean(3), (f.shape[-1],), eps=1e-5) * L["head.0.weight"][:, None, None] + L["head.0.bias"][:, None, None]
    h = F.gelu(torch.einsum("sbce,sde->sbcd", h, L["head.1.weight"]) + L["head.1.bias"][:, None, None])
    return h.flatten(2).transpose(0, 1)


class PCond2Branch:
    """v15: person-conditioned S / F / I / R (pcond.pt format pcond-plain-v2). Per-stream state: one EA, the person
    evidence of S, F and SF, and the feature means of the frc networks. Weights are shared by the stream copies."""

    def __init__(self, path, device="cpu", reve=None):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("format") != "pcond-plain-v2":
            raise ValueError("pcond2: pcond.pt must be format pcond-plain-v2 (track2/v15_final.py export)")
        self.k0, self.prior = float(blob["k0"]), np.asarray(blob["prior"], np.float64)
        self.crop, self.offsets = int(blob["crop"]), tuple(int(o) for o in blob["offsets"])
        self.reve_offsets = tuple(int(o) for o in blob["reve_offsets"])
        self.decay, self.g0, self.g_pow, self.prune = (float(blob[k]) for k in ("decay", "g0", "g_pow", "prune"))
        self.frc_k0, self.bn_k0 = float(blob["frc_k0"]), float(blob.get("adabn_k0", blob["frc_k0"]))
        self.device = torch.device(device)
        dev = lambda d: {k: v.to(self.device) for k, v in d.items()}
        mv = lambda v: (v.float().to(self.device) if torch.is_tensor(v) else [mv(t) for t in v] if isinstance(v, list)
                        else {k: mv(t) for k, t in v.items()} if isinstance(v, dict) else v)
        br = blob["branches"]
        self.keys = [k for k in ("S", "F", "I", "R") if k in br]
        if not {"S", "F"} <= set(self.keys):
            raise ValueError("pcond2 needs the ShallowNet and FBCNet networks (their person evidence routes I and R)")
        w = {}
        for k in self.keys:
            b = br[k]
            w[k] = dict(heads=dev(b["heads"]), mu=b["mu"].float().to(self.device), variant=str(b["variant"]))
            if w[k]["variant"] not in (("plain", "frc") if k == "R" else ("plain", "frc", "adabn", "adabn_frc")):
                raise ValueError(f"pcond2: unknown variant {w[k]['variant']!r} for {k}")
        w["S"]["q"] = fuse_shallow(dev(br["S"]["trunk"]))
        fq = fuse_seeds([mv(p) for p in br["F"]["plain"]])
        if fq is None:
            raise ValueError("pcond2: FBCNet seeds cannot be fused")
        w["F"]["q"], w["F"]["spectra"] = fq, {}
        if "I" in br:
            w["I"]["q"] = mv(fuse_inception(br["I"]["plain"]))
        if "R" in br:
            if reve is None:
                raise ValueError("pcond2: the REVE network needs the general REVE branch (encoder weights)")
            if not np.allclose(np.asarray(br["R"]["prior"], np.float64), self.prior) or \
                    float(br["R"]["scale"]) != reve.scale:
                raise ValueError("pcond2: REVE network differs from the shared EA prior or the LoRA scale")
            w["R"]["L"] = stack_loras([{k: v.float().to(self.device) for k, v in st.items()} for st in br["R"]["states"]])
            w["R"]["reve"] = reve       # read-only encoder of the general REVE branch, shared like the weights
        self.w = _Shared(w)
        self.P = int(br["S"]["heads"]["gamma"].shape[1])
        self.people = [str(p) for p in blob["people"]]
        self.reset_state()

    def reset_state(self):
        self.A, self.n = self.k0 * self.prior, self.k0
        self.E = {"S": np.zeros(self.P), "F": np.zeros(self.P), "SF": np.zeros(self.P)}
        self.fsum = {k: 0. for k in self.keys}
        self.bnsum = {k: {} for k in self.keys}
        self.fn = 0
        self.a = None

    def align(self, x):
        """Advance the shared causal EA with one window; later calls of this window reuse it."""
        x = np.asarray(x, np.float64)
        x = x - x.mean(-1, keepdims=True)
        self.A = self.A + x @ x.T / x.shape[-1]
        self.n += 1
        self.fn += 1
        self.a = (_inv_sqrt(self.A / self.n) @ x).astype(np.float32)
        self.lp = {}
        return self.a

    def _route(self, key, lp):
        self.E[key] = self.decay * self.E[key] + lp
        post = np.exp(self.E[key] - self.E[key].max())
        return post / post.sum()

    def _gate(self, post):
        return float(np.clip((post.max() - self.g0) / (1. - self.g0), 0., 1.) ** self.g_pow)

    def _mix(self, shared, person, post):
        sh = torch.softmax(shared.mean(0), -1).mean(0).double().cpu().numpy()
        pe = torch.softmax(person.mean(0), -1).mean(0).double().cpu().numpy()
        keep = (post >= self.prune) | (post == post.max())
        pw = np.where(keep, post, 0.)
        pw = pw / pw.sum()
        g = self._gate(post)
        if getattr(self, "ext_gate", None) is not None:     # known4: only for a stream the recogniser accepts
            g = g * self.ext_gate
        return (1. - g) * sh + g * (pw @ pe)

    def _bn(self, k):
        """BatchNorm of network k: plain, or (variant adabn*) causal stream statistics shrunk to the training ones
        with weight bn_k0 windows (v15_core.causal_bn)."""
        if not self.w.obj[k]["variant"].startswith("adabn"):
            return None
        st, K = self.bnsum[k], self.bn_k0

        def bn(h, d, eps):
            red = (0,) + tuple(range(2, h.dim()))
            m, s2 = h.mean(red).double(), (h * h).mean(red).double()
            a, b = st.get(id(d), (0., 0.))
            st[id(d)] = (a + m, b + s2)
            mu0 = d["bn_mean"].double()
            mu = (K * mu0 + st[id(d)][0]) / (K + self.fn)
            var = ((K * (d["bn_var"].double() + mu0 ** 2) + st[id(d)][1]) / (K + self.fn) - mu ** 2).clamp_min(0)
            return F.batch_norm(h, mu.float(), var.float(), d["bn_w"], d["bn_b"], False, 0.0, eps)
        return bn

    def _heads(self, k, f, f_id=None):
        """f (n_crops, S, C, R) -> (shared, person, id) via pcond_heads, with frc on shared/person; the person
        classifier reads f_id (the plain trunk's features) when given."""
        W = self.w.obj[k]
        sh, pe, idl = pcond_heads(W["heads"], f)
        if f_id is not None:
            idl = pcond_heads(W["heads"], f_id)[2]
        if W["variant"].endswith("frc"):
            fw = f.mean(0).reshape(f.shape[1], -1).double()
            self.fsum[k] = self.fsum[k] + fw
            mu = W["mu"].double()
            mut = (self.frc_k0 * mu + self.fsum[k]) / (self.frc_k0 + self.fn)
            fa = f - (mut - mu).float().reshape(f.shape[1:])[None]
            sh, pe, _ = pcond_heads(W["heads"], fa)
        return sh, pe, idl

    @torch.inference_mode()
    def step_sf(self):
        """ShallowNet and FBCNet on the aligned window -> (pS, pF); also the SF evidence for I and R."""
        w = self.w.obj
        xa = torch.as_tensor(self.a)[None].to(self.device)
        crops = torch.cat([xa[..., o:o + self.crop] for o in self.offsets])
        out = {}
        T = crops.shape[-1]
        if T not in w["F"]["spectra"]:
            w["F"]["spectra"][T] = [torch.fft.rfft(h, n=T + h.shape[-1] - 1) for h in w["F"]["q"]["fir"]]
        feats = {"S": lambda bn: shallow_features_bn(w["S"]["q"], crops, bn),
                 "F": lambda bn: fbcnet_features_bn(w["F"]["q"], crops, w["F"]["spectra"][T], bn)[..., None]}
        lps = 0.
        for k in ("S", "F"):
            bn = self._bn(k)
            f = feats[k](bn)
            sh, pe, idl = self._heads(k, f, feats[k](None) if bn is not None else None)
            lp = idl.mean(0).mean(0).double().cpu().numpy()
            lps = lps + lp
            out[k] = self._mix(sh, pe, self._route(k, lp))
        self.post_sf = self._route("SF", lps)
        self.g_sf = self._gate(self.post_sf)
        return out["S"], out["F"]

    @torch.inference_mode()
    def step_inc(self):
        w = self.w.obj
        xa = torch.as_tensor(self.a)[None].to(self.device)
        crops = torch.cat([xa[..., o:o + self.crop] for o in self.offsets])
        f = inception_features_fused(w["I"]["q"], crops, self._bn("I"))[..., None]
        sh, pe, _ = self._heads("I", f)
        return self._mix(sh, pe, self.post_sf)

    @torch.inference_mode()
    def step_reve(self, bf16=False):
        r, L = self.w.obj["R"]["reve"], self.w.obj["R"]["L"]
        xb = to_reve(self.a[None]).to(self.device)
        crops = torch.cat([xb[..., o:o + REVE_CROP] for o in self.reve_offsets])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and self.device.type == "cuda"):
            f = reve_pcond_features(L, reve_features_multi(r.base, crops, r.pos, L, r.scale))
        sh, pe, _ = self._heads("R", f.float()[..., None])
        return self._mix(sh, pe, self.post_sf)


# ------------------------------------------------------------------ model
POP_T, POP_CROP, POP_SEG, POP_STEP = 480, 440, 4, 6


# Three-stream population model (track2/pop_net.py; plain inference copied from track2/pop_plain.py, which holds the
# export and the verification against the training modules). In the package it is the TEACHER of the in-session head
# for people the router does not recognise (reports/track2/insession-teacher-gated2.json).
class PopBranch:
    """tri3 seed ensemble on one window at a time. step(x_aligned) expects the EA-whitened window with
    its channel means kept (see the module docstring); step_raw(x) does the causal EA itself."""

    def __init__(self, path, device="cpu"):
        b = torch.load(path, map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.seeds = b["seeds"].tolist()
        self.offsets = b["offsets"].tolist()
        self.ea_prior, self.ea_k0 = b["ea_prior"].numpy().astype(np.float64), float(b["ea_k0"])
        self.reset_state()
        for k, v in b.items():
            if v.dtype == torch.float32:
                setattr(self, k, v.to(self.device))
        self.S = len(self.seeds)
        self.wsum = float(self.stream_w.sum())

    def reset_state(self):
        """New session stream: resets the causal EA used by step_raw (step itself is stateless)."""
        self.ea_S, self.ea_n = self.ea_k0 * self.ea_prior, self.ea_k0

    def step_raw(self, x):
        """x: raw (41, 480) microvolt window of the current stream."""
        x = np.asarray(x, np.float64)
        xd = x - x.mean(-1, keepdims=True)
        self.ea_S = self.ea_S + xd @ xd.T / xd.shape[-1]
        self.ea_n += 1
        return self.step((_inv_sqrt(self.ea_S / self.ea_n) @ x).astype(np.float32))

    @torch.inference_mode()
    def step(self, x_aligned):
        S = self.S
        x = torch.as_tensor(np.asarray(x_aligned, np.float32), device=self.device)       # (41, 480)
        Xf = torch.fft.rfft(x, dim=-1)
        # osc
        xb = torch.fft.irfft(Xf[None] * self.fb[:, None, :], n=POP_T, dim=-1)                 # (9, 41, 480)
        h = torch.bmm(self.osc_w, xb)                                                     # (9, S*32, 480)
        nb, m = h.shape[0], h.shape[1] // S
        h = h.reshape(nb, S, m, POP_T).permute(1, 0, 2, 3).reshape(S, nb * m, POP_T) + self.osc_b[:, :, None]
        h = F.silu(h)
        hc = torch.stack([h[:, :, o:o + POP_CROP] for o in self.offsets])                     # (3, S, 288, 440)
        f = torch.log(torch.clamp(hc.reshape(len(self.offsets), S, nb * m, POP_SEG, POP_CROP // POP_SEG).var(-1), 1e-6, 1e6))
        f_osc = f.reshape(len(self.offsets), S, -1).mean(0)
        z_osc = (torch.einsum("csf,skf->csk", f.reshape(len(self.offsets), S, -1), self.osc_head_w)).mean(0) + self.osc_head_b
        # sh
        x0 = x - x.mean(-1, keepdim=True)
        g = F.conv1d(x0[None], self.sh_w, self.sh_b)[0]                                   # (S*40, 468)
        L = POP_CROP - self.sh_w.shape[-1] + 1
        gc = torch.stack([g[:, o:o + L] for o in self.offsets])                           # (3, S*40, 428)
        f = torch.log(torch.clamp(F.avg_pool1d(gc * gc, 36, 7), min=1e-6))                # (3, S*40, 57)
        f_sh = f.reshape(len(self.offsets), S, -1).mean(0)
        z_sh = torch.einsum("csf,skf->csk", f.reshape(len(self.offsets), S, -1), self.sh_head_w).mean(0) + self.sh_head_b
        # slow
        xs = torch.fft.irfft(Xf * self.lp, n=POP_T, dim=-1)[:, ::POP_STEP]                        # (41, 80)
        f = F.avg_pool1d(torch.matmul(self.slow_w, xs) + self.slow_b[:, :, None], 2)      # (S, 16, 40)
        z_slow = torch.einsum("sf,skf->sk", f.reshape(S, -1), self.slow_head_w) + self.slow_head_b
        p = [torch.softmax(z, -1) for z in (z_osc, z_sh, z_slow)]
        fused = sum(w * q for w, q in zip(self.stream_w, p)) / self.wsum
        out = torch.stack([q.mean(0) for q in p] + [fused.mean(0)]).cpu().numpy()
        # inputs of the three stream heads (crop means, seeds concatenated): the views of the x heads (RobustHeadsX)
        self.feats = dict(osc=f_osc.flatten().cpu().numpy(), sh=f_sh.flatten().cpu().numpy(),
                          slow=f.reshape(S, -1).flatten().cpu().numpy())
        return dict(osc=out[0], sh=out[1], slow=out[2], fused=out[3])


AUG_BANDS, AUG_LAGS = ((4., 8.), (8., 13.), (13., 30.)), (15, 8, 3)


def aug_covs(X, sfreq):
    """Delay-embedded band covariances (n, 3, 2c, 2c): per band, [x(t); x(t + lag)] with the lag about a quarter
    period, OAS-shrunk exactly like band_covs (reports/track2/insession-search-r3.json, feature "A")."""
    X = np.asarray(X, np.float64)
    n, c, _ = X.shape
    cc = 2 * c
    eye = np.eye(cc)
    out = np.empty((n, len(AUG_BANDS), cc, cc))
    for b, (band, lag) in enumerate(zip(AUG_BANDS, AUG_LAGS)):
        f = filtfilt(X, band, sfreq)
        f = np.concatenate([f[..., :-lag], f[..., lag:]], 1)
        f = f - f.mean(-1, keepdims=True)
        tt = f.shape[-1]
        S = f @ f.swapaxes(-1, -2) / tt
        mu = np.trace(S, axis1=-2, axis2=-1) / cc
        alpha = np.mean(S ** 2, axis=(-2, -1))
        den = (tt + 1.) * (alpha - mu ** 2 / cc)
        shr = np.where(den > 0, np.minimum((alpha + mu ** 2) / np.maximum(den, 1e-300), 1.), 1.)
        Cm = (1. - shr)[:, None, None] * S + (shr * mu)[:, None, None] * eye
        out[:, b] = Cm + (1e-8 * np.maximum(mu, 1e-30))[:, None, None] * eye
    return out


def _tri_mask(dim, n_bands, part):
    """Index mask of the diagonal / off-diagonal entries of a view made of n_bands upper triangles."""
    if part == "all":
        return None
    nb = int(n_bands)
    c = int(round((np.sqrt(8. * dim / nb + 1.) - 1.) / 2.))
    if nb * c * (c + 1) // 2 != dim:
        raise ValueError(f"insession: view of size {dim} is not {nb} bands of upper triangles")
    iu = np.triu_indices(c)
    diag = np.tile(iu[0] == iu[1], nb)
    return diag if part == "diag" else ~diag


class _KernelHead:
    """One soft-label kernel-ridge head on a block of a view (see InSessionHead)."""

    def __init__(self, lam, gamma, beta, min_n, sinkhorn, cap=256):
        self.lam, self.gamma, self.beta, self.min_n, self.sinkhorn = lam, gamma, beta, min_n, sinkhorn
        self.Z, self.G, self.t = [], np.zeros((cap, cap)), 0

    def step(self, z, P_past, K):
        t = self.t
        g = np.array([zz @ z for zz in self.Z]) if t else np.zeros(0)
        H = np.full(K, 1. / K)
        if t >= self.min_n:
            Gp = self.G[:t, :t]
            m0, mm = Gp.mean(0), Gp.mean()
            Kc = Gp - m0 - m0[:, None] + mm
            sc = np.trace(Kc) / t
            if sc > 1e-12:
                Kc = Kc / sc
                q = np.maximum(P_past, 1e-6) ** self.gamma
                q /= q.sum(1, keepdims=True)
                for _ in range(self.sinkhorn):
                    q = q / q.sum(0, keepdims=True) * (t / K)
                    q = q / q.sum(1, keepdims=True)
                A = np.linalg.solve(Kc + self.lam * np.eye(t), q - q.mean(0))
                s = ((g - m0 - g.mean() + mm) / sc) @ A
                e = np.exp(self.beta * (s - s.max()))
                H = e / e.sum()
        if t + 1 > len(self.G):
            G2 = np.zeros((2 * len(self.G),) * 2)
            G2[:t, :t] = self.G[:t, :t]
            self.G = G2
        self.G[t, :t] = g
        self.G[:t, t] = g
        self.G[t, t] = z @ z
        self.Z.append(z)
        self.t += 1
        return H


class InSessionHead:
    """Label-free in-session head (reports/track2/insession-search.json and -r2.json; references:
    track2/insession_stream.py, insession_stream2.py).

    Per stream it keeps the (causally re-centred, training-scaled) vectors of one tangent-space view for the
    earlier windows and the package's own balanced posteriors for them. For window t >= min_n each head fits
    a kernel-ridge classifier on the earlier windows with class-balanced soft targets (posterior ** gamma,
    Sinkhorn to equal class mass) and scores the current window: H = softmax(beta * score). The package
    output is multiplied by prod_b H_b ** (alpha_b * min(1, t / t_full)). cfg "heads" lists the blocks
    (part "all", "offdiag" = cross-channel tangent entries, "diag" = per-channel entries; each with lam and
    alpha); absent, one head on the whole view with cfg lam / alpha. No labels, no metadata, no run
    boundaries; opt-in through cfg "insession" (absent in every package up to gated-v15-cal)."""

    def __init__(self, cfg, dim=None, n_bands=None):
        gamma, beta = float(cfg.get("gamma", 4.0)), float(cfg.get("beta", 3.0))
        min_n, sink = int(cfg.get("min_n", 12)), int(cfg.get("sinkhorn", 8))
        self.t_full = float(cfg.get("t_full", 90.0))
        specs = cfg.get("heads") or [dict(part="all", lam=cfg.get("lam", 0.1), alpha=cfg.get("alpha", 0.75))]
        self.heads = []
        for h in specs:
            mask = _tri_mask(dim, n_bands, h.get("part", "all"))
            self.heads.append((mask, float(h["alpha"]),
                               _KernelHead(float(h["lam"]), gamma, beta, min_n, sink)))
        self.P, self.t = [], 0

    def step(self, z, p_bal, scale=1.):
        """z: (d,) view vector of the current window; p_bal: (K,) teacher posterior for this window (the
        package's own balanced posterior, or the gated teacher); scale multiplies every exponent.
        Returns the log multiplier (K,) for the package's blended output."""
        z = np.asarray(z, np.float64)
        K = len(p_bal)
        Pp = np.array(self.P) if self.P else np.zeros((0, K))
        r = scale * min(1., self.t / self.t_full)
        out = np.zeros(K)
        for mask, alpha, head in self.heads:
            H = head.step(z if mask is None else z[mask], Pp, K)
            out += alpha * r * np.log(np.maximum(H, 1e-9))
        self.P.append(np.asarray(p_bal, np.float64))
        self.t += 1
        return out


class CoTaughtHeads:
    """Co-taught in-session heads with an external teacher (reports/track2/insession-search-r3.json; references:
    track2/insession_stream3.py, insession_stream5_var.py). Per window: g = clip((running mean of the recognition
    gate - g_lo) / g_width, 0, 1); teacher T = (1 - g) * population-model posterior + g * package posterior (both
    balanced). Every head (kernel ridge on one block of one view, class-balanced soft targets) is fitted twice on
    one factorisation: on T, and on T times the OTHER heads' first-round outputs (the package is left out of what
    the heads teach each other). Output multiplier: prod_j H2_j ** (a_j * ramp * (1 - shrink_j * g)). A head with
    "known": "off" acts for strangers only: shrink 1, and it teaches the other heads in proportion to (1 - g)."""

    def __init__(self, cfg, heads, cap=256):
        """heads: list of (view name, mask or None, cfg dict of the head)."""
        self.gamma, self.beta = float(cfg.get("gamma", 4.0)), float(cfg.get("beta", 3.0))
        self.min_n, self.sink, self.t_full = int(cfg.get("min_n", 12)), int(cfg.get("sinkhorn", 8)), float(cfg.get("t_full", 90.0))
        shrink = float(cfg.get("known_shrink", 0.5))
        self.g_lo, self.g_width = float(cfg.get("gate_lo", 0.3)), float(cfg.get("gate_width", 0.4))
        self.spec = [(view, mask, float(h["lam"]), float(h["alpha"]), 1. if h.get("known") == "off" else shrink,
                      h.get("known") == "off") for view, mask, h in heads]
        self.Z = [[] for _ in self.spec]
        self.G = [np.zeros((cap, cap)) for _ in self.spec]
        self.T, self.T2 = [], [[] for _ in self.spec]
        self.t, self.gsum = 0, 0.

    def _targets(self, P, K):
        q = np.maximum(P, 1e-6) ** self.gamma
        q /= q.sum(1, keepdims=True)
        n = len(q)
        for _ in range(self.sink):
            q = q / q.sum(0, keepdims=True) * (n / K)
            q = q / q.sum(1, keepdims=True)
        return q - q.mean(0)

    def step(self, feats, p_bal, t_pop, gate_raw):
        """feats: {view: (d,) vector}; p_bal: package posterior after balancing (sums to 1); t_pop: the
        population model's balanced posterior; gate_raw: this window's recognition gate in [0, 1].
        Returns the log multiplier (K,) for the package's blended output."""
        K, t = len(p_bal), self.t
        self.gsum += gate_raw
        g = float(np.clip((self.gsum / (t + 1) - self.g_lo) / self.g_width, 0., 1.))
        Tt = (1. - g) * t_pop + g * p_bal
        r = min(1., t / self.t_full)
        H1, H2 = [], []
        q1 = self._targets(np.array(self.T), K) if t >= self.min_n else None
        for j, (view, mask, lam, a, sh, off) in enumerate(self.spec):
            z = np.asarray(feats[view], np.float64)
            zj = z if mask is None else z[mask]
            Gv = self.G[j]
            gk = np.array([zz @ zj for zz in self.Z[j]]) if t else np.zeros(0)
            h1 = h2 = np.full(K, 1. / K)
            if t >= self.min_n:
                Gp = Gv[:t, :t]
                m0, mm = Gp.mean(0), Gp.mean()
                Kc = Gp - m0 - m0[:, None] + mm
                sc = np.trace(Kc) / t
                if sc > 1e-12:
                    A = np.linalg.solve(Kc / sc + lam * np.eye(t), np.hstack([q1, self._targets(np.array(self.T2[j]), K)]))
                    s = ((gk - m0 - gk.mean() + mm) / sc) @ A
                    e1, e2 = np.exp(self.beta * (s[:K] - s[:K].max())), np.exp(self.beta * (s[K:] - s[K:].max()))
                    h1, h2 = e1 / e1.sum(), e2 / e2.sum()
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2)
                G2[:t, :t] = Gv[:t, :t]
                self.G[j] = Gv = G2
            Gv[t, :t] = gk
            Gv[:t, t] = gk
            Gv[t, t] = zj @ zj
            self.Z[j].append(zj)
            H1.append(h1)
            H2.append(h2)
        L1 = [a * r * ((1. - g) if off else 1.) * np.log(np.maximum(h, 1e-9))
              for (_, _, _, a, _, off), h in zip(self.spec, H1)]
        tot = sum(L1)
        for j in range(len(self.spec)):
            lp = np.log(Tt) + tot - L1[j]
            e = np.exp(lp - lp.max())
            self.T2[j].append(e / e.sum())
        self.T.append(Tt)
        self.t += 1
        return sum(a * r * (1. - sh * g) * np.log(np.maximum(h, 1e-9))
                   for (_, _, _, a, sh, _), h in zip(self.spec, H2))


STATE_BAND = ((38., 58.),)


class RobustHeads:
    """Order-robust co-taught in-session heads (reports/track2/insession-search-r4.json; reference:
    track2/insession_stream4.py). Nothing uses the delivery index as time. Differences to CoTaughtHeads:
    the student views are not causally re-centred (x / sd; the kernel is centred on the delivered windows);
    every balancing step (population-model teacher, package posterior inside the gated teacher, final output)
    divides by the mean posterior over the K nearest previously delivered windows in a STATE space (38-58 Hz
    tangent vector: it identifies the run a window comes from and carries almost no class information) instead
    of the most recent windows. step() returns the final posterior; no running balance is applied afterwards."""

    def __init__(self, cfg, heads, cap=256):
        self.gamma, self.beta = float(cfg.get("gamma", 4.0)), float(cfg.get("beta", 3.0))
        self.min_n, self.sink, self.t_full = int(cfg.get("min_n", 12)), int(cfg.get("sinkhorn", 8)), float(cfg.get("t_full", 90.0))
        shrink = float(cfg.get("known_shrink", 0.5))
        self.g_lo, self.g_width = float(cfg.get("gate_lo", 0.3)), float(cfg.get("gate_width", 0.4))
        self.K, self.k0 = int(cfg.get("state_k", 10)), float(cfg.get("state_k0", 3.0))
        self.spec = [(view, mask, float(h["lam"]), float(h["alpha"]), 1. if h.get("known") == "off" else shrink,
                      h.get("known") == "off") for view, mask, h in heads]
        # optional order detector and soft switch (cfg "auto"; reference RobustHeadsAuto): for every delivered window,
        # the fraction of earlier windows closer to it than the window delivered just before it is uniform under an
        # exchangeable (random) delivery order; its accumulated z-score grows when delivery is coherent in time.
        # w = clip((z - z0) / (z1 - z0), 0, 1) weights the package's time-local running balance against the
        # state-local one in every balancing step.
        self.auto = bool(cfg.get("auto"))
        self.z0, self.z1, self.bal_step = float(cfg.get("z0", 2.0)), float(cfg.get("z1", 4.0)), float(cfg.get("auto_bal_step", 0.05))
        det = [(view, mask) for view, mask, h in heads if h.get("part") == "diag"]
        self.det = det[0] if det else None
        if self.auto and self.det is None:
            raise ValueError("insession.auto needs a head with part 'diag' (its features drive the order detector)")
        self.Sd, self.m, self.w, self.z, self.qtime, self.Dfeat, self.dd = 0., 0, 0., 0., {}, [], []
        self.Z = [[] for _ in self.spec]
        self.G = [np.zeros((cap, cap)) for _ in self.spec]
        self.S, self.ss = [], []
        self.T, self.T2 = [], [[] for _ in self.spec]
        self.raw_t, self.raw_p, self.mixed = [], [], []
        self.t, self.gsum = 0, 0.

    def _targets(self, P, K):
        q = np.maximum(P, 1e-6) ** self.gamma
        q /= q.sum(1, keepdims=True)
        n = len(q)
        for _ in range(self.sink):
            q = q / q.sum(0, keepdims=True) * (n / K)
            q = q / q.sum(1, keepdims=True)
        return q - q.mean(0)

    def _nb(self, s):
        if self.t <= self.K:
            return np.arange(self.t)
        D = np.array(self.ss) - 2. * (np.array(self.S) @ s)
        return np.argpartition(D, self.K - 1)[:self.K]

    def _bal(self, P, hist, nb, key=None):
        K = len(P)
        q = (self.k0 / K + P + (np.array(hist)[nb].sum(0) if len(nb) else 0.)) / (self.k0 + 1 + len(nb))
        if self.auto:
            qt = self.qtime.get(key, np.full(K, 1. / K))
            qt = qt + max(1. / (3. + self.t + 1), self.bal_step) * (P - qt)
            self.qtime[key] = qt
            q = self.w * qt + (1. - self.w) * q
        r = P / np.maximum(q, 1e-6)
        return r / r.sum()

    def _lsm(self, s):
        z = self.beta * s
        z = z - z.max()
        return z - np.log(np.exp(z).sum())

    def step(self, feats, state, p_pkg, t_pop, gate_raw):
        """feats: {view: un-centred vector / sd}; state: state vector; p_pkg: the package's blended output before
        balancing; t_pop: population-model posterior before balancing; gate_raw: recognition gate in [0, 1]."""
        t = self.t
        s = np.asarray(state, np.float64)
        p_pkg, t_pop = np.asarray(p_pkg, np.float64), np.asarray(t_pop, np.float64)
        K = len(p_pkg)
        if self.auto:
            zd = np.asarray(feats[self.det[0]], np.float64)[self.det[1]]
            if t >= 3:
                D = ((np.array(self.ss) + s @ s - 2. * (np.array(self.S) @ s)) / len(s)
                     + (np.array(self.dd) + zd @ zd - 2. * (np.array(self.Dfeat) @ zd)) / len(zd))
                self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.)
                self.m += 1
                self.z = self.Sd / np.sqrt(self.m / 12.)
                self.w = float(np.clip((self.z - self.z0) / (self.z1 - self.z0), 0., 1.))
            self.Dfeat.append(zd)
            self.dd.append(float(zd @ zd))
        nb = self._nb(s)
        tb, Pb = self._bal(t_pop, self.raw_t, nb, "t"), self._bal(p_pkg, self.raw_p, nb, "p")
        self.gsum += gate_raw
        g = float(np.clip((self.gsum / (t + 1) - self.g_lo) / self.g_width, 0., 1.))
        Tt = (1. - g) * tb + g * Pb
        r = min(1., t / self.t_full)
        fits = []
        H1 = [np.full(K, np.log(1. / K)) for _ in self.spec]
        q1 = self._targets(np.array(self.T), K) if t >= self.min_n else None
        for j, (view, mask, lam, a, sh, off) in enumerate(self.spec):
            z = np.asarray(feats[view], np.float64)
            zj = z if mask is None else z[mask]
            Gv = self.G[j]
            gk = np.array(self.Z[j]) @ zj if t else np.zeros(0)
            if t >= self.min_n:
                Gp = Gv[:t, :t]
                m0, mm = Gp.mean(0), Gp.mean()
                Kc = Gp - m0 - m0[:, None] + mm
                sc = np.trace(Kc) / t
                if sc > 1e-12:
                    kq = (gk - m0 - gk.mean() + mm) / sc
                    Mi = np.linalg.inv(Kc / sc + lam * np.eye(t))
                    fits.append((kq, Mi))
                    H1[j] = self._lsm(kq @ (Mi @ q1))
                else:   # every stored window identical in this view (flat or repeated input): the head abstains
                    fits.append(None)
            if t + 1 > len(Gv):
                G2 = np.zeros((2 * len(Gv),) * 2)
                G2[:t, :t] = Gv[:t, :t]
                self.G[j] = Gv = G2
            Gv[t, :t] = gk
            Gv[:t, t] = gk
            Gv[t, t] = zj @ zj
            self.Z[j].append(zj)
        lp = np.log(p_pkg)
        if t >= self.min_n:
            H2 = [np.full(K, np.log(1. / K)) if f is None else
                  self._lsm(f[0] @ (f[1] @ self._targets(np.array(self.T2[j]), K))) for j, f in enumerate(fits)]
            lp = lp + sum(a * r * (1. - sh * g) * H2[j] for j, (_, _, _, a, sh, _) in enumerate(self.spec))
            L1 = [a * r * ((1. - g) if off else 1.) * H1[j] for j, (_, _, _, a, _, off) in enumerate(self.spec)]
            tot = sum(L1)
            for j in range(len(self.spec)):
                l2 = np.log(Tt) + tot - L1[j]
                e = np.exp(l2 - l2.max())
                self.T2[j].append(e / e.sum())
        else:
            for j in range(len(self.spec)):
                self.T2[j].append(Tt)
        e = np.exp(lp - lp.max())
        pm = e / e.sum()
        out = self._bal(pm, self.mixed, nb, "m")
        self.T.append(Tt)
        self.raw_t.append(t_pop)
        self.raw_p.append(p_pkg)
        self.mixed.append(pm)
        self.S.append(s)
        self.ss.append(float(s @ s))
        self.t += 1
        return out


class RobustHeadsX(RobustHeads):
    """RobustHeads with the order detector plus (reports/track2/insession-search-r10.json; reference:
    track2/insession_stream8.py RobustHeadsX):
      x heads (cfg "xheads"): kernel-ridge heads on the inputs of the teacher network's three stream heads
        (PopBranch.feats), fitted on the earlier windows and multiplied into the output for unrecognised streams
        only. Their targets are the teacher times the leave-one-out consensus of the covariance heads under the
        current fit; they teach nobody. Views with norm "cz" are z-scored with running statistics of the stream.
      retro "gated": the teacher target of every earlier window is re-balanced over its nearest windows among ALL
        delivered windows, blended with the target made at arrival by the order detector's weight (time-coherent
        delivery keeps the arrival targets).
      xpart r (round 11; reference track2/insession_stream9.py RobustHeadsP): the teacher network's posterior is a
        read-out of its features, so a head on those features can re-learn the teacher's run-specific class bias.
        At every step each x view has its regression on the top r principal components of the earlier windows'
        state vectors removed (in kernel form), which blocks that path.
      back b, back_iters k: back-teaching. After the x heads are fitted, k times: every covariance head is fitted
        again on teacher x leave-one-out outputs of the other covariance heads x (leave-one-out outputs of the
        x heads) ** b, and (except after the last pass) the x heads are fitted again on teacher x the new
        covariance consensus. For a recognised stream the covariance heads keep their first fits in proportion
        to the gate.
    Without xheads and retro the output equals RobustHeads with auto."""

    def __init__(self, cfg, heads, cap=256, wmap=None):
        super().__init__(cfg, heads, cap)
        # v27 options (reports/track2/stack-v27.md; reference track2/insession_stream12.py RobustHeadsV27):
        #   known_teacher "prod": the teacher target is normalise(tri3 * package ** g) instead of the mixture
        #     (1 - g) tri3 + g package (g: the heads' recognition gate), at arrival and in the retrospective re-balancing;
        #   xknown x: the teacher-feature heads enter the product with a r (1 - x g) (1: off for a recognised stream);
        #   wmap {head index: (V, a)}: population metric, the head input z becomes z - V (a * (V'z)), which shrinks
        #     the directions in which windows of the same class and session differ most across the training people.
        self.known_teacher, self.xknown = str(cfg.get("known_teacher", "mix")), float(cfg.get("xknown", 1.))
        if self.known_teacher not in ("mix", "prod"):
            raise ValueError("insession.known_teacher must be 'mix' or 'prod'")
        self.wmap = {int(j): (np.asarray(V, np.float64), np.asarray(a, np.float64)) for j, (V, a) in (wmap or {}).items()}
        if not self.auto:
            raise ValueError("insession.xheads / retro need insession.auto")
        self.xspec = [(str(h["view"]), float(h["lam"]), float(h["alpha"]), h.get("norm") == "cz") for h in cfg.get("xheads") or []]
        self.retro = cfg.get("retro")
        self.xpart, self.back, self.back_iters = int(cfg.get("xpart", 0)), float(cfg.get("back", 0.)), int(cfg.get("back_iters", 1))
        # ocw (round 11b): share of the cumulative mean of all earlier outputs in the final output's state-local
        # balance. For a recognised stream the heads are mostly off and the output would otherwise be divided by a
        # mean over only K neighbours.
        self.ocw = float(cfg.get("ocw", 0.))
        if self.retro not in (None, False, "gated"):
            raise ValueError("insession.retro: only 'gated' is implemented")
        self.Za = [None] * len(self.spec)        # stored vectors per view as one growing array (rows 0..t-1)
        self.Zx = [None] * len(self.xspec)
        self.Gx = [np.zeros((cap, cap)) for _ in self.xspec]
        self.s1, self.s2, self.sdsum = {}, {}, {}
        self.O1 = [[] for _ in self.spec]
        self.PB, self.Gt = [], []
        self.GS = np.zeros((cap, cap))

    def _bal(self, P, hist, nb, key=None):
        if not (key == "m" and self.ocw > 0):
            return super()._bal(P, hist, nb, key)
        K = len(P)
        q = (self.k0 / K + P + (np.array(hist)[nb].sum(0) if len(nb) else 0.)) / (self.k0 + 1 + len(nb))
        q = (1. - self.ocw) * q + self.ocw * (self.k0 / K + P + (np.array(hist).sum(0) if len(hist) else 0.)) / (self.k0 + 1 + len(hist))
        qt = self.qtime.get(key, np.full(K, 1. / K))
        qt = qt + max(1. / (3. + self.t + 1), self.bal_step) * (P - qt)
        self.qtime[key] = qt
        q = self.w * qt + (1. - self.w) * q
        r = P / np.maximum(q, 1e-6)
        return r / r.sum()

    def _xnorm(self, j, f):
        n = self.t + 1
        self.s1[j] = self.s1.get(j, 0.) + f
        self.s2[j] = self.s2.get(j, 0.) + f * f
        m = self.s1[j] / n
        sd = np.sqrt(np.maximum(self.s2[j] / n - m * m, 0.)) if n > 1 else np.ones_like(f)
        if n > 5:
            self.sdsum[j] = self.sdsum.get(j, 0.) + sd
        return (f - m) / np.maximum(sd, 0.1 * np.maximum(self.sdsum[j] / (n - 5) if n > 5 else sd, 1e-6))

    def _teacher(self, T, P, g):
        """Teacher target from the balanced population posterior T and the balanced package posterior P."""
        if self.known_teacher == "mix":
            return (1. - g) * T + g * P
        l = np.log(np.maximum(T, 1e-6)) + g * np.log(np.maximum(P, 1e-6))
        e = np.exp(l - l.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    def _retro_targets(self, t_pop):
        t, K = self.t, len(t_pop)
        if self.w >= 1.:
            return np.array(self.T)
        P = np.vstack([np.array(self.raw_t).reshape(-1, K), t_pop[None]])
        ss = np.append(self.ss, self.GS[t, t])
        D = ss[:, None] + ss[None] - 2. * self.GS[:t + 1, :t + 1]
        np.fill_diagonal(D, np.inf)
        k = min(self.K, t)
        idx = (np.argpartition(D, k - 1, axis=1)[:, :k] if t > k else
               np.array([[j for j in range(t + 1) if j != i] for i in range(t + 1)]))
        q = (self.k0 / K + P + P[idx].sum(1)) / (self.k0 + 1 + idx.shape[1])
        r = P / np.maximum(q, 1e-6)
        Tp = (r / r.sum(1, keepdims=True))[:t]
        g = np.array(self.Gt)[:, None]
        Tp = self._teacher(Tp, np.array(self.PB), g)
        return self.w * np.array(self.T) + (1. - self.w) * Tp

    @staticmethod
    def _store(arrs, j, z, t):
        """Appends z as row t of the view's store; returns nothing. The store doubles when full."""
        A = arrs[j]
        if A is None:
            A = arrs[j] = np.empty((64, len(z)))
        elif t >= len(A):
            A2 = np.empty((2 * len(A), A.shape[1]))
            A2[:t] = A[:t]
            A = arrs[j] = A2
        A[t] = z

    @staticmethod
    def _grow(G, t):
        if t + 1 > len(G):
            G2 = np.zeros((2 * len(G),) * 2)
            G2[:t, :t] = G[:t, :t]
            return G2
        return G

    def _fit(self, G, gk, lam, part=None):
        t = self.t
        Gp = G[:t, :t]
        m0, mm = Gp.mean(0), Gp.mean()
        Kc = Gp - m0 - m0[:, None] + mm
        kq = gk - m0 - gk.mean() + mm
        if part is not None:        # state partialling (xpart): residual of the view on the top state components
            R, hs = part
            kq = R @ (kq - Kc @ hs)
            Kc = R @ Kc @ R.T
        sc = np.trace(Kc) / t
        # every stored window (nearly) identical in this view: the centred kernel is rounding noise, the head
        # abstains. The test is relative to the views' own scale; a kernel that still cannot be inverted (not
        # positive semi-definite to rounding) is treated the same way.
        if not sc > 1e-8 * max(np.trace(Gp) / t, 1e-300) or not sc > 1e-12:
            return None
        try:
            Mi = np.linalg.inv(Kc / sc + lam * np.eye(t))
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(Mi).all():
            return None
        return kq / sc, Mi

    def _loo(self, Q, A, Mi):
        """Leave-one-out log outputs of the earlier windows under a fit (closed form from the inverted kernel)."""
        zl = self.beta * (Q - A / np.maximum(np.diag(Mi), 1e-9)[:, None])
        zl = zl - zl.max(1, keepdims=True)
        return zl - np.log(np.exp(zl).sum(1, keepdims=True))

    @staticmethod
    def _nrm(l):
        e = np.exp(l - l.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def step(self, feats, state, p_pkg, t_pop, gate_raw, xfeats=None):
        t = self.t
        s = np.asarray(state, np.float64)
        p_pkg, t_pop = np.asarray(p_pkg, np.float64), np.asarray(t_pop, np.float64)
        K = len(p_pkg)
        gs = np.array(self.S) @ s if t else np.zeros(0)
        zd = np.asarray(feats[self.det[0]], np.float64)[self.det[1]]
        if t >= 3:
            D = ((np.array(self.ss) + s @ s - 2. * gs) / len(s)
                 + (np.array(self.dd) + zd @ zd - 2. * (np.array(self.Dfeat) @ zd)) / len(zd))
            self.Sd += 0.5 - (D < D[-1]).sum() / (t - 1.)
            self.m += 1
            self.z = self.Sd / np.sqrt(self.m / 12.)
            self.w = float(np.clip((self.z - self.z0) / (self.z1 - self.z0), 0., 1.))
        self.GS = self._grow(self.GS, t)
        self.GS[t, :t] = gs
        self.GS[:t, t] = gs
        self.GS[t, t] = s @ s
        nb = np.arange(t) if t <= self.K else np.argpartition(np.array(self.ss) - 2. * gs, self.K - 1)[:self.K]
        tb, Pb = self._bal(t_pop, self.raw_t, nb, "t"), self._bal(p_pkg, self.raw_p, nb, "p")
        self.gsum += gate_raw
        g = float(np.clip((self.gsum / (t + 1) - self.g_lo) / self.g_width, 0., 1.))
        Tt = self._teacher(tb, Pb, g)
        r = min(1., t / self.t_full)
        act = t >= self.min_n
        Tp = (self._retro_targets(t_pop) if self.retro else np.array(self.T)) if t else np.zeros((0, K))
        xs = self.xspec if xfeats is not None else []
        fits, xfits = [], []
        part = None
        if act and self.xpart and xs:   # projection onto the top state components of the earlier windows
            Sp = self.GS[:t, :t]
            s0, sm = Sp.mean(0), Sp.mean()
            ev, U = np.linalg.eigh(Sp - s0 - s0[:, None] + sm)
            rr = min(self.xpart, t - 1)
            Ur = U[:, -rr:]
            ks = gs - s0 - gs.mean() + sm
            part = (np.eye(t) - Ur @ Ur.T, Ur @ ((Ur.T @ ks) / np.maximum(ev[-rr:], 1e-12)))
        for j, (view, mask, lam, a, sh, off) in enumerate(self.spec):
            z = np.asarray(feats[view], np.float64)
            zj = z if mask is None else z[mask]
            if j in self.wmap:
                Vm, am = self.wmap[j]
                zj = zj - Vm @ (am * (Vm.T @ zj))
            gk = self.Za[j][:t] @ zj if t else np.zeros(0)
            fits.append(self._fit(self.G[j], gk, lam) if act else None)
            self.G[j] = Gv = self._grow(self.G[j], t)
            Gv[t, :t] = gk
            Gv[:t, t] = gk
            Gv[t, t] = zj @ zj
            self._store(self.Za, j, zj, t)
        for j, (view, lam, a, cz) in enumerate(xs):
            z = np.asarray(xfeats[view], np.float64)
            if cz:
                z = self._xnorm(j, z)
            gk = self.Zx[j][:t] @ z if t else np.zeros(0)
            xfits.append(self._fit(self.Gx[j], gk, lam, part) if act else None)
            self.Gx[j] = Gv = self._grow(self.Gx[j], t)
            Gv[t, :t] = gk
            Gv[:t, t] = gk
            Gv[t, t] = z @ z
            self._store(self.Zx, j, z, t)
        lp = np.log(p_pkg)
        uni = np.full(K, np.log(1. / K))
        if act:
            q1 = self._targets(Tp, K)
            lT = np.log(Tp)
            n = len(self.spec)
            tw = [a * r * ((1. - g) if off else 1.) for (_, _, _, a, _, off) in self.spec]   # weight in the consensus
            H1, H2, LO, cons = [uni] * n, [uni] * n, [None] * n, 0.
            for j in range(n):
                if fits[j] is None:
                    LO[j] = np.tile(uni, (t, 1))
                    continue
                kq, Mi = fits[j]
                H1[j] = self._lsm(kq @ (Mi @ q1))
                Q = self._targets(self._nrm(lT + np.array(self.O1[j])), K)    # second round: teacher x the OTHER heads
                A = Mi @ Q
                H2[j] = self._lsm(kq @ A)
                if xs:                              # leave-one-out outputs of the earlier windows under this fit
                    LO[j] = self._loo(Q, A, Mi)
                    cons = cons + tw[j] * LO[j]
            XH = [uni] * len(xs)

            def xfit(cons_, want_loo):
                Qx = self._targets(self._nrm(lT + cons_), K)
                xl = 0.
                for u, (view, lam, a, cz) in enumerate(xs):
                    if xfits[u] is None:
                        XH[u] = uni
                        if want_loo:
                            xl = xl + a * r * (1. - g) * np.tile(uni, (t, 1))
                        continue
                    kq, Mi = xfits[u]
                    A = Mi @ Qx
                    XH[u] = self._lsm(kq @ A)
                    if want_loo:
                        xl = xl + a * r * (1. - g) * self._loo(Qx, A, Mi)
                return xl

            if xs:
                xloo = xfit(cons, self.back > 0)
                H2a = list(H2)
                for it in range(self.back_iters if self.back > 0 else 0):   # back-teaching
                    last = it == self.back_iters - 1
                    N2 = [None] * n
                    for j in range(n):
                        if fits[j] is None:
                            N2[j] = LO[j]
                            continue
                        kq, Mi = fits[j]
                        Q = self._targets(self._nrm(lT + cons - tw[j] * LO[j] + self.back * xloo), K)
                        A = Mi @ Q
                        H2[j] = self._lsm(kq @ A)
                        if not last:
                            N2[j] = self._loo(Q, A, Mi)
                    if not last:
                        LO = N2
                        cons = sum(tw[j] * LO[j] for j in range(n))
                        xloo = xfit(cons, True)
                if self.back > 0 and g > 0:         # recognised stream: the covariance heads keep their first fits
                    H2 = [g * H2a[j] + (1. - g) * H2[j] for j in range(n)]
            lp = lp + sum(a * r * (1. - sh * g) * H2[j] for j, (_, _, _, a, sh, _) in enumerate(self.spec))
            lp = lp + sum(a * r * (1. - self.xknown * g) * XH[u] for u, (_, _, a, _) in enumerate(xs))
            L1 = [tw[j] * H1[j] for j in range(n)]
            tot = sum(L1)
            for j in range(n):
                self.O1[j].append(tot - L1[j])
        else:
            for j in range(len(self.spec)):
                self.O1[j].append(np.zeros(K))
        e = np.exp(lp - lp.max())
        pm = e / e.sum()
        out = self._bal(pm, self.mixed, nb, "m")
        self.T.append(Tt)
        self.raw_t.append(t_pop)
        self.raw_p.append(p_pkg)
        self.mixed.append(pm)
        self.S.append(s)
        self.ss.append(float(s @ s))
        self.PB.append(Pb)
        self.Gt.append(g)
        self.Dfeat.append(zd)
        self.dd.append(float(zd @ zd))
        self.t += 1
        return out


class StreamModel:
    def __init__(self, weights, meta, overrides=None):
        w = {k: np.asarray(v) for k, v in weights.items()}
        cfg = json.loads(str(w["config_json"]))
        if int(cfg["format_version"]) != FORMAT_VERSION:
            raise ValueError("Incompatible checkpoint format")
        cfg.update(overrides or {})
        self.cfg, self.w = cfg, w
        self.device = meta.get("device", "cpu")
        self.sfreq = float(cfg["sfreq"])
        self.in_sfreq = float(meta.get("sfreq") or self.sfreq)
        self.classes = np.asarray(cfg["class_values"], dtype=np.int64)
        self.K, self.S = len(self.classes), len(cfg["people"])
        # optional per-person router log-prior (one value per cfg["people"], added to every window's
        # router log-probability before the evidence accumulates); absent: unchanged arithmetic
        self.router_bias = None if cfg.get("router_bias") is None else np.asarray(cfg["router_bias"], np.float64)
        if self.router_bias is not None and self.router_bias.shape != (self.S,):
            raise ValueError(f"router_bias has shape {self.router_bias.shape}, expected ({self.S},)")
        if meta.get("n_classes") is not None and int(meta["n_classes"]) != self.K:
            raise ValueError(f"Checkpoint has {self.K} classes, task has {meta['n_classes']}")
        names = meta.get("ch_names")
        if names is None:
            if int(meta.get("n_chans", -1)) != len(cfg["ch_names"]):
                raise ValueError("No channel names and channel count differs from checkpoint")
            self.order, missing = list(range(len(cfg["ch_names"]))), []
        else:
            self.order, missing = channel_order(list(names), cfg["ch_names"])
        self.fill = neighbour_fill(cfg["ch_names"], missing) if missing else {}
        if missing:
            print(f"[PNPL] filling missing channels {missing} from their nearest neighbours")
        self.n_in = None if names is None else len(names)
        self.resample = None
        if abs(self.in_sfreq - self.sfreq) > 1e-6:
            fr = Fraction(self.sfreq / self.in_sfreq).limit_denominator(1000)
            self.resample = (fr.numerator, fr.denominator)
        # The slow-potential block needs the trained window length; other
        # lengths are cropped (keeping the start, i.e. the cue-locked part) or
        # edge-padded rather than refused, so a one-sample difference cannot
        # fail an upload.
        self.n_times = int(cfg["n_times"])
        self.views = tuple(cfg.get("views", DEFAULT_VIEWS))
        if cfg.get("router_view", "le") not in self.views:
            raise ValueError(f"The person router needs the {cfg.get('router_view', 'le')!r} view")
        self.ts_isqrt = {v: spd_fn(w[f"{v}_ts_ref"], lambda x: 1. / np.sqrt(x))
                         for v in self.views if parse_view(v)[0] == "tsg"}
        self.threads = limit_threads(int(cfg.get("max_threads", 4)))
        dev = str(meta.get("device", "cpu"))
        self.deep_device = torch.device(dev if dev.startswith("cuda") and torch.cuda.is_available() else "cpu")
        self.deep_t = None
        if cfg.get("deep_w", 0) > 0:
            self.deep_t = _Shared(fuse_shallow({k: torch.as_tensor(w[f"deep_{k}"]).to(self.deep_device)
                                                for k in SHALLOW_KEYS}))
        self.personal = None
        if cfg.get("personal"):
            # per-person ShallowNet (stacked arrays personal_<k>_<key>, k = index into people) and
            # per-person FBCNet files; mixed by the router posterior (Ship spec, personal-results.md)
            T = [fuse_shallow({k: torch.as_tensor(w[f"personal_{i}_{k}"]).to(self.deep_device)
                               for k in SHALLOW_KEYS}) for i in range(self.S)]
            F = load_personal_fbcnet(meta["submission_dir"], cfg["people"], cfg.get("fbc_crops", 3),
                                     self.deep_device)
            self.personal = _Shared((T, F))
        self.fbc = None
        if cfg.get("fbc_w", 0) > 0:
            self.fbc = load_fbcnet_branch(meta["submission_dir"], cfg.get("fbc_crops", 3), self.deep_device)
        self.reve = None
        if cfg.get("reve_w", 0) > 0:
            self.reve = _Shared(load_reve_branch(meta["submission_dir"], cfg.get("reve_crops", 1),
                                                 self.deep_device))
        self.revel = None   # second REVE branch (REVE-Large), shipped with its encoder weights
        if cfg.get("revel_w", 0) > 0:
            self.revel = _Shared(load_reve_branch(meta["submission_dir"], cfg.get("revel_crops", 1),
                                                  self.deep_device, name="revel"))
        self.inc = None     # InceptionMI seed ensemble (v12); read-only weights shared by the stream copies
        if cfg.get("inc_w", 0) > 0:
            self.inc = _Shared(load_inception_branch(meta["submission_dir"], cfg.get("inc_crops", 3),
                                                     self.deep_device))
        # opt-in "pcond": person-conditioned ShallowNet + FBCNet (pcond.pt) in place of the general ones
        self.pcond = None
        if cfg.get("pcond"):
            if cfg.get("personal"):
                raise ValueError("pcond and personal are exclusive")
            if not (cfg.get("deep_w", 0) > 0 and cfg.get("fbc_w", 0) > 0):
                raise ValueError("pcond needs deep_w and fbc_w (its two terms)")
            self.pcond = PCondBranch(Path(meta["submission_dir"]) / "pcond.pt", self.deep_device)
        # v15 opt-in "pcond2": person-conditioned S / F (and optionally I, R) networks (pcond.pt format pcond-plain-v2)
        # in place of the general ones; levers pcond2_reweight / pcond2_shrink / pcond2_agree (reports/track2/v15.md)
        self.pcond2 = None
        # opt-in "pop": three-stream population model (pop.pt, PopBranch), the in-session head's teacher for strangers
        self.pop = PopBranch(Path(meta["submission_dir"]) / "pop.pt", self.deep_device) if cfg.get("pop") else None
        if cfg.get("pcond2"):
            if cfg.get("personal") or cfg.get("pcond"):
                raise ValueError("pcond2 excludes personal and pcond")
            if not (cfg.get("deep_w", 0) > 0 and cfg.get("fbc_w", 0) > 0):
                raise ValueError("pcond2 needs deep_w and fbc_w (its two terms)")
            self.pcond2 = PCond2Branch(Path(meta["submission_dir"]) / "pcond.pt", self.deep_device,
                                       reve=self.reve.obj if self.reve is not None else None)
            if "I" in self.pcond2.keys and self.inc is None:
                raise ValueError("pcond2 with InceptionMI needs inc_w > 0 (its term)")
            if [str(p).split("/")[-1] for p in cfg["people"]] != [p.split("/")[-1] for p in self.pcond2.people]:
                raise ValueError("pcond2: person order differs from the classical part's")
        # v13 (opt-in keys personal_inc / personal_reve): per-person InceptionMI / REVE-LoRA, mixed by the router
        # posterior exactly like `personal` (people with posterior >= personal_min_post, always the arg-max), in
        # place of the general branch; they share the general branch's causal EA (and REVE encoder)
        self.personal_inc = self.personal_reve = None
        if cfg.get("personal_mix") is not None:
            if not 0. <= float(cfg["personal_mix"]) <= 1.:
                raise ValueError("personal_mix must lie in [0, 1]")
            if self.personal is None or self.deep_t is None or self.fbc is None:
                raise ValueError("personal_mix needs the personal path and the general ShallowNet/FBCNet branches")
        if cfg.get("personal_inc"):
            if self.inc is None:
                raise ValueError("personal_inc needs the general InceptionMI branch")
            self.personal_inc = _Shared(load_personal_inception(meta["submission_dir"], cfg["people"],
                                                                cfg.get("inc_crops", 3), self.inc.obj.prior,
                                                                self.deep_device))
        if cfg.get("personal_reve"):
            if self.reve is None:
                raise ValueError("personal_reve needs the general REVE branch")
            self.personal_reve = _Shared(load_personal_reve(meta["submission_dir"], cfg["people"], self.reve.obj,
                                                            self.deep_device))
        # personal_mix: general + personal seeds fused per person (one forward pass for both parts)
        self.inc_mix = self.reve_mix = None
        if cfg.get("personal_mix") is not None and self.personal_inc is not None:
            self.inc_mix = _Shared(fuse_personal_inception(meta["submission_dir"], cfg["people"], self.deep_device))
        if cfg.get("personal_mix") is not None and self.personal_reve is not None:
            g = self.reve.obj.stacked
            self.reve_mix = _Shared(([{k: torch.cat([g[k], L[k]]) for k in g} for L in self.personal_reve.obj],
                                     int(g["head.0.weight"].shape[0])))
        active = [b for b, on in (("revel", self.revel is not None), ("inc", self.inc is not None),
                                  ("reve", self.reve is not None),
                                  ("personal", self.personal is not None),
                                  ("deep", self.deep_t is not None or self.fbc is not None
                                   or self.pcond is not None or getattr(self, "pcond2", None) is not None)) if on]
        self.budget = _Budget(cfg, active)
        self._warm_up()
        print(f"[PNPL] device {self.deep_device} (meta {dev}, cuda available {torch.cuda.is_available()}"
              + (f", {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "")
              + f"), {available_cpus()} CPUs, {self.threads} threads, torch {torch.__version__}, "
              f"branches {active}, budget {self.budget.limit:.0f}s for ~{self.budget.expected} windows, "
              f"{self.budget.elapsed():.0f}s already used", flush=True)
        self.reset_state()

    def _warm_up(self):
        """One dummy window through every path at load (filter matrices, CUDA kernels), so the
        first real windows are not slow; all stream state is reset afterwards."""
        try:
            x = np.random.default_rng(0).normal(size=(1, len(self.cfg["ch_names"]), self.n_times)) * 10.
            block_features(x, self.sfreq, self.views, self.ts_isqrt, self.threads)
            for v in self.views:  # crop views use their own window length
                view_features(x, self.sfreq, v, self.ts_isqrt.get(v))
            self.reset_state()
            post = np.full(self.S, 1. / self.S)
            if self.personal is not None:
                self.personal_step(x[0], post)
            if self.deep_t is not None:
                self.deep_step(x[0])
            if self.fbc is not None:
                self.fbc.step(x[0])
            if self.pcond is not None:
                self.pcond.step(x[0])
            if self.pcond2 is not None:
                self.pcond2.align(x[0])
                self.pcond2.step_sf()
                if "I" in self.pcond2.keys:
                    self.pcond2.step_inc()
                if "R" in self.pcond2.keys:
                    self.pcond2.step_reve(bool(self.cfg.get("pcond2_bf16")))
            if self.reve is not None:
                self.reve.obj.step(x[0])
            if self.revel is not None:
                self.revel.obj.step(x[0])
            if self.inc is not None:
                self.inc.obj.step(x[0])
            if self.personal_inc is not None:
                self.personal_inc_step(x[0], post)
            if self.personal_reve is not None:
                self.personal_reve_step(x[0], post)
        except Exception as e:  # warm-up is an optimisation only
            print(f"[PNPL] warm-up skipped: {type(e).__name__}: {e}", flush=True)
        self.reset_state()

    def reset_state(self):
        self.mean = {b: self.w[f"{b}_prior"].astype(np.float64).copy() for b in self.views}
        self.n = 0
        self.E = np.zeros(self.S)
        self.q = np.full(self.K, 1. / self.K)
        ins = self.cfg.get("insession")
        if ins:
            v = ins.get("view", "tsg")
            self.co = None
            self._ins_views = {v}
            if ins.get("co"):
                # co-taught version (needs the population model as teacher); heads may name their own view:
                # the default tangent-space view, another package view (e.g. "erp"), or "aug" (aug_covs)
                heads = []
                for h in ins["heads"]:
                    hv = h.get("view", v)
                    src = "tsg" if hv == "tsgk" else hv   # tsgk: rank-reduced tangent view in the layout of tsg
                    dim = self.w["aug_prior"].size if hv == "aug" else self.w[f"{src}_prior"].size
                    nb = len(AUG_BANDS) if hv == "aug" else len(TS_BANDS)
                    heads.append((hv, _tri_mask(dim, nb, h.get("part", "all")), h))
                    self._ins_views.add(hv)
                robust = RobustHeadsX if (ins.get("xheads") or ins.get("retro") or ins.get("xpart") or ins.get("back") or ins.get("ocw")) else RobustHeads
                if ins.get("robust") and robust is RobustHeadsX:
                    wmap = {j: (self.w[f"wmap_V_{j}"], self.w[f"wmap_a_{j}"]) for j in range(len(heads)) if f"wmap_V_{j}" in self.w}
                    self.co = RobustHeadsX(ins, heads, wmap=wmap if ins.get("wmap") else None)
                else:
                    self.co = (robust if ins.get("robust") else CoTaughtHeads)(ins, heads)
                self.ins = True
                if "aug" in self._ins_views:
                    self.aug_mean = self.w["aug_prior"].astype(np.float64).copy()
            else:
                self.ins = InSessionHead(ins, self.w[f"{v}_prior"].size, len(TS_BANDS))
            self._ins_feats = {}
        else:
            self.ins = self.co = None
        self.q2 = np.full(self.K, 1. / self.K)
        self.qt = np.full(self.K, 1. / self.K)
        self._amp = []
        self._ins_fail = False
        self._rank_proj = getattr(self, "_rank_proj", None)
        self._known = 0.
        self._sf_sum, self._sf_n, self._sf_person = 0., 0, None   # recognition by the deep person classifier
        self._rec_sum, self._rec_ss, self._rec_n, self._rec_gate, self._rec_top, self._rec_ratio = 0., 0., 0, None, None, None   # known4
        if getattr(self, "pop", None) is not None:
            self.pop.reset_state()
        if getattr(self, "reve", None) is not None:
            self.reve.obj.reset_state()
        if getattr(self, "revel", None) is not None:
            self.revel.obj.reset_state()
        if getattr(self, "fbc", None) is not None:
            self.fbc.reset_state()
        if getattr(self, "inc", None) is not None:
            self.inc.obj.reset_state()
        if getattr(self, "pcond", None) is not None:
            self.pcond.reset_state()
        if getattr(self, "pcond2", None) is not None:
            self.pcond2.reset_state()
        if self.cfg.get("deep_w", 0) > 0:
            k0 = float(self.cfg["deep_k0"])
            self.deep_S, self.deep_n = k0 * self.w["deep_prior"].astype(np.float64), k0

    def _lin(self, prefix, F):
        """Class probabilities of a stack of LR heads: (S_or_1, K)."""
        Z = ((F - self.w[f"{prefix}_mu"]) / self.w[f"{prefix}_sd"])  # (H, D)
        return softmax(np.einsum("hd,hkd->hk", Z, self.w[f"{prefix}_coef"]) + self.w[f"{prefix}_b"])

    def deep_align(self, x):
        """Causal per-stream Euclidean alignment shared by all ShallowNet/FBCNet models
        (they were all trained with the same general prior)."""
        x = x - x.mean(-1, keepdims=True)
        self.deep_S = self.deep_S + x @ x.T / x.shape[-1]
        self.deep_n += 1
        return (_inv_sqrt(self.deep_S / self.deep_n) @ x).astype(np.float32)

    @torch.inference_mode()
    def shallow_probs(self, T, a):
        t = torch.as_tensor(a)[None].to(self.deep_device)
        crop = int(self.cfg["deep_crop"])
        crops = torch.cat([t[..., o:o + crop] for o in self.cfg["deep_offsets"]])
        logit = shallow_logits_fused(T, crops).mean(0).mean(0)   # mean over crops, then seeds
        return torch.softmax(logit, -1).cpu().numpy().astype(np.float64)

    @torch.inference_mode()
    def deep_step(self, x):
        """Causal per-stream Euclidean alignment, then the ShallowNet seed ensemble over crops."""
        return self.shallow_probs(self.deep_t.obj, self.deep_align(x))

    @torch.inference_mode()
    def personal_step(self, x, post):
        """Router-posterior mix of the per-person ShallowNet and FBCNet models (people with
        posterior >= personal_min_post, always including the most likely one)."""
        a = self.deep_align(x)
        T, F = self.personal.obj
        sel = [k for k in range(self.S) if post[k] >= self.cfg.get("personal_min_post", 0.1)]
        top = int(np.argmax(post))
        if top not in sel:
            sel.append(top)
        wts = post[sel] / post[sel].sum()
        pS, pF = 0., 0.
        for wk, k in zip(wts, sel):
            pS = pS + wk * self.shallow_probs(T[k], a)
            pF = pF + wk * torch.softmax(F[k].logits_aligned(a[None])[0], -1).cpu().numpy().astype(np.float64)
        m = self.cfg.get("personal_mix")
        if m is not None:  # v13 (opt-in): (1 - m) general + m routed personal
            pS = (1. - m) * self.shallow_probs(self.deep_t.obj, a) + m * pS
            pF = (1. - m) * self.fbc.step(x) + m * pF
        return pS, pF

    def _personal_sel(self, objs, post):
        """(selected per-person objects, mixing weights): the selection rule of personal_step."""
        sel = [k for k in range(self.S) if post[k] >= self.cfg.get("personal_min_post", 0.1)]
        top = int(np.argmax(post))
        if top not in sel:
            sel.append(top)
        return [objs[k] for k in sel], post[sel] / post[sel].sum()

    @torch.inference_mode()
    def personal_inc_step(self, x, post):
        """v13: router-posterior mix of the per-person InceptionMI ensembles on the general branch's EA."""
        a = self.inc.obj.align(x)[None]
        objs, wts = self._personal_sel(self.personal_inc.obj, post)
        if self.inc_mix is not None:  # (1 - m) general + m personal; first person fused with the general seeds
            m = float(self.cfg["personal_mix"])
            nets, G = self.inc_mix.obj
            k0 = self._personal_sel(list(range(self.S)), post)[0][0]
            offs = self.inc.obj.offsets
            xa = torch.as_tensor(a).to(self.inc.obj.device)
            crops = torch.cat([xa[..., o:o + INC_CROP] for o in offs])
            q = torch.softmax(inception_logits_fused(nets[k0], crops).reshape(len(offs), -1, 3).mean(0), -1)
            gen = q[:G].mean(0).cpu().numpy().astype(np.float64)
            out = wts[0] * q[G:].mean(0).cpu().numpy().astype(np.float64)
            for wk, b in zip(wts[1:], objs[1:]):
                out = out + wk * b.probs_aligned(a)[0].cpu().numpy().astype(np.float64)
            return (1. - m) * gen + m * out
        out = 0.
        for wk, b in zip(wts, objs):
            out = out + wk * b.probs_aligned(a)[0].cpu().numpy().astype(np.float64)
        return out

    @torch.inference_mode()
    def personal_reve_step(self, x, post):
        """v13: router-posterior mix of the per-person REVE-LoRA stacks on the general branch's EA/encoder."""
        r = self.reve.obj
        objs, wts = self._personal_sel(self.personal_reve.obj, post)
        a = r.align(x)[None]
        if self.reve_mix is not None:  # (1 - m) general + m personal; first person fused with the general seeds
            m = float(self.cfg["personal_mix"])
            stacks, G = self.reve_mix.obj
            k0 = self._personal_sel(list(range(self.S)), post)[0][0]
            Lc = stacks[k0]
            xb = to_reve(a).to(r.device)
            crops = torch.cat([xb[..., o:o + REVE_CROP] for o in r.offsets])
            # personal_mix_bf16 (opt-in, CUDA only): bfloat16 autocast, as the REVE models were evaluated
            # (track2/deep_reve.predict); halves the cost of the fused general + personal pass
            ac = bool(self.cfg.get("personal_mix_bf16")) and r.device.type == "cuda"
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
                lg = reve_head_forward_multi(Lc, reve_features_multi(r.base, crops, r.pos, Lc, r.scale))
                lg = lg.float().reshape(lg.shape[0], len(r.offsets), 3).mean(1)  # (G + S_p, 3), crop mean
                gen = torch.softmax(lg[:G].mean(0), -1).cpu().numpy().astype(np.float64)
                out = wts[0] * torch.softmax(lg[G:].mean(0), -1).cpu().numpy().astype(np.float64)
                if len(objs) > 1:
                    out = out + r.probs_stacked(a, objs[1:], wts[1:])
            return (1. - m) * gen + m * out
        return r.probs_stacked(a, objs, wts)

    def step(self, feats, raw=None):
        """Advance the state with one window's raw features and return its class probabilities."""
        c = self.cfg
        self.n += 1
        a = max(1. / (c["k0"] + self.n), c["min_step"])
        heads, pool = 0., 0.
        for b in self.views:
            self.mean[b] += a * (feats[b] - self.mean[b])
            x = feats[b] - self.mean[b]
            if self.ins is not None and b in self._ins_views:
                if c["insession"].get("robust"):   # order-robust heads take the view before the running re-centring
                    self._ins_feats[b] = feats[b] / self.w[f"{b}_pool_sd"][0]
                else:
                    self._ins_feats[b] = (x - self.w[f"{b}_pool_mu"][0]) / self.w[f"{b}_pool_sd"][0]
                if b == c["insession"].get("view", "tsg"):
                    self._ins_z = self._ins_feats[b]
            heads = heads + self._lin(f"{b}_head", np.broadcast_to(x, (self.S, x.size)))
            pool = pool + self._lin(f"{b}_pool", x[None])[0]
        heads, pool = heads / len(self.views), pool / len(self.views)
        r = (feats[c.get("router_view", "le")] - self.w["router_mu"]) / self.w["router_sd"]
        lp = log_softmax(self.w["router_coef"] @ r + self.w["router_b"])
        if self.router_bias is not None:
            lp = lp + self.router_bias
        self.E = c["decay"] * self.E + lp
        post = softmax(self.E)
        g = c["w_max"] * np.clip((post.max() - c["g0"]) / (1. - c["g0"]), 0., 1.) ** c["g_pow"]
        rc = c.get("rec")
        self._rec_gate = None
        if rc:
            # known4 (reports/track2/known4.md; reference track2/known4_rec.GaussRec.stream_nn): nearest released
            # person of the stream's running mean spectral profile, with an open-set ratio. A returning person lies well
            # inside the distance that separates released people from each other; a newcomer, a flat or a foreign stream
            # does not, whatever a posterior among the released people says.
            y = ((np.asarray(feats[rc.get("view", "le_car")], np.float64)[self.w["rec_idx"]] - self.w["rec_mu"]) / self.w["rec_sd"]) @ self.w["rec_T"]
            self._rec_n += 1
            self._rec_sum = self._rec_sum + y
            self._rec_ss += float(y @ y)
            nr = float(self._rec_n)
            mean = self._rec_sum / nr
            noise = (self._rec_ss / nr - float(mean @ mean)) / (nr - 1.) if nr > 1 else 0.     # s^2 / n, s^2 the unbiased variance
            d2 = np.maximum(((mean[None] - self.w["rec_M"]) ** 2).sum(1) - noise, 1e-9)
            j = int(np.argmin(d2)) if np.isfinite(d2).all() else 0
            ratio = float(d2[j] / float(self.w["rec_R"]))
            lo, hi = (float(v) for v in rc.get("tau", (0.4, 0.5)))
            gate = float(np.clip((hi - ratio) / (hi - lo), 0., 1.)) if (nr > 1 and np.isfinite(ratio)) else 0.
            self._rec_gate, self._rec_top, self._rec_ratio = gate, j, ratio
            if rc.get("route", True) in (True, "rec"):
                post = np.zeros(self.S)
                post[j] = 1.
                g = c["w_max"] * gate
        # Inference budget (see _Budget): branches are dropped only if the projected finish time of
        # the remaining windows exceeds the worker's limit.
        B, clock = self.budget, time.perf_counter
        self._raw = raw
        self._known = float(g / c["w_max"]) if c["w_max"] > 0 else 0.   # router gate in [0, 1]
        if self.pcond2 is not None:
            return self._step_pcond2(c, heads, pool, post, g, raw, B, clock)
        p = (1. - g) * heads.mean(0) + g * (post @ heads)
        p = (1. - c["w_pool"]) * p + c["w_pool"] * pool
        B.tick()
        if self.personal is not None and B.active("personal"):
            t0 = clock()
            pS, pF = self.personal_step(raw, post)
            p = p + c["deep_w"] * pS + c["fbc_w"] * pF
            B.record("personal", clock() - t0)
        elif B.active("deep") and self.pcond is not None:
            t0 = clock()
            pS, pF = self.pcond.step(raw)
            p = p + c["deep_w"] * pS + c["fbc_w"] * pF
            B.record("deep", clock() - t0)
        elif B.active("deep"):
            t0 = clock()
            if c.get("deep_w", 0) > 0:
                p = p + c["deep_w"] * self.deep_step(raw)
            if self.fbc is not None:
                p = p + c["fbc_w"] * self.fbc.step(raw)
            B.record("deep", clock() - t0)
        if self.reve is not None and B.active("reve"):
            t0 = clock()
            if self.personal_reve is not None and B.active("personal"):
                p = p + c["reve_w"] * self.personal_reve_step(raw, post)
            else:
                p = p + c["reve_w"] * self.reve.obj.step(raw)
            B.record("reve", clock() - t0)
        if self.revel is not None and B.active("revel"):
            t0 = clock()
            p = p + c["revel_w"] * self.revel.obj.step(raw)
            B.record("revel", clock() - t0)
        if self.inc is not None and B.active("inc"):
            t0 = clock()
            if self.personal_inc is not None and B.active("personal"):
                p = p + c["inc_w"] * self.personal_inc_step(raw, post)
            else:
                p = p + c["inc_w"] * self.inc.obj.step(raw)
            B.record("inc", clock() - t0)
        return self._finish(p)

    def _finish(self, p):
        """Causal class balancing of the blended output; with cfg "insession", the in-session head is mixed
        in first (its soft labels are the package's own balanced posteriors) and the mix is balanced with a
        separate running mean. Without it the arithmetic is unchanged."""
        c = self.cfg
        raw = p
        if self.ins is not None and c["insession"].get("robust"):
            return self._finish_robust(p)
        if c["bal_step"] > 0:
            self.q += max(1. / (3. + self.n), c["bal_step"]) * (p - self.q)
            p = p / np.maximum(self.q, 1e-6)
            p = p / p.sum()
        if self.ins is None:
            return p
        teacher, scale = (p if c["bal_step"] > 0 else raw / raw.sum()), 1.
        t = None
        if self.pop is not None and c["insession"].get("teacher") == "pop":
            # gated teacher: the population model for strangers, the package itself for recognised people
            t = self.pop.step_raw(self._raw)["fused"].astype(np.float64)
            if c["bal_step"] > 0:
                self.qt += max(1. / (3. + self.n), c["bal_step"]) * (t - self.qt)
                t = t / np.maximum(self.qt, 1e-6)
            t = t / t.sum()
        if self.co is not None:
            if t is None:
                raise ValueError("insession.co needs the population model as teacher (cfg pop, insession.teacher = pop)")
            if "aug" in self._ins_views:
                cv = aug_covs(self._raw[None], self.sfreq)[0]
                isq = self.w["aug_ref_isqrt"]
                cu, wts = _upper(cv.shape[-1])
                L = spd_fn(isq @ cv @ isq, np.log)
                v = (L[..., cu[0], cu[1]] * wts).reshape(-1)
                self.aug_mean += max(1. / (c["k0"] + self.n), c["min_step"]) * (v - self.aug_mean)
                self._ins_feats["aug"] = (v - self.aug_mean - self.w["aug_mu"]) / self.w["aug_sd"]
            lm = self.co.step(self._ins_feats, teacher, t, self._known)
        else:
            if t is not None:
                k = self._known
                teacher = (1. - k) * t + k * teacher
                scale = 1. - float(c["insession"].get("known_shrink", 0.)) * k
            lm = self.ins.step(self._ins_z, teacher, scale)
        m = raw * np.exp(lm - lm.max())
        m = m / m.sum()
        if c["bal_step"] > 0:
            self.q2 += max(1. / (3. + self.n), c["bal_step"]) * (m - self.q2)
            m = m / np.maximum(self.q2, 1e-6)
            m = m / m.sum()
        return m

    def _finish_robust(self, p):
        """Order-robust finish (cfg insession.robust): state-local balancing and co-taught heads on un-centred
        views (RobustHeads); the package's own running balance is not applied."""
        c = self.cfg
        if self.pop is None:
            raise ValueError("insession.robust needs the population model as teacher (cfg pop)")
        guard = float(c["insession"].get("amp_guard", 0.))
        if guard > 0:
            # a window whose amplitude (median channel sd) is far from the stream's median, or not finite, is answered
            # by the package alone and is kept out of the teacher's alignment and of the heads: one extreme window
            # would otherwise distort the kernels and running statistics for the rest of the stream. No window of
            # the released data exceeds 7.2x; the shipped threshold is 8x.
            a = float(np.log(np.median(np.asarray(self._raw, np.float64).std(-1)) + 1e-12))
            bad = (not np.isfinite(a)) or (len(self._amp) >= 5 and abs(a - float(np.median(self._amp))) > np.log(guard))
            if np.isfinite(a):
                self._amp.append(a)
            if bad:
                return p / p.sum()
        if isinstance(self.co, RobustHeadsX):
            if self._ins_fail:          # the in-session step failed earlier in this stream: the package answers alone
                return p / p.sum()
            try:                        # teacher, head views and heads: a numerical failure anywhere in them must
                t, state = self._robust_inputs()        # never end the stream
                out = self.co.step(self._ins_feats, state, p, t, self._known, getattr(self.pop, "feats", None))
                if np.isfinite(out).all():
                    return out
            except (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, RuntimeError):
                pass
            self._ins_fail = True
            return p / p.sum()
        t, state = self._robust_inputs()
        return self.co.step(self._ins_feats, state, p, t, self._known)

    def _robust_inputs(self):
        """Teacher posterior of the current window, the head views computed here (aug, tsgk) and the state vector."""
        c = self.cfg
        t = self.pop.step_raw(self._raw)["fused"].astype(np.float64)
        t = t / t.sum()
        if "aug" in self._ins_views:
            cv = aug_covs(self._raw[None], self.sfreq)[0]
            isq = self.w["aug_ref_isqrt"]
            cu, wts = _upper(cv.shape[-1])
            v = (spd_fn(isq @ cv @ isq, np.log)[..., cu[0], cu[1]] * wts).reshape(-1)
            self._ins_feats["aug"] = v / self.w["aug_sd"]
        if "tsgk" in self._ins_views:
            # rank-reduced tangent view (round 15; reference track2/insession_stream15.rank_view): each band's
            # covariance is projected onto the top k principal directions of that band's reference before the
            # log map and mapped back to the channel layout; upper triangle and scaling as the tsg view. A 4-s
            # window cannot support a full 41-channel covariance per 4-Hz band; the heads learn faster from it.
            if self._rank_proj is None:
                wv, U = np.linalg.eigh(np.asarray(self.w["tsg_ts_ref"], np.float64))
                k = int(c["insession"].get("rank_k", 20))
                Uk = U[..., -k:]
                self._rank_proj = (np.swapaxes(Uk / np.sqrt(wv[..., None, -k:]), -1, -2), Uk)
            Wp, Uk = self._rank_proj
            Cb = band_covs(np.asarray(self._raw, np.float64)[None], self.sfreq)[0]
            Tk = Uk @ spd_fn(Wp @ Cb @ np.swapaxes(Wp, -1, -2), np.log) @ np.swapaxes(Uk, -1, -2)
            cu, wts = _upper(Tk.shape[-1])
            self._ins_feats["tsgk"] = (Tk[:, cu[0], cu[1]] * wts).reshape(-1) / np.asarray(self.w["tsg_pool_sd"], np.float64).reshape(-1)
        cs = band_covs(self._raw[None], self.sfreq, STATE_BAND)[0, 0]
        isq = self.w["state_ref_isqrt"]
        cu, wts = _upper(cs.shape[-1])
        state = spd_fn(isq @ cs @ isq, np.log)[cu[0], cu[1]] * wts
        if c["insession"].get("state_unscaled"):     # one scalar instead of a per-coordinate sd: nearest neighbours
            state = state / np.sqrt(np.mean(np.asarray(self.w["state_sd"], np.float64) ** 2))   # stay within the run
        else:
            state = state / self.w["state_sd"]
        return t, state

    def _step_pcond2(self, c, heads, pool, post, g, raw, B, clock):
        """v15 composition (reports/track2/v15.md): person-conditioned S / F / I / R terms and the opt-in levers
        pcond2_agree (classical gate x [CAR arg-max = SF arg-max]), pcond2_shrink (classical gate x (1 - g_SF / 2))
        and pcond2_reweight (every deep weight x (1 + g_SF)). Without levers it is the plain composition."""
        B.tick()
        Q = self.pcond2
        dS = dF = dI = dR = None
        gsf, top = 0., None
        if B.active("deep"):
            t0 = clock()
            Q.ext_gate = float(self._rec_gate) if (self._rec_gate is not None and (c.get("rec") or {}).get("deep_gate")) else None   # known4
            Q.align(raw)
            dS, dF = Q.step_sf()
            gsf, top = Q.g_sf, int(np.argmax(Q.post_sf))
            B.record("deep", clock() - t0)
            # recognised person: router or deep person classifier confident, and both name the same person
            rk = (c.get("rec") or {}).get("known", "rec x deep") if self._rec_gate is not None else None
            if rk == "rec":                 # known4: the recogniser's gate alone
                self._known = float(self._rec_gate)
            elif rk == "rec x deep":        # known4: the recogniser's gate, and the deep classifier names the same person
                self._known = float(self._rec_gate) * float(self._rec_top == top)
            elif rk == "or":                # known4: the earlier gate, or the recogniser's where the deep classifier names its person
                self._known = max(max(self._known, float(gsf)) * float(int(np.argmax(post)) == top), float(self._rec_gate) * float(self._rec_top == top))
            else:
                self._known = max(self._known, float(gsf)) * float(int(np.argmax(post)) == top)
        if c.get("pcond2_agree") and top is not None and int(np.argmax(post)) != top:
            g = 0.
        if c.get("pcond2_shrink"):
            g = g * (1. - 0.5 * gsf)
        mix = post @ heads
        # cfg "sf_recognise": {"thr", "nmin", "route", "known"} (reports/track2/known-failure-analysis.md; reference
        # track2/known2_submission.py): recognition by the deep person classifier alone. The classical router reads
        # un-centred covariance features and can name the wrong released person with full confidence in a later
        # session; the deep classifier works on the aligned signal. Once the running mean of its gate over the
        # delivered windows exceeds thr (and more than nmin windows were seen), its top person is used: "route"
        # mixes that person's classical head in with w_max * max(router gate if it agrees, g_SF); "known" hands
        # max(router gate if it agrees, g_SF) to the in-session heads as the recognition gate.
        sr = c.get("sf_recognise")
        self._sf_person = None
        if self._rec_gate is not None and (c.get("rec") or {}).get("route") == "or" and c["w_max"] * float(self._rec_gate) > g:
            g = c["w_max"] * float(self._rec_gate)      # known4: the recogniser routes where the logistic router is weaker
            mix = heads[self._rec_top]
        if sr and top is not None and (self._rec_gate is None or (c.get("rec") or {}).get("keep_sf")):
            self._sf_sum += float(gsf)
            self._sf_n += 1
            if self._sf_n > int(sr.get("nmin", 5)) and self._sf_sum / self._sf_n > float(sr.get("thr", 0.95)):
                self._sf_person = top
                if sr.get("route"):
                    g = c["w_max"] * max(g / c["w_max"], float(gsf)) if c["w_max"] > 0 else 0.
                    if int(np.argmax(post)) != top:
                        mix = heads[top]
                if sr.get("known"):
                    self._known = max(self._known, float(gsf))
        p = (1. - g) * heads.mean(0) + g * mix
        p = (1. - c["w_pool"]) * p + c["w_pool"] * pool
        m = (1. + gsf) if c.get("pcond2_reweight") else 1.
        if dS is not None:
            p = p + m * (c["deep_w"] * dS + c["fbc_w"] * dF)
        if self.reve is not None and B.active("reve"):
            t0 = clock()
            if "R" in Q.keys and dS is not None:
                p = p + m * c["reve_w"] * Q.step_reve(bool(c.get("pcond2_bf16")))
            elif "R" not in Q.keys:
                p = p + m * c["reve_w"] * self.reve.obj.step(raw)
            B.record("reve", clock() - t0)
        if self.inc is not None and B.active("inc"):
            t0 = clock()
            if "I" in Q.keys and dS is not None:
                p = p + m * c["inc_w"] * Q.step_inc()
            elif "I" not in Q.keys:
                p = p + m * c["inc_w"] * self.inc.obj.step(raw)
            B.record("inc", clock() - t0)
        return self._finish(p)

    def _prepare(self, X):
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError("Expected EEG batch (B, C, T)")
        if self.n_in is not None and X.shape[1] != self.n_in:
            raise ValueError(f"Batch has {X.shape[1]} channels, meta lists {self.n_in}")
        if self.fill:
            X = X[:, [max(i, 0) for i in self.order]]
            for i, nb in self.fill.items():
                X[:, i] = X[:, nb].mean(1)
        else:
            X = X[:, self.order]
        if self.resample is not None:
            X = resample_poly(X, self.resample[0], self.resample[1], axis=-1)
        if X.shape[-1] > self.n_times:
            X = X[..., :self.n_times]
        elif X.shape[-1] < self.n_times:
            X = np.pad(X, ((0, 0), (0, 0), (0, self.n_times - X.shape[-1])), mode="edge")
        return np.nan_to_num(X, nan=0., posinf=0., neginf=0.)

    def decision(self, X):
        X = self._prepare(X)
        out = np.empty((len(X), self.K))
        for start in range(0, len(X), 64):
            F = block_features(X[start:start + 64], self.sfreq, self.views, self.ts_isqrt, self.threads)
            for i in range(len(F[self.views[0]])):
                out[start + i] = self.step({b: F[b][i] for b in self.views}, X[start + i])
        return out

    @torch.inference_mode()
    def predict(self, X):
        proba = self.decision(X)
        pred = self.classes[proba.argmax(1)] if len(proba) else np.empty(0, np.int64)
        return torch.as_tensor(pred, dtype=torch.long, device=self.device)


class Solver(CompetSolver):
    name = "PNPL-ProteusStream"
    requirements = []

    def load_model(self, meta):
        with np.load(Path(meta["submission_dir"]) / "weights.npz", allow_pickle=False) as w:
            weights = {k: w[k] for k in w.files}
        return StreamModel(weights, meta)
