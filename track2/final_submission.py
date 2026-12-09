"""Track 2 final (sealed) submission: EEG-routed per-person filter-bank decoder.

This file is BOTH the inference code copied verbatim into the submission ZIP
as `submission.py` and the feature library imported by
track2/final_pipeline.py for training, so train/test features are identical.

Inference (numpy/scipy only, CPU; torch only at the API boundary):
  1. map channels by name from meta["ch_names"] to the checkpoint montage
     (extra channels such as EMG/EOG are ignored; missing ones are an error),
     resample if meta["sfreq"] differs from the trained rate;
  2. per window: filter-bank log-Euclidean features (warm-up model, per-window
     channel normalization) and filter-bank OAS covariances;
  3. subject router (multinomial LR on the log-Euclidean features) picks the
     calibrated person; if its max probability < `fallback_threshold`, the
     pooled all-person model is used instead ("unknown person");
  4. that person's head: tangent space at the person's calibration reference
     ("ts"), log-Euclidean features ("le"), or their probability average ("ens").
Optional, default OFF (`adaptive=False`): stateful unsupervised re-centering.
Per routed person, a running Riemannian mean of that person's incoming test
covariances (prior = calibration reference with weight k0) replaces the fixed
reference; log-Euclidean features are re-centred with a running mean. Updates
are causal (window i is predicted before it updates the state) and windows are
processed sequentially, so predictions do not depend on the batch split.

Weights: a single `weights.npz` of plain arrays (allow_pickle=False) plus a
JSON config string. No training, downloads, or file writes at inference.
"""
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

from benchmark_utils.base_solver import CompetSolver

FORMAT_VERSION = 1
LE_BANDS = ((4., 8.), (8., 12.), (12., 16.), (16., 22.), (22., 30.), (30., 40.), (8., 30.))
TS_BANDS = ((4., 8.), (8., 12.), (12., 16.), (16., 20.), (20., 24.), (24., 30.), (30., 38.))
CHANNEL_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8",
                   "T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def _sos(lo, hi, sfreq):
    if not 0 < lo < hi < sfreq / 2:
        raise ValueError(f"Band {(lo, hi)} incompatible with sfreq={sfreq}")
    return butter(4, (lo, hi), fs=sfreq, btype="bandpass", output="sos")


def _upper(c):
    iu = np.triu_indices(c)
    return iu, np.where(iu[0] == iu[1], 1., np.sqrt(2.))


def spd_fn(C, fn):
    """Apply a scalar function to the eigenvalues of symmetric matrices (..., c, c)."""
    w, v = np.linalg.eigh(C)
    return (v * fn(np.maximum(w, 1e-12))[..., None, :]) @ np.swapaxes(v, -1, -2)


def le_features(X, sfreq, bands=LE_BANDS, shrinkage=0.05):
    """Warm-up log-Euclidean filter-bank features (trial-local, gain invariant)."""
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
        f = sosfiltfilt(_sos(lo, hi, sfreq), X, axis=-1)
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
    """OAS-shrunk spatial covariance per band: (n, n_bands, c, c)."""
    X = np.asarray(X, dtype=np.float64)
    n, c, t = X.shape
    eye = np.eye(c)
    out = np.empty((n, len(bands), c, c))
    for b, (lo, hi) in enumerate(bands):
        f = sosfiltfilt(_sos(lo, hi, sfreq), X, axis=-1)
        f -= f.mean(axis=-1, keepdims=True)
        S = f @ f.swapaxes(-1, -2) / t
        mu = np.trace(S, axis1=-2, axis2=-1) / c
        alpha = np.mean(S ** 2, axis=(-2, -1))
        den = (t + 1.) * (alpha - mu ** 2 / c)
        shr = np.where(den > 0, np.minimum((alpha + mu ** 2) / np.maximum(den, 1e-300), 1.), 1.)
        C = (1. - shr)[:, None, None] * S + (shr * mu)[:, None, None] * eye
        # relative ridge keeps flat/dead windows SPD
        C += (1e-8 * np.maximum(mu, 1e-30))[:, None, None] * eye
        out[:, b] = C
    return out


def ts_features(covs, isqrt_ref):
    """Tangent space at the reference: log(ref^-1/2 C ref^-1/2), upper triangle."""
    c = covs.shape[-1]
    iu, wts = _upper(c)
    Wc = isqrt_ref @ covs @ isqrt_ref
    L = spd_fn(Wc, np.log)
    return L[..., iu[0], iu[1]].reshape(len(covs), -1) * np.tile(wts, covs.shape[1])


def geodesic(A, B, t):
    """Riemannian geodesic A #_t B for stacks of SPD matrices."""
    As = spd_fn(A, np.sqrt)
    Ai = spd_fn(A, lambda w: 1. / np.sqrt(w))
    return As @ spd_fn(Ai @ B @ Ai, lambda w: w ** t) @ As


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def linear_logits(F, mean, scale, coef, intercept):
    return ((F - mean) / scale) @ coef.T + intercept


def _norm(name):
    return str(name).strip().upper().replace("EEG", "").strip(" -_")


def channel_order(meta_names, ckpt_names):
    """Indices into the incoming channels for each checkpoint channel (by name)."""
    lookup = {}
    for i, n in enumerate(meta_names):
        lookup.setdefault(_norm(n), i)
    order, missing = [], []
    for ch in ckpt_names:
        k = _norm(ch)
        alias = _norm(CHANNEL_ALIASES.get(str(ch).strip(), ch))
        if k in lookup:
            order.append(lookup[k])
        elif alias in lookup:
            order.append(lookup[alias])
        else:
            missing.append(ch)
    if missing:
        raise ValueError(f"Input lacks checkpoint channels {missing}; retrain for this montage")
    return order


class RoutedModel:
    """Router -> per-person head, pooled fallback, optional adaptive re-centering."""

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
        self.K = len(self.classes)
        self.S = len(cfg["subjects"])
        if meta.get("n_classes") is not None and int(meta["n_classes"]) != self.K:
            raise ValueError(f"Checkpoint has {self.K} classes, task has {meta['n_classes']}")
        names = meta.get("ch_names")
        if names is None:
            if int(meta.get("n_chans", -1)) != len(cfg["ch_names"]):
                raise ValueError("No channel names and channel count differs from checkpoint")
            self.order = list(range(len(cfg["ch_names"])))  # assume checkpoint order
        else:
            self.order = channel_order(list(names), cfg["ch_names"])
        self.n_in = None if names is None else len(names)
        self.resample = None
        if abs(self.in_sfreq - self.sfreq) > 1e-6:
            fr = Fraction(self.sfreq / self.in_sfreq).limit_denominator(1000)
            self.resample = (fr.numerator, fr.denominator)
        # Covariance features are length-agnostic, but refuse windows far from
        # the trained length (< 1 s or > 4x) since they mean a different task.
        n_times = meta.get("n_times")
        if n_times is not None:
            eff = float(n_times) * self.sfreq / self.in_sfreq
            if not self.sfreq <= eff <= 4 * float(cfg["n_times"]):
                raise ValueError(f"n_times={n_times} at {self.in_sfreq} Hz incompatible with "
                                 f"checkpoint ({cfg['n_times']} at {self.sfreq} Hz)")
        self.ts_isqrt = spd_fn(w["ts_ref"], lambda x: 1. / np.sqrt(x)) if "ts_ref" in w else None
        self.reset()

    def reset(self):
        """Forget adaptive state (running references) — call between test runs."""
        w = self.w
        self.state_ref = w["ts_ref"].copy() if "ts_ref" in w else None
        self.state_center = w["ada_le_center"].copy() if "ada_le_center" in w else None
        self.state_n = np.zeros(self.S)

    def _lin(self, prefix, F, s=None):
        w = self.w
        take = (lambda a: a) if s is None else (lambda a: a[s])
        return linear_logits(F, take(w[prefix + "_mean"]), take(w[prefix + "_scale"]),
                             take(w[prefix + "_coef"]), take(w[prefix + "_intercept"]))

    def need_covs(self):
        kind = self.cfg["adapt_head"] if self.cfg["adaptive"] else self.cfg["head"]
        return kind in ("ts", "ens")

    def features(self, X):
        X = np.asarray(X, dtype=np.float64)
        le = le_features(X, self.sfreq)
        covs = band_covs(X, self.sfreq) if self.need_covs() else None
        return le, covs

    def router_proba(self, le):
        return softmax(self._lin("router", le))

    def pooled_proba(self, le):
        return softmax(self._lin("pooled", le))

    def head_proba(self, s, le, covs):
        kind = self.cfg["head"]
        p = []
        if kind in ("le", "ens"):
            p.append(softmax(self._lin("le", le, s)))
        if kind in ("ts", "ens"):
            p.append(softmax(self._lin("ts", ts_features(covs, self.ts_isqrt[s]), s)))
        return np.mean(p, axis=0)

    def adaptive_proba(self, s, le, covs):
        """One window (le: (1,D), covs: (1,B,c,c)) with person s's running state."""
        kind = self.cfg["adapt_head"]
        p = []
        if kind in ("le", "ens"):
            p.append(softmax(self._lin("ada_le", le - self.state_center[s], s)))
        if kind in ("ts", "ens"):
            isq = spd_fn(self.state_ref[s], lambda x: 1. / np.sqrt(x))
            p.append(softmax(self._lin("ada_ts", ts_features(covs, isq), s)))
        return np.mean(p, axis=0)

    def adaptive_update(self, s, le, covs):
        n = self.state_n[s]
        t = max(1. / (float(self.cfg["k0"]) + n + 1.), float(self.cfg["min_step"]))
        if self.state_center is not None:
            self.state_center[s] = (1. - t) * self.state_center[s] + t * le[0]
        if covs is not None and self.state_ref is not None:
            self.state_ref[s] = geodesic(self.state_ref[s], covs[0], t)
        self.state_n[s] = n + 1

    def predict_proba_features(self, le, covs, forced_subject=None):
        """Class probabilities (n, K) and routed person index (-1 = pooled fallback).

        `forced_subject` (validation only): per-window true person index; bypasses
        the router (oracle routing). Never available on the platform.
        """
        n = len(le)
        cfg = self.cfg
        if forced_subject is not None:
            route = np.asarray(forced_subject, dtype=int)
            rp = None
        else:
            rp = self.router_proba(le)
            route = rp.argmax(1)
            route = np.where(rp.max(1) < float(cfg["fallback_threshold"]), -1, route)
        out = np.zeros((n, self.K))
        fb = route < 0
        if fb.any():
            out[fb] = self.pooled_proba(le[fb])
        if cfg["adaptive"]:
            for i in np.flatnonzero(~fb):
                s = route[i]
                out[i] = self.adaptive_proba(s, le[i:i + 1], None if covs is None else covs[i:i + 1])[0]
                self.adaptive_update(s, le[i:i + 1], None if covs is None else covs[i:i + 1])
        elif cfg["routing"] == "soft" and rp is not None:
            keep = ~fb
            if keep.any():
                acc = np.zeros((keep.sum(), self.K))
                for s in range(self.S):
                    acc += rp[keep, s:s + 1] * self.head_proba(
                        s, le[keep], None if covs is None else covs[keep])
                out[keep] = acc
        else:
            for s in np.unique(route[~fb]):
                m = route == s
                out[m] = self.head_proba(s, le[m], None if covs is None else covs[m])
        return out, route

    def _prepare(self, X):
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError("Expected EEG batch (B, C, T)")
        if self.n_in is not None and X.shape[1] != self.n_in:
            raise ValueError(f"Batch has {X.shape[1]} channels, meta lists {self.n_in}")
        X = X[:, self.order]
        if self.resample is not None:
            X = resample_poly(X, self.resample[0], self.resample[1], axis=-1)
        return np.nan_to_num(X, nan=0., posinf=0., neginf=0.)

    def decision(self, X):
        X = self._prepare(X)
        probs = []
        for start in range(0, len(X), 64):
            le, covs = self.features(X[start:start + 64])
            probs.append(self.predict_proba_features(le, covs)[0])
        return np.concatenate(probs) if probs else np.empty((0, self.K))

    @torch.inference_mode()
    def predict(self, X):
        proba = self.decision(X)
        return torch.as_tensor(self.classes[proba.argmax(1)] if len(proba) else
                               np.empty(0, np.int64), dtype=torch.long, device=self.device)


class Solver(CompetSolver):
    name = "PNPL-RoutedFB"
    requirements = []

    def load_model(self, meta):
        with np.load(Path(meta["submission_dir"]) / "weights.npz", allow_pickle=False) as w:
            weights = {k: w[k] for k in w.files}
        return RoutedModel(weights, meta)
