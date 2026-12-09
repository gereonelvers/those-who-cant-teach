"""Stress-test Track 2 packages against plausible sealed-day contract variations.

Each scenario changes the input or meta the worker hands to load_model / predict and
streams the first windows of two sessions (P04 ses 1, P09 ses 1) one at a time, with a
fresh deep copy + reset_state per session as the official harness does. Reported per
scenario: ok / exception, prediction validity, and agreement with the unmodified run.

    HF_HUB_OFFLINE=1 .venv-official2/bin/python track2/stress_test.py artifacts/track2/pnpl-proteus-gated-v8.zip ...

PNPL_STRESS_DEVICE=cuda sets meta["device"] for every scenario (default cpu); track2/modal_stress_test.py
runs it so on a Modal GPU for packages whose deep branches are too slow on a local CPU.
"""

import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/competition-main")]

D = np.load(ROOT / "data/track2/official/proteus_windows_uv.npz")
CH = [str(c) for c in D["ch_names"]]
SUBJ, SES = D["subject"], D["session"]
ORDER = np.lexsort((D["start"], D["run"].astype(int), D["task"], SES, SUBJ))
STREAMS = [ORDER[(SUBJ[ORDER] == f"Dreyer2026Proteus/{p}") & (SES[ORDER] == "1")][:40] for p in ("P04", "P09")]


def extra_ch(X, names, k):
    rng = np.random.default_rng(0)
    return np.concatenate([X, rng.normal(0, 20, (len(X), k, X.shape[-1])).astype(np.float32)], 1), names


def scenarios():
    """name -> (transform(X, names) -> (X, names), meta overrides)."""
    def perm(X, n):
        p = np.random.default_rng(1).permutation(len(n))
        return X[:, p], [n[i] for i in p]

    def drop(k):
        def f(X, n):
            keep = [i for i, c in enumerate(n) if c not in ("FCz", "C5", "CP2", "AF4", "Pz", "F1", "P6", "TP8")[:k]]
            return X[:, keep], [n[i] for i in keep]
        return f

    def resamp(sf):
        from scipy.signal import resample_poly
        from fractions import Fraction
        fr = Fraction(sf / 120.).limit_denominator(1000)
        return lambda X, n: (resample_poly(X, fr.numerator, fr.denominator, axis=-1).astype(np.float32), n)

    return {
        "baseline": (lambda X, n: (X, n), {}),
        "permuted channel order": (perm, {}),
        "47 ch: +2 EEG (T7,T8) +2 EMG +2 EOG": (
            lambda X, n: (np.concatenate([X, np.random.default_rng(0).normal(0, 20, (len(X), 6, X.shape[-1])).astype(np.float32)], 1),
                          n + ["T7", "T8", "EMG1", "EMG2", "EOG1", "EOG2"]), {}),
        "lowercase names": (lambda X, n: (X, [c.lower() for c in n]), {}),
        "'EEG ' prefix": (lambda X, n: (X, ["EEG " + c for c in n]), {}),
        "'-M1' reference suffix": (lambda X, n: (X, [c + "-M1" for c in n]), {}),
        "'-REF' suffix + spaces": (lambda X, n: (X, [f" {c}-REF " for c in n]), {}),
        "2 channels missing": (drop(2), {}),
        "6 channels missing": (drop(6), {}),
        "sfreq 128 Hz": (resamp(128.), {"sfreq": 128.}),
        "sfreq 256 Hz": (resamp(256.), {"sfreq": 256.}),
        "window 2 samples short": (lambda X, n: (X[..., :-2], n), {}),
        "window 1 s longer": (lambda X, n: (np.pad(X, ((0, 0), (0, 0), (0, 120)), mode="edge"), n), {}),
        "float64 input": (lambda X, n: (X.astype(np.float64), n), {}),
        "volts instead of microvolts": (lambda X, n: (X * 1e-6, n), {}),
        "NaN in one channel": (lambda X, n: (np.where(np.arange(len(n))[None, :, None] == 3, np.nan, X).astype(np.float32), n), {}),
        "flat (dead) channel": (lambda X, n: (np.where(np.arange(len(n))[None, :, None] == 5, 0., X).astype(np.float32), n), {}),
        "huge artifact (5 mV burst)": (lambda X, n: (X + (np.arange(X.shape[-1]) % 97 == 0) * 5000., n), {}),
        "meta without ch_names": (lambda X, n: (X, n), {"ch_names": None}),
        "meta with subject info": (lambda X, n: (X, n), {"subject": "sub-X", "session": "4"}),
        # a stream that opens with identical windows must not poison the windows after them (v22 review, 12 Nov)
        "opens with 15 flat windows": (lambda X, n: (np.concatenate([np.zeros_like(X[:15]), X]), n), {}),
        "opens with 15 NaN windows": (lambda X, n: (np.concatenate([np.full_like(X[:15], np.nan), X]), n), {}),
        "opens with 15 repeats of one window": (lambda X, n: (np.concatenate([np.repeat(X[:1], 15, 0), X]), n), {}),
        # identical non-zero windows made the centred kernels rounding noise; an absolute threshold let an exactly
        # singular system through (v26 review, 13 Nov). Several windows, since it depended on the window.
        **{f"opens with 25 repeats of window {k}": (lambda X, n, k=k: (np.concatenate([np.repeat(X[k:k + 1], 25, 0), X]), n), {})
           for k in (7, 19, 31)},
        "device cuda requested (none available)": (lambda X, n: (X, n), {"device": "cuda" if torch.cuda.is_available() else "cpu"}),
    }


def load(pkg_dir, meta):
    spec = importlib.util.spec_from_file_location("pnpl_st_" + str(abs(hash((str(pkg_dir), time.time())))), pkg_dir / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solver = mod.Solver.__new__(mod.Solver)
    return solver.load_model({**meta, "submission_dir": pkg_dir})


def run(pkg_dir, transform, overrides):
    Xs, names = [], None
    preds = []
    t0 = time.time()
    meta = dict(sfreq=120., n_classes=3, device=os.environ.get("PNPL_STRESS_DEVICE", "cpu"))
    for idx in STREAMS:
        X, names = transform(D["X"][idx], list(CH))
        Xs.append(X)
    meta.update(ch_names=names, n_chans=Xs[0].shape[1], n_times=Xs[0].shape[-1])
    meta.update({k: v for k, v in overrides.items()})
    if meta.get("ch_names") is None:
        meta.pop("ch_names", None)
    model = load(pkg_dir, meta)
    for X in Xs:
        c = copy.deepcopy(model)
        c.reset_state()
        for i in range(len(X)):
            p = c.predict(torch.as_tensor(X[i:i + 1]))
            assert isinstance(p, torch.Tensor) and p.dtype == torch.long and tuple(p.shape) == (1,)
            preds.append(int(p[0]))
    return np.array(preds), time.time() - t0


def main():
    out = {}
    for z in sys.argv[1:]:
        tmp = Path(tempfile.mkdtemp(prefix="pnpl-stress-"))
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp)
        base = None
        rows = {}
        for name, (tr, ov) in scenarios().items():
            try:
                pred, dt = run(tmp, tr, ov)
                valid = bool(np.isin(pred, [0, 1, 2]).all())
                if base is None:
                    base = pred
                if len(pred) != len(base):          # streams with extra opening windows: compare the real windows
                    pred = pred.reshape(len(STREAMS), -1)[:, -len(base) // len(STREAMS):].ravel()
                    if len(set(pred.tolist())) < 2:
                        raise AssertionError("one class for every real window after the opening")
                agree = float((pred == base).mean())
                rows[name] = dict(ok=True, valid=valid, agree=round(agree, 3), seconds=round(dt, 1))
                print(f"{Path(z).name:34s} {name:42s} ok  agree {agree:5.2f}  {dt:5.1f}s", flush=True)
            except Exception as e:
                rows[name] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:300])
                print(f"{Path(z).name:34s} {name:42s} FAIL {type(e).__name__}: {str(e)[:120]}", flush=True)
        out[Path(z).name] = rows
        shutil.rmtree(tmp)
    path = ROOT / "reports/track2/stress-test.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
