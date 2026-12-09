"""Raw view features of every released window under a known-split package's own references (CPU).

  .venv/bin/python -m track2.known2_feats S1k2 i-v26pe
  .venv/bin/python -m track2.known2_feats S1k3 i-v26

Reads artifacts/track2/known/<split>/<variant>/weights.npz (fitted on the split's training rows only by
track2/pop_known_build.py) and writes, for each of the ten classical views the
un-centred feature vector of all 2,655 windows (float32), plus the state vector of the order-robust heads; one
.npy file per view under .cache/track2/known2/feats-<split>/.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["PNPL_PROTEUS_UV"] = "1"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache/track2/known2"


def weights(split, variant=None):
    variant = variant or {"S1k2": "i-v26pe", "S1k3": "i-v26"}[split]
    with np.load(ROOT / f"artifacts/track2/known/{split}/{variant}/weights.npz", allow_pickle=False) as w:
        return {k: w[k] for k in w.files}


def load(split):
    """{view: (2655, d) float32}; memory-mapped from .cache/track2/known2/feats-<split>/ when that folder exists."""
    d = OUT / f"feats-{split}"
    if d.is_dir():
        return {f.stem.replace("_at_", "@"): np.load(f, mmap_mode="r") for f in sorted(d.glob("*.npy"))}
    with np.load(OUT / f"feats-{split}.npz") as z:
        return {k: z[k] for k in z.files}


def main():
    from track2 import proteus_package as pk
    from track2 import proteus_submission as sub
    split = sys.argv[1]
    W = weights(split, sys.argv[2] if len(sys.argv) > 2 else None)
    import json
    cfg = json.loads(str(W["config_json"]))
    X, meta, ch, sfreq = pk.load()
    views = list(cfg["views"])
    refs = {v: W[f"{v}_ts_ref"] for v in views if sub.parse_view(v)[0] == "tsg"}
    t0 = time.time()
    F = pk.raw_features(X, sfreq, views, refs)
    out = {v: F[v].astype(np.float32) for v in views}
    # state vector (StreamModel._finish_robust, state_unscaled)
    isq = W["state_ref_isqrt"]
    S = []
    for i in range(0, len(X), 128):
        cs = sub.band_covs(X[i:i + 128], sfreq, sub.STATE_BAND)[:, 0]
        cu, wts = sub._upper(cs.shape[-1])
        S.append(sub.spd_fn(isq @ cs @ isq, np.log)[:, cu[0], cu[1]] * wts)
    S = np.concatenate(S) / np.sqrt(np.mean(np.asarray(W["state_sd"], np.float64) ** 2))
    out["state"] = S.astype(np.float32)
    d = OUT / f"feats-{split}"
    d.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():            # one .npy per view (memory-mapped by load)
        np.save(d / (k.replace("@", "_at_") + ".npy"), v)
    print(split, {k: v.shape for k, v in out.items()}, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
