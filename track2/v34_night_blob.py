"""gated-v34: the night pipeline's arrays as the package file night.pt (format "night-m1-v1", read by
proteus_submission.NightBranch with torch.load(weights_only=True): plain tensors, strings, numbers, lists and dicts).

Contents: four encoder state dicts (track2/night_core.build_net "sf"), their heads, the alignment prior (float64, mean
training-session covariance), eps and k0, the two linear read-outs dc and bpt_1 (fold key dropped; weights transposed: "dc/WT", "dc/b", ...), the
encoder configuration and the learner settings (m1_prm of track2/night_port_cfg.json).

  # shipped arrays: encoders trained on all ten people (track2/v34_night_modal.py, fold ALL) + read-outs fitted on all ten
  .venv/bin/python -m track2.v34_night_blob --enc .cache/track2/v34/enc --fold ALL --static .cache/track2/v34/static_ALL.npz \
      --out artifacts/track2/night-v34-all.pt
  # a fold blob from the reference's own blob (pnpl-track2-night:/port/y1/<fold>.pt, night_ref.build_blob)
  .venv/bin/python -m track2.v34_night_blob --ref /tmp/v34/port/P02.pt --out /tmp/v34/port/P02-pkg.pt
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "track2/night_port_cfg.json").read_text())
FORMAT = "night-m1-v1"


def _t(a, dtype=None):
    import torch
    a = np.asarray(a) if dtype is None else np.asarray(a, dtype)
    return torch.as_tensor(np.ascontiguousarray(a)).clone()


def make(enc, head_w, head_b, prior, statics, fold, eps=1e-3, k0=1.0, enc_cfg=None, prm=None):
    """enc: list of state dicts (tensors); statics: {"dc/<fold>/W": array, ...} or already without the fold."""
    import torch
    st = {}
    for k, v in statics.items():
        parts = k.split("/")
        if parts[0] not in ("dc", "bpt_1"):
            continue
        name = f"{parts[0]}/{parts[-1]}"
        if len(parts) == 3 and parts[1] != fold:
            raise ValueError(f"read-out {k} is not of fold {fold}")
        if parts[-1] == "W":
            # the read-out weights are stored transposed and C-contiguous: the reference computes Z @ W.T with W as
            # LogisticRegression leaves it (Fortran order), i.e. with a C-contiguous (d, 3) right factor; float32 BLAS
            # results depend on that layout, so the package uses exactly it ("WT")
            v = np.asarray(v)
            if not (v.flags.f_contiguous and not v.flags.c_contiguous):
                raise ValueError(f"read-out {k}: expected the Fortran-ordered coefficients of LogisticRegression")
            st[f"{parts[0]}/WT"] = _t(v.T, np.float32)
        else:
            st[name] = _t(v, np.float32)
    if sorted(st) != sorted(f"{a}/{b}" for a in ("dc", "bpt_1") for b in ("WT", "b", "var", "mean")):
        raise ValueError(f"read-outs incomplete: {sorted(st)}")
    return dict(format=FORMAT, fold=str(fold), enc_cfg=dict(enc_cfg or CFG["enc_cfg"]), prm=json.loads(json.dumps(prm or CFG["m1_prm"])),
                enc=[{k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else _t(v)) for k, v in sd.items()} for sd in enc],
                head_w=[_t(w, np.float32) for w in head_w], head_b=[_t(b, np.float32) for b in head_b],
                prior=_t(prior, np.float64), eps=float(eps), k0=float(k0), statics=st)


def from_ref(ref):
    """Package blob from a night_ref.build_blob dict (numpy arrays)."""
    return make([{k: v for k, v in sd.items()} for sd in ref["enc"]], ref["head_w"], ref["head_b"], ref["prior"], ref["statics"], ref["fold"],
                ref["eps"], ref["k0"], dict(ref["enc_cfg"]))


def from_runs(enc_dir, fold, seeds, static_path):
    """Package blob from train_seed outputs (<enc_dir>/<fold>_s<seed>.pt / .npz) and a read-out file."""
    import torch
    enc, hw, hb, prior = [], [], [], None
    for s in seeds:
        enc.append(torch.load(f"{enc_dir}/{fold}_s{s}.pt", map_location="cpu", weights_only=True))
        z = np.load(f"{enc_dir}/{fold}_s{s}.npz")
        hw.append(z["head_w"])
        hb.append(z["head_b"])
        if prior is not None and not np.array_equal(prior, z["prior"]):
            raise ValueError("the seeds' alignment priors differ")
        prior = z["prior"]
    with np.load(static_path) as st:
        statics = {k: st[k] for k in st.files if k.split("/")[1] == fold}
    return make(enc, hw, hb, prior, statics, fold)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="")
    ap.add_argument("--enc", default="")
    ap.add_argument("--fold", default="ALL")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--static", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.ref:
        blob = from_ref(torch.load(a.ref, map_location="cpu", weights_only=False))
    else:
        blob = from_runs(a.enc, a.fold, [int(s) for s in a.seeds.split(",")], a.static)
    torch.save(blob, a.out)
    torch.load(a.out, map_location="cpu", weights_only=True)
    print("wrote", a.out, hashlib.sha256(Path(a.out).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
