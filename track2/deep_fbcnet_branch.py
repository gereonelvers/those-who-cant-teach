"""FBCNet branch for Track 2: plain-torch inference (no braindecode, no torchaudio) + export.

Training (track2/deep_cnn.py, model "fbcnet") uses braindecode 1.8.1 FBCNet(n_chans=41,
n_times=440, sfreq=120): 9 FIR band-pass filters 4-40 Hz (MNE firwin design, zero phase,
applied by FFT convolution, mode "same") -> grouped spatial conv (41 x 1, 32 filters per band,
max-norm 2) -> BatchNorm -> SiLU -> 4 temporal segments -> log(var) (unbiased, clamped
1e-6..1e6) -> linear (max-norm 0.5) -> 3 logits.

`export(src, dst)` (needs braindecode once, offline) turns a training blob (state dicts with
weight parametrizations) into plain tensors: FIR taps, the *effective* (max-norm applied)
conv / linear weights, BatchNorm statistics. The inference code (`FBCNetBranch`, torch + numpy
only) lives in track2/proteus_submission.py, because the submission contract allows no Python
module besides submission.py; it is re-exported here under its old names.

Per window (streaming, FBCNetBranch.step): demean channels -> causal per-session EA (prior
weight k0, prior from the blob) -> crops of 440 samples at offsets (0, 20, 40) [n_crops=3] or
(20,) [n_crops=1] -> mean logits over crops and seeds -> softmax.

Inference runs on `device` (the worker's meta["device"]). All seeds are fused into a single
grouped forward pass (`fuse_seeds`; shared or per-seed FIR banks), which equals the per-seed loop
up to float rounding; the banks' spectra are cached per FFT length.

  python -m track2.deep_fbcnet_branch export <train_blob.pt> <plain_blob.pt>
  python -m track2.deep_fbcnet_branch verify <train_blob.pt> <plain_blob.pt>
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _h in ("vendor/competition-main", "vendor/competition"):  # benchmark_utils for proteus_submission
    if (_ROOT / _h).is_dir() and str(_ROOT / _h) not in sys.path:
        sys.path.append(str(_ROOT / _h))

import numpy as np
import torch

from track2.proteus_submission import (  # noqa: E402,F401  (inference code, re-exported)
    FBC_CROP as CROP, FBC_OFFSETS as OFFSETS, FBCNetBranch, _inv_sqrt as inv_sqrt, fbcnet_forward,
    fbcnet_forward_fused, fftconvolve_same, fuse_seeds)


# ---------------------------------------------------------------- export / verify (braindecode)
def _models(src):
    from track2.deep_cnn import make_model
    blob = torch.load(src, map_location="cpu", weights_only=False)
    ms = []
    for st in blob["states"]:
        m = make_model("fbcnet", 41, CROP)
        m.load_state_dict(st)
        ms.append(m.eval())
    return blob, ms


def export(src, dst):
    blob, ms = _models(src)
    plain = []
    for m in ms:
        conv, bn = m.spatial_conv[0], m.spatial_conv[1]
        plain.append(dict(
            fir=[f.detach().float().clone() for f in m.spectral_filtering.fir_list],
            conv_w=conv.weight.detach().clone(), conv_b=conv.bias.detach().clone(),
            bn_mean=bn.running_mean.clone(), bn_var=bn.running_var.clone(),
            bn_w=bn.weight.detach().clone(), bn_b=bn.bias.detach().clone(), bn_eps=float(bn.eps),
            stride_factor=int(m.stride_factor),
            lin_w=m.final_layer.weight.detach().clone(), lin_b=m.final_layer.bias.detach().clone()))
    out = dict(format="fbcnet-plain-v1", cfg=blob["cfg"], seeds=blob["seeds"], prior=blob["prior"],
               people=blob.get("people"), plain=plain)
    torch.save(out, dst)
    return dst


def verify(src, dst, n=40):
    """Compare plain vs braindecode logits on real streamed windows (P04 s2, P09 s1)."""
    from track2.deep_common import load, order_key, seg_session
    blob, ms = _models(src)
    br = FBCNetBranch(dst, n_crops=3)
    X, meta, _, _ = load()
    o = order_key(meta)
    seg = seg_session(meta)
    idx = []
    for s in ("P04|2", "P09|1"):
        idx += [i for i in o if seg[i] == s][:n // 2]
    dl, dp, agree, last = 0., 0., [], None
    for i in idx:
        if seg[i] != last:
            br.reset_state()
            last = seg[i]
        a = br.align(X[i])[None]
        for offs in ((0, 20, 40), (20,)):
            with torch.inference_mode():
                xa = torch.as_tensor(a)
                crops = torch.cat([xa[..., q:q + CROP] for q in offs])
                ref = sum(m(crops).reshape(len(offs), 1, 3).mean(0) for m in ms) / len(ms)
            got = br.logits_aligned(a, offs)
            dl = max(dl, float((ref - got).abs().max()))
            dp = max(dp, float((torch.softmax(ref, -1) - torch.softmax(got, -1)).abs().max()))
            agree.append(int(ref.argmax()) == int(got.argmax()))
    print(f"{len(idx)} windows x (3-crop, 1-crop): max |dlogit| {dl:.2e}, max |dprob| {dp:.2e}, "
          f"argmax agree {np.mean(agree):.3f}")


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "export":
        print(export(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == "verify":
        verify(sys.argv[2], sys.argv[3])
