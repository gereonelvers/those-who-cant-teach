"""Run-identity vector, plain inference for the package (numpy or torch, no model class): the 'spd' encoder with head 'eye' of
track2/runid_net.py (one learned temporal filter, covariance, fixed whitening reference, matrix logarithm, tangent vector, weights).

  W = export_plain(blob)           blob = torch.load('<fold>.pt') of track2/runid_modal.py -> dict of numpy arrays (about 24 kB as .npz)
  r = rvec(x, W)                   x (41, 480) uV, numpy -> (861,) float64, scaled so that two windows of one session are at mean squared distance 1
  r = rvec_torch(x, Wt)            the same in torch (Wt = to_torch(W, device)); x (B, 41, 480)
  python -m track2.runid_plain <variant> [fold]     equality with RunEncoder on released windows, time per window on CPU"""
import math
import numpy as np
IU = np.triu_indices(41)


def export_plain(blob):
    c = blob["cfg"]; st = blob["state"]
    assert c["kind"] == "spd" and c["head"] == "eye" and len(c["bands"]) == 1 and not c.get("bimap") and not c.get("pairw"), "plain export covers the one-filter 'spd' / 'eye' encoder"
    wgt = np.where(IU[0] == IU[1], math.exp(float(st["dw"][0])), 1.0) * math.exp(float(st["bw"][0])) / math.sqrt(len(IU[0])) * float(st["out_scale"])
    return dict(h=st["temp.weight"][0, 0, 0].numpy().astype(np.float64), scale=np.float64(c["scale"]), shrink=np.float64(min(max(math.exp(float(st["log_shrink"])), 1e-5), 0.5)), isq=blob["isq"][0, 0].numpy().astype(np.float64),
                mu=blob["mu"][0].numpy().astype(np.float64), sd=np.float64(float(blob["sd"][0, 0])), wgt=wgt.astype(np.float64), sq2=np.where(IU[0] == IU[1], 1.0, math.sqrt(2.0)))


def rvec(x, W, single=True):
    """single=True: filter and covariance in float32 as in training (the encoder's own arithmetic); False: float64 throughout (differs by about
    1 % of the vector's rms: with a shrinkage of 0.0006 the small eigenvalues of the covariance feel the rounding)."""
    ft = np.float32 if single else np.float64
    x = np.asarray(x, ft) / ft(W["scale"]); k = len(W["h"])
    y = np.lib.stride_tricks.sliding_window_view(x, k, axis=-1) @ W["h"].astype(ft)           # the filter as torch applies it (cross-correlation, no padding)
    y = y - y.mean(-1, keepdims=True); C = (y @ y.T).astype(np.float64) / y.shape[-1]; C = (1 - W["shrink"]) * C + W["shrink"] * np.trace(C) / len(C) * np.eye(len(C))
    w, v = np.linalg.eigh(W["isq"] @ C @ W["isq"]); L = (v * np.log(np.maximum(w, 1e-10))) @ v.T
    f = L[IU].astype(np.float32).astype(np.float64) * W["sq2"]                                  # the model's features are float32
    return (f - W["mu"]) / W["sd"] * W["wgt"]


def to_torch(W, device="cpu"):
    import torch
    return {k: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=device) for k, v in W.items()}


def rvec_torch(x, Wt):
    import torch
    x = x.to(torch.float32) / Wt["scale"].float(); y = torch.nn.functional.conv1d(x.reshape(-1, 1, x.shape[-1]), Wt["h"].float()[None, None]).reshape(*x.shape[:-1], -1)
    y = y - y.mean(-1, keepdim=True); C = (y @ y.transpose(-1, -2)).double() / y.shape[-1]; n = C.shape[-1]; eye = torch.eye(n, dtype=C.dtype, device=C.device)
    C = (1 - Wt["shrink"]) * C + Wt["shrink"] * torch.diagonal(C, dim1=-2, dim2=-1).mean(-1)[..., None, None] * eye
    w, v = torch.linalg.eigh(Wt["isq"] @ C @ Wt["isq"]); L = (v * torch.log(w.clamp_min(1e-10))[..., None, :]) @ v.transpose(-1, -2)
    iu = torch.as_tensor(np.stack(IU), device=C.device); f = L[..., iu[0], iu[1]].float().double() * Wt["sq2"]
    return (f - Wt["mu"]) / Wt["sd"] * Wt["wgt"]


if __name__ == "__main__":
    import io, sys, time, torch
    from track2.deep_common import load
    from track2.runid_net import load_plain, embed
    variant = sys.argv[1]; fold = sys.argv[2] if len(sys.argv) > 2 else "P01"; root = __file__.rsplit("/track2/", 1)[0]
    blob = torch.load(f"{root}/.cache/track2/runid/{variant}/{fold}.pt", weights_only=False); W = export_plain(blob); X = load()[0]; rng = np.random.default_rng(0); ix = np.sort(rng.choice(len(X), 300, replace=False))
    ref = embed(load_plain(blob), X[ix]); t0 = time.perf_counter(); out = np.array([rvec(X[i], W) for i in ix]); dt = (time.perf_counter() - t0) / len(ix)
    Wt = to_torch(W); t0 = time.perf_counter(); ot = torch.stack([rvec_torch(torch.as_tensor(X[i]), Wt) for i in ix]).numpy(); dtt = (time.perf_counter() - t0) / len(ix)
    buf = io.BytesIO(); np.savez(buf, **W)
    o64 = np.array([rvec(X[i], W, single=False) for i in ix]); from track2.runid_lib import sqdist
    print(f"{variant} {fold}: max |plain numpy - RunEncoder| = {np.abs(out - ref).max():.1e} (scale of r: rms {np.sqrt((ref ** 2).mean()):.3f}), torch: {np.abs(ot - ref).max():.1e}; float64 variant: {np.abs(o64 - ref).max():.1e}, correlation of its squared distances with the encoder's {np.corrcoef(sqdist(o64).ravel(), sqdist(ref).ravel())[0, 1]:.6f}")
    print(f"weights: {len(buf.getvalue())} bytes as .npz ({sum(np.asarray(v).size for v in W.values())} numbers); time per window on one CPU thread: numpy {1e3 * dt:.2f} ms, torch {1e3 * dtt:.2f} ms")
