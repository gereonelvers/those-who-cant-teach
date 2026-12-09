"""Export and verification of the final person-conditioned ShallowNet + FBCNet (package pnpl-proteus-gated-pcond-cal).

  export <dir> <pcond.pt>   training blobs <dir>/{shallow,fbcnet}-s*.pt (track2/pcond_modal.py::final, all ten
                            people, seeds 0-7 and 100-107) -> the plain file read by submission.py PCondBranch
  verify <dir> <pcond.pt>   PCondBranch against the training modules (track2/pcond_core.predict on the same causal
                            EA, and the scoring formula of track2/pcond_confirm.py) on real streamed windows

The routing constants are those of the confirmed lead: decay 0.8, gate g0 0.95 / g_pow 3, prune 0.1.
"""

import glob
import os
import sys

import numpy as np
import torch

from track2.deep_cnn import CROP, TEST_OFFSETS

ROUTE = dict(decay=0.8, g0=0.95, g_pow=3., prune=0.1)
SHALLOW_TRUNK = {"conv_time_w": "conv_time_spat.conv_time.weight", "conv_time_b": "conv_time_spat.conv_time.bias",
                 "conv_spat_w": "conv_time_spat.conv_spat.weight", "bn_w": "bnorm.weight", "bn_b": "bnorm.bias",
                 "bn_mean": "bnorm.running_mean", "bn_var": "bnorm.running_var",
                 "cls_w": "final_layer.final.conv_classifier.weight", "cls_b": "final_layer.final.conv_classifier.bias"}


def blobs(d):
    out = {}
    for m in ("shallow", "fbcnet"):
        fs = sorted(glob.glob(os.path.join(d, f"{m}-s*.pt")))
        out[m] = [torch.load(f, map_location="cpu", weights_only=False) for f in fs]
        assert out[m], f"no {m} blobs in {d}"
    return out


def modules(blob):
    """Rebuild the training modules (pcond_core.build) of one blob, eval mode."""
    from track2 import pcond_core as pc
    ms = []
    for st in blob["states"]:
        m = pc.build(blob["model"], 41, len(blob["people"]), True)
        m.load_state_dict(st)
        ms.append(m.eval())
    return ms


def _heads(ms, R_shape):
    H = {k: [] for k in ("W", "b", "gamma", "beta", "dW", "db", "id_w", "id_b")}
    for m in ms:
        h = m.final_layer
        W = (h.final.conv_classifier.weight if hasattr(h.final, "conv_classifier") else h.final.weight).detach()
        b = (h.final.conv_classifier.bias if hasattr(h.final, "conv_classifier") else h.final.bias).detach()
        H["W"].append(W.reshape(3, *R_shape))
        H["b"].append(b)
        for k, v in (("gamma", h.gamma), ("beta", h.beta), ("dW", h.dW), ("db", h.db),
                     ("id_w", h.id_head.weight), ("id_b", h.id_head.bias)):
            H[k].append(v.detach())
    return {k: torch.stack(v).float().contiguous() for k, v in H.items()}


def export(d, dst):
    B = blobs(d)
    allb = B["shallow"] + B["fbcnet"]
    prior = allb[0]["prior"]
    for b in allb:
        assert np.array_equal(b["prior"], prior) and b["people"] == allb[0]["people"] and b["k0"] == allb[0]["k0"]
    sm = [m for b in B["shallow"] for m in modules(b)]
    fm = [m for b in B["fbcnet"] for m in modules(b)]
    trunk = {k: torch.stack([m.state_dict()[src] for m in sm]).float().contiguous() for k, src in SHALLOW_TRUNK.items()}
    sh = _heads(sm, (40, -1))
    plain = []
    for m in fm:
        conv, bn = m.spatial_conv[0], m.spatial_conv[1]
        plain.append(dict(fir=[f.detach().float().clone() for f in m.spectral_filtering.fir_list],
                          conv_w=conv.weight.detach().clone(), conv_b=conv.bias.detach().clone(),
                          bn_mean=bn.running_mean.clone(), bn_var=bn.running_var.clone(),
                          bn_w=bn.weight.detach().clone(), bn_b=bn.bias.detach().clone(), bn_eps=float(bn.eps),
                          stride_factor=int(m.stride_factor),
                          lin_w=m.final_layer.final.weight.detach().clone(),     # shared head (fuse_seeds layout)
                          lin_b=m.final_layer.final.bias.detach().clone()))
    fh = _heads(fm, (-1, 1))
    out = dict(format="pcond-plain-v1", prior=np.asarray(prior, np.float64), k0=float(allb[0]["k0"]), crop=int(CROP),
               offsets=[int(o) for o in TEST_OFFSETS], people=list(allb[0]["people"]), **ROUTE,
               seeds=dict(shallow=[s for b in B["shallow"] for s in b["seeds"]],
                          fbcnet=[s for b in B["fbcnet"] for s in b["seeds"]]),
               pc=allb[0]["pc"], shallow=dict(trunk=trunk, heads=sh), fbcnet=dict(plain=plain, heads=fh))
    torch.save(out, dst)
    print("wrote", dst, "seeds", out["seeds"], os.path.getsize(dst) / 1e6, "MB")


def reference(B, prior, k0, Xs):
    """Training-module reference for one stream Xs (n, 41, 480) in order: {"S", "F": (n, 3)} with the causal EA of
    pdeep.align and the scoring formula of track2/pcond_confirm.py."""
    from track2 import pcond_core as pc
    Xd = Xs - Xs.mean(-1, keepdims=True)
    S, n, A = k0 * prior, k0, []
    for x in Xd.astype(np.float64):
        S, n = S + x @ x.T / x.shape[-1], n + 1
        R = S / n
        R = R + 1e-3 * np.trace(R) / len(R) * np.eye(len(R))
        w, V = np.linalg.eigh(R)
        A.append(((V / np.sqrt(np.maximum(w, 1e-10))) @ V.T @ x).astype(np.float32))
    A = torch.as_tensor(np.array(A))
    ref = {}
    for key, m in (("S", "shallow"), ("F", "fbcnet")):
        outs = [pc.predict(mm, A, "cpu", True) for b in B[m] for mm in modules(b)]
        sh, pe, il = (np.mean([q[i] for q in outs], 0) for i in range(3))
        E, res = np.zeros(il.shape[1]), []
        for i in range(len(Xs)):
            E = ROUTE["decay"] * E + il[i]
            post = np.exp(E - E.max())
            post /= post.sum()
            keep = (post >= ROUTE["prune"]) | (post == post.max())
            pw = np.where(keep, post, 0.)
            pw /= pw.sum()
            g = np.clip((post.max() - ROUTE["g0"]) / (1 - ROUTE["g0"]), 0, 1) ** ROUTE["g_pow"]
            res.append((1 - g) * sh[i] + g * pw @ pe[i])
        ref[key] = np.array(res)
    return ref


def compare(B, br, Xs):
    """PCondBranch streamed from reset against reference(): (max |dp|, argmax agreements)."""
    ref = reference(B, br.prior, br.k0, Xs)
    br.reset_state()
    worst, agree = 0., []
    for j, x in enumerate(Xs):
        for key, p in zip("SF", br.step(x)):
            worst = max(worst, float(np.abs(p - ref[key][j]).max()))
            agree.append(int(p.argmax() == ref[key][j].argmax()))
    return worst, agree


def verify(d, dst, n_per=30):
    """Two real streams (P04 session 2, P09 session 1), one window at a time from reset."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:0] = [root, os.path.join(root, "vendor/competition-main")]  # submission.py imports the harness
    from track2 import proteus_submission as sub
    from track2.deep_common import load, order_key, seg_session
    B = blobs(d)
    br = sub.PCondBranch(dst)
    X, meta, _, _ = load()
    o, seg = order_key(meta), seg_session(meta)
    worst, agree = 0., []
    for s in ("P04|2", "P09|1"):
        idx = np.array([i for i in o if seg[i] == s][:n_per])
        w, a = compare(B, br, X[idx])
        worst, agree = max(worst, w), agree + a
    print(f"verify: max |dp| {worst:.2e}, argmax agreement {np.mean(agree):.3f} over {len(agree)} outputs")
    return worst, float(np.mean(agree))


if __name__ == "__main__":
    torch.set_num_threads(4)
    {"export": export, "verify": verify}[sys.argv[1]](sys.argv[2], sys.argv[3])
