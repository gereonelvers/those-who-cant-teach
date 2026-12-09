"""Export and verification of the final v15 person-conditioned networks (package pnpl-proteus-gated-v15-cal).

  export <dir> <pcond.pt> <spec>   training blobs <dir>/<model>-s*.pt (track2/v15_modal.py::final, all ten people)
                                   -> the plain file read by submission.py PCond2Branch (format pcond-plain-v2).
                                   spec: comma list of branch=variant, e.g. S=plain,F=plain,I=plain,R=plain
  verify <dir> <pcond.pt>          PCond2Branch streamed one window at a time against the training modules
                                   (v15_core.predict_variants on the same causal EA, and the routing formula of
                                   track2/v15_eval.py) on real streams (P04 session 2, P09 session 1)

Routing constants as gated-pcond-cal: decay 0.8, gate g0 0.95 / g_pow 3, prune 0.1; frc prior weight 10 windows.
"""

import glob
import os
import sys

import numpy as np
import torch

from track2.deep_cnn import CROP, TEST_OFFSETS

ROUTE = dict(decay=0.8, g0=0.95, g_pow=3., prune=0.1)
MODEL = {"S": "shallow", "F": "fbcnet", "I": "inceptionmi", "R": "reve"}
REVE_OFFSETS = (0, 30, 60)


def blobs(d, keys):
    out = {}
    for k in keys:
        fs = sorted(glob.glob(os.path.join(d, f"{MODEL[k]}-s*.pt")))
        assert fs, f"no {MODEL[k]} blobs in {d}"
        out[k] = [torch.load(f, map_location="cpu", weights_only=False) for f in fs]
    return out


def modules(blob):
    """Training modules of one blob (eval mode) and their per-seed training feature means."""
    from track2 import pcond_core as pc
    from track2 import v15_core as v
    ms = []
    for st in blob["states"]:
        if blob["model"] == "reve":
            m, _ = v.build_reve(blob["ch_names"], len(blob["people"]), {})
            missing, unexpected = m.load_state_dict(st, strict=False)
            assert not unexpected and not [k for k in missing if k.endswith((".A", ".B")) or k.startswith("head.")], \
                (unexpected, missing[:5])
        else:
            m = pc.build(blob["model"], 41, len(blob["people"]), True)
            m.load_state_dict(st)
        ms.append(m.eval())
    return ms, blob["mu"]


def _final_linear(h):
    f = h.final
    if hasattr(f, "conv_classifier"):
        return f.conv_classifier
    if hasattr(f, "fc"):
        return f.fc
    return f


def heads(ms, R_shape, head_of=lambda m: m.final_layer):
    H = {k: [] for k in ("W", "b", "gamma", "beta", "dW", "db", "id_w", "id_b")}
    for m in ms:
        h = head_of(m)
        lin = _final_linear(h)
        H["W"].append(lin.weight.detach().reshape(3, *R_shape))
        H["b"].append(lin.bias.detach())
        for k, val in (("gamma", h.gamma), ("beta", h.beta), ("dW", h.dW), ("db", h.db),
                       ("id_w", h.id_head.weight), ("id_b", h.id_head.bias)):
            H[k].append(val.detach())
    return {k: torch.stack(val).float().contiguous() for k, val in H.items()}


def export(d, dst, spec):
    from track2.deep_inception_branch import plain_seed
    from track2.pcond_final import SHALLOW_TRUNK
    var = dict(kv.split("=") for kv in spec.split(","))
    B = blobs(d, list(var))
    allb = [b for k in var for b in B[k]]
    prior = allb[0]["prior"]
    for b in allb:
        assert np.allclose(b["prior"], prior) and b["people"] == allb[0]["people"] and b["k0"] == allb[0]["k0"]
    br = {}
    for k in var:
        ms, mus = [], []
        for b in B[k]:
            m_, mu_ = modules(b)
            ms += m_
            mus += [torch.as_tensor(x).float().reshape(-1) for x in mu_]
        e = dict(variant=var[k], mu=torch.stack(mus), seeds=[s for b in B[k] for s in b["seeds"]])
        if k == "S":
            e["trunk"] = {kk: torch.stack([m.state_dict()[src] for m in ms]).float().contiguous()
                          for kk, src in SHALLOW_TRUNK.items()}
            e["heads"] = heads(ms, (40, -1))
        elif k == "F":
            plain = []
            for m in ms:
                conv, bn = m.spatial_conv[0], m.spatial_conv[1]
                plain.append(dict(fir=[f.detach().float().clone() for f in m.spectral_filtering.fir_list],
                                  conv_w=conv.weight.detach().clone(), conv_b=conv.bias.detach().clone(),
                                  bn_mean=bn.running_mean.clone(), bn_var=bn.running_var.clone(),
                                  bn_w=bn.weight.detach().clone(), bn_b=bn.bias.detach().clone(), bn_eps=float(bn.eps),
                                  stride_factor=int(m.stride_factor),
                                  lin_w=m.final_layer.final.weight.detach().clone(),
                                  lin_b=m.final_layer.final.bias.detach().clone()))
            e["plain"], e["heads"] = plain, heads(ms, (-1, 1))
        elif k == "I":
            plain = []
            for m in ms:
                h = m.final_layer
                m.final_layer = h.final            # plain_seed reads final_layer.fc
                plain.append(plain_seed(m))
                m.final_layer = h
            e["plain"], e["heads"] = plain, heads(ms, (-1, 1))
        else:  # REVE: LoRA factors + spatial head (last linear renamed as the general export), person heads apart
            states = []
            for b in B[k]:
                for st in b["states"]:
                    s2 = {kk.replace("head.5.final.", "head.5."): vv.float() for kk, vv in st.items()
                          if not kk.startswith("head.5.") or kk.startswith("head.5.final.")}
                    states.append(s2)
            e["states"], e["heads"] = states, heads(ms, (-1, 1), head_of=lambda m: m.head[-1])
            e["prior"] = np.asarray(B[k][0]["prior"], np.float64)
            e["scale"] = float(B[k][0]["cfg"]["alpha"]) / float(B[k][0]["cfg"]["rank"])
        br[k] = e
    out = dict(format="pcond-plain-v2", prior=np.asarray(prior, np.float64), k0=float(allb[0]["k0"]), crop=int(CROP),
               offsets=[int(o) for o in TEST_OFFSETS], reve_offsets=list(REVE_OFFSETS), people=list(allb[0]["people"]),
               frc_k0=10., adabn_k0=10., **ROUTE, pc=allb[0]["pc"], branches=br)
    torch.save(out, dst)
    print("wrote", dst, {k: (e["variant"], len(e["seeds"])) for k, e in br.items()}, os.path.getsize(dst) / 1e6, "MB")


def _ea(Xs, prior, k0):
    Xd = Xs - Xs.mean(-1, keepdims=True)
    S, n, A = k0 * prior, k0, []
    for x in Xd.astype(np.float64):
        S, n = S + x @ x.T / x.shape[-1], n + 1
        R = S / n
        R = R + 1e-3 * np.trace(R) / len(R) * np.eye(len(R))
        w, V = np.linalg.eigh(R)
        A.append(((V / np.sqrt(np.maximum(w, 1e-10))) @ V.T @ x).astype(np.float32))
    return torch.as_tensor(np.array(A))


def _post(L):
    E, out = np.zeros(L.shape[1]), []
    for row in L:
        E = ROUTE["decay"] * E + row
        p = np.exp(E - E.max())
        out.append(p / p.sum())
    return np.array(out)


def _mix(sh, pe, post):
    keep = (post >= ROUTE["prune"]) | (post == post.max(1, keepdims=True))
    pw = np.where(keep, post, 0.)
    pw /= pw.sum(1, keepdims=True)
    g = np.clip((post.max(1) - ROUTE["g0"]) / (1 - ROUTE["g0"]), 0, 1) ** ROUTE["g_pow"]
    return (1 - g)[:, None] * sh + g[:, None] * np.einsum("ms,msc->mc", pw, pe)


def reference(B, blob, Xs):
    """Training-module outputs for one stream Xs (n, 41, 480): {key: (n, 3)} plus the SF posterior."""
    from track2 import v15_core as v
    from track2.deep_reve import CROP as RCROP
    A = _ea(Xs, blob["prior"], blob["k0"])
    stream = [np.arange(len(Xs))]
    raw = {}
    for k, e in blob["branches"].items():
        sh, pe, il, n = 0., 0., 0., 0
        for b in B[k]:
            ms, mus = modules(b)
            for m, mu in zip(ms, mus):
                mu = torch.as_tensor(mu).float()
                if k == "R":
                    to_in = lambda xw, o: v._to_reve_t(xw)[:, :, o:o + RCROP]
                    res, idl = v.predict_variants(m, m.head[-1], A, stream, REVE_OFFSETS, RCROP, mu, ("plain", e["variant"]),
                                                  to_input=to_in)
                else:
                    res, idl = v.predict_variants(m, m.final_layer, A, stream, TEST_OFFSETS, CROP, mu, ("plain", e["variant"]))
                s_, p_ = res[e["variant"]]
                sh, pe, il, n = sh + s_, pe + p_, il + idl, n + 1
        raw[k] = (sh / n, pe / n, il / n)
    pSF = _post(raw["S"][2] + raw["F"][2])
    out = {}
    for k, (sh, pe, il) in raw.items():
        out[k] = _mix(sh, pe, _post(il) if k in ("S", "F") else pSF)
    return out


def verify(d, dst, n_per=30):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:0] = [root, os.path.join(root, "vendor/competition-main")]
    from track2 import proteus_submission as sub
    from track2.deep_common import load, order_key, seg_session
    blob = torch.load(dst, map_location="cpu", weights_only=False)
    keys = list(blob["branches"])
    B = blobs(d, keys)
    X, meta, ch, _ = load()
    reve = None
    if "R" in keys:
        # the general REVE branch only lends its encoder: any LoRA blob with the same scale and prior will do
        src = sorted(glob.glob(os.path.join(root, "artifacts/track2/deep-pilot/final-reve-lora16-s6*.pt")))
        tmp = os.path.join(os.path.dirname(dst), "_verify_reve.pt")
        blobR = dict(cfg=dict(mode="lora", rank=16, alpha=32, k0=2.), prior=blob["prior"], ch_names=ch,
                     states=blob["branches"]["R"]["states"][:1])
        torch.save(blobR, tmp)
        reve = sub.ReveBranch(tmp, n_crops=3)
        os.remove(tmp)
    br = sub.PCond2Branch(dst, reve=reve)
    o, seg = order_key(meta), seg_session(meta)
    worst, agree = 0., []
    for s in ("P04|2", "P09|1"):
        idx = np.array([i for i in o if seg[i] == s][:n_per])
        ref = reference(B, blob, X[idx])
        br.reset_state()
        for j, x in enumerate(X[idx]):
            br.align(x)
            got = dict(zip("SF", br.step_sf()))
            if "I" in keys:
                got["I"] = br.step_inc()
            if "R" in keys:
                got["R"] = br.step_reve()
            for k, p in got.items():
                worst = max(worst, float(np.abs(p - ref[k][j]).max()))
                agree.append(int(p.argmax() == ref[k][j].argmax()))
    print(f"verify: max |dp| {worst:.2e}, argmax agreement {np.mean(agree):.3f} over {len(agree)} outputs")
    return worst, float(np.mean(agree))


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        verify(sys.argv[2], sys.argv[3])
