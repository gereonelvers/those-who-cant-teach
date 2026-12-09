"""InceptionMI branch for Track 2: plain-torch inference (no braindecode) + export.

Training (track2/deep_cnn.py, model "inceptionmi") uses braindecode 1.8.1
EEGInceptionMI(n_chans=41, n_times=440, sfreq=120, input_window_seconds=440/120): kernel unit 12
samples, inception modules of a 1x1 bottleneck -> five convs (kernels 12/36/60/84/108, padding
"same") plus a max-pool (1 x 12, stride 1, padding 6) -> 1x1 conv branch, BatchNorm, ReLU;
initial module + 2 modules, residual 1 (1x1 conv, BN, ReLU on the input), 3 modules, residual 2,
average pool over the 440 samples, linear -> 3 logits. The model has no weight parametrisations,
so the effective weights are the state dict itself.

`export(src, dst)` (needs braindecode once, offline) turns a training blob (track2/modal_deep.py,
one state dict per seed) into plain tensors per seed (format "inceptionmi-plain-v1"). The
inference code (`InceptionBranch`, torch + numpy only) lives in track2/proteus_submission.py,
because the submission contract allows no Python module besides submission.py.

Per window (streaming, InceptionBranch.step): demean channels -> causal per-session EA (prior
weight k0, prior from the blob) -> crops of 440 samples at offsets (0, 20, 40) -> per seed
softmax of the crop-mean logits -> mean over seeds (deep_cnn.predict / run_fold exactly). All seeds
run as one grouped forward pass (`fuse_inception`).

  python -m track2.deep_inception_branch export <train_blob.pt> <plain_blob.pt>
  python -m track2.deep_inception_branch verify <train_blob.pt> <plain_blob.pt>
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
    INC_CROP as CROP, INC_OFFSETS as OFFSETS, InceptionBranch, fuse_inception, inception_logits_fused)


# ---------------------------------------------------------------- export / verify (braindecode)
def _models(src):
    from track2.deep_cnn import make_model
    blob = torch.load(src, map_location="cpu", weights_only=False)
    assert blob["cfg"].get("model") == "inceptionmi", blob["cfg"]
    ms = []
    for st in blob["states"]:
        m = make_model("inceptionmi", 41, CROP)
        m.load_state_dict(st)
        ms.append(m.eval())
    return blob, ms


def _bn(bn):
    return dict(bn_mean=bn.running_mean.clone(), bn_var=bn.running_var.clone(), bn_w=bn.weight.detach().clone(),
                bn_b=bn.bias.detach().clone(), bn_eps=float(bn.eps))


def plain_seed(m):
    """Plain parameter dict of one eval-mode braindecode EEGInceptionMI."""
    assert not any(hasattr(mod, "parametrizations") for mod in m.modules()), "unexpected parametrisation"
    d = lambda t: t.detach().clone().float()
    mods = [m.initial_inception_module, *m.intermediate_inception_modules_1, *m.intermediate_inception_modules_2]
    ku = int(mods[0].pooling.kernel_size[1])
    for im in mods:
        assert int(im.pooling.kernel_size[1]) == ku and int(im.pooling.padding[1]) == ku // 2
        assert isinstance(im.activation, torch.nn.ReLU)
    return dict(
        kernel_unit=ku, n_times=int(m.ave_pooling.kernel_size[1]),
        mods=[dict(bott_w=d(im.bottleneck.weight), bott_b=d(im.bottleneck.bias),
                   conv_w=[d(c.weight) for c in im.conv_list], conv_b=[d(c.bias) for c in im.conv_list],
                   pool_w=d(im.pooling_conv.weight), pool_b=d(im.pooling_conv.bias), **_bn(im.bn)) for im in mods],
        res=[dict(conv_w=d(r.conv.weight), conv_b=d(r.conv.bias), **_bn(r.bn))
             for r in (m.residual_block_1, m.residual_block_2)],
        fc_w=d(m.final_layer.fc.weight), fc_b=d(m.final_layer.fc.bias))


def export(src, dst):
    blob, ms = _models(src)
    out = dict(format="inceptionmi-plain-v1", cfg=blob["cfg"], seeds=blob["seeds"], prior=blob["prior"],
               people=blob.get("people"), plain=[plain_seed(m) for m in ms])
    torch.save(out, dst)
    return dst


def verify(src, dst, n=40, device="cpu"):
    """Compare the plain fused branch with braindecode on real streamed windows (P04 s2, P09 s1):
    the reference is deep_cnn.predict's computation (per seed softmax of the crop-mean logits,
    mean over seeds), on the same causally aligned windows."""
    from track2.deep_common import causal_ea, covs, load, order_key, seg_session
    blob, ms = _models(src)
    br = InceptionBranch(dst, n_crops=3, device=device)
    X, meta, _, _ = load()
    o = order_key(meta)
    seg = seg_session(meta)
    idx = []
    for s in ("P04|2", "P09|1"):
        idx += [i for i in o if seg[i] == s][:n // 2]
    # training / eval alignment (deep_cnn.prepare: demean, causal_ea with the blob prior) of the same rows
    Xd = X[idx] - X[idx].mean(-1, keepdims=True)
    sub = {k: v[idx] for k, v in meta.items()}
    A_ref = causal_ea(Xd, covs(Xd), sub, np.arange(len(idx)), np.asarray(blob["prior"], np.float64),
                      k0=float(blob["cfg"].get("k0", 2.)))
    dp, da, agree, last = 0., 0., [], None
    for j, i in enumerate(idx):
        if seg[i] != last:
            br.reset_state()
            last = seg[i]
        a = br.align(X[i])[None]
        da = max(da, float(np.abs(a[0] - A_ref[j]).max() / np.abs(A_ref[j]).max()))
        for offs in ((0, 20, 40), (20,)):
            with torch.inference_mode():
                xa = torch.as_tensor(a)
                ref = sum(torch.softmax(sum(m(xa[..., q:q + CROP]) for q in offs) / len(offs), -1) for m in ms) / len(ms)
            got = br.probs_aligned(a, offs).cpu()
            dp = max(dp, float((ref - got).abs().max()))
            agree.append(int(ref.argmax()) == int(got.argmax()))
    print(f"{len(idx)} windows x (3-crop, 1-crop), {len(ms)} seeds, {device}: max |dprob| {dp:.2e}, "
          f"EA vs deep_cnn.prepare max rel {da:.1e}, "
          f"argmax agree {np.mean(agree):.3f}")
    return dp


if __name__ == "__main__":
    if sys.argv[1] == "export":
        print(export(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == "verify":
        verify(sys.argv[2], sys.argv[3], device=sys.argv[4] if len(sys.argv) > 4 else "cpu")
