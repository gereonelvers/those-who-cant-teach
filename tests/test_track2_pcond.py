"""Opt-in person-conditioned branch of the PROTEUS stream model (pcond; reports/track2/pcond.md)."""

import numpy as np
import pytest
import torch

pytest.importorskip("braindecode")

from track2 import pcond_core as pc  # noqa: E402
from track2 import pcond_final as pf  # noqa: E402
from track2 import proteus_submission as sub  # noqa: E402

PEOPLE = ["P01", "P02", "P03"]


def fake_blobs(tmp_path, prior, scale=0.3):
    """Two blobs per network (two seeds each) with random person parameters, BatchNorm statistics and
    identity heads, in the format of pcond_core.final_train."""
    for m in ("shallow", "fbcnet"):
        for g, seeds in enumerate(([0, 1], [100, 101])):
            states = []
            for s in seeds:
                torch.manual_seed(s + 7 * g)
                net = pc.build(m, 41, len(PEOPLE), True)
                h = net.final_layer
                with torch.no_grad():
                    for p in (h.gamma, h.beta, h.db):
                        p.normal_(0, scale)
                    h.dW.normal_(0, scale / 10)
                    h.id_head.weight.normal_(0, 0.5)
                    for mod in net.modules():
                        if isinstance(mod, torch.nn.BatchNorm2d):
                            mod.running_mean.normal_(0, 0.3)
                            mod.running_var.uniform_(0.5, 2.)
                states.append({k: v.clone() for k, v in net.state_dict().items()})
            torch.save(dict(states=states, prior=prior, k0=2., people=PEOPLE, cfg={}, pc=pc.PC, seeds=seeds, model=m),
                       tmp_path / f"{m}-s{'-'.join(map(str, seeds))}.pt")


@pytest.fixture(scope="module")
def stream():
    rng = np.random.default_rng(0)
    mix = np.eye(41) + 0.2 * rng.normal(size=(41, 41))
    X = np.array([mix @ rng.normal(size=(41, 480)) * 10 for _ in range(12)], np.float32)
    Xd = X - X.mean(-1, keepdims=True)
    prior = np.einsum("nct,ndt->cd", Xd.astype(np.float64), Xd) / (len(X) * 480)
    return X, prior


def test_branch_matches_training_modules(tmp_path, stream):
    X, prior = stream
    fake_blobs(tmp_path, prior)
    pf.export(tmp_path, tmp_path / "pcond.pt")
    br = sub.PCondBranch(tmp_path / "pcond.pt")
    worst, agree = pf.compare(pf.blobs(tmp_path), br, X)
    assert worst < 1e-5 and np.mean(agree) == 1.


def test_flat_posterior_is_shared_head(tmp_path, stream):
    """With a constant person classifier the posterior stays flat, g = 0, and the output is the shared head."""
    X, prior = stream
    fake_blobs(tmp_path, prior)
    pf.export(tmp_path, tmp_path / "pcond.pt")
    blob = torch.load(tmp_path / "pcond.pt", weights_only=False)
    for net in ("shallow", "fbcnet"):
        blob[net]["heads"]["id_w"].zero_()
        blob[net]["heads"]["id_b"].zero_()
        blob[net]["heads"]["dW"].normal_(0, 1.)   # person heads far from the shared one
    torch.save(blob, tmp_path / "flat.pt")
    br, ref = sub.PCondBranch(tmp_path / "flat.pt"), sub.PCondBranch(tmp_path / "flat.pt")
    w = ref.w.obj
    for x in X[:6]:
        pS, pF = br.step(x)
        a = torch.as_tensor(ref.align(x))[None]                     # the same causal EA, tracked separately
        crops = torch.cat([a[..., o:o + ref.crop] for o in ref.offsets])
        sh = sub.pcond_heads(w["sh"], sub.shallow_features_fused(w["sq"], crops))[0]
        T = crops.shape[-1]
        sp = [torch.fft.rfft(h, n=T + h.shape[-1] - 1) for h in w["fq"]["fir"]]
        fh = sub.pcond_heads(w["fh"], sub.fbcnet_features_fused(w["fq"], crops, sp)[..., None])[0]
        for got, lg in ((pS, sh), (pF, fh)):
            assert np.allclose(got, torch.softmax(lg.mean(0), -1).mean(0).double().numpy(), atol=1e-6)
    assert np.allclose(br.E["S"], br.E["S"][0]) and np.allclose(br.E["F"], br.E["F"][0])


def test_bad_format_rejected(tmp_path):
    torch.save(dict(format="nope"), tmp_path / "pcond.pt")
    with pytest.raises(ValueError):
        sub.PCondBranch(tmp_path / "pcond.pt")
