"""Opt-in v15 person-conditioned branch pcond2 (S / F / I; reports/track2/v15.md): the package branch reproduces
the training-side computation (track2/v15_core.predict_variants and the routing formula of track2/v15_eval.py) for
every test-time variant, and the levers only act when switched on."""

import numpy as np
import pytest
import torch

pytest.importorskip("braindecode")

from track2 import pcond_core as pc  # noqa: E402
from track2 import v15_final as vf  # noqa: E402
from track2 import proteus_submission as sub  # noqa: E402

PEOPLE = ["P01", "P02", "P03"]


def fake_blobs(tmp_path, prior, models=("shallow", "fbcnet", "inceptionmi"), scale=0.3):
    """One blob per network (two seeds) with random person parameters, BatchNorm statistics, identity heads and
    training feature means, in the format of v15_core.final_train."""
    for m in models:
        states, mus = [], []
        for s in (0, 1):
            torch.manual_seed(s + 11 * len(m))
            net = pc.build(m, 41, len(PEOPLE), True)
            h = net.final_layer
            with torch.no_grad():
                for p in (h.gamma, h.beta, h.db):
                    p.normal_(0, scale)
                h.dW.normal_(0, scale / 10)
                h.id_head.weight.normal_(0, 0.5)
                for mod in net.modules():
                    if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                        mod.running_mean.normal_(0, 0.3)
                        mod.running_var.uniform_(0.5, 2.)
            states.append({k: v.clone() for k, v in net.state_dict().items()})
            D = int(np.prod(h.fs))
            mus.append(torch.randn(D) * 0.1)
        torch.save(dict(states=states, mu=mus, prior=prior, k0=2., people=PEOPLE, cfg={}, pc=pc.PC, seeds=[0, 1],
                        model=m, ch_names=[f"c{i}" for i in range(41)]), tmp_path / f"{m}-s0-1.pt")


@pytest.fixture(scope="module")
def stream():
    rng = np.random.default_rng(0)
    mix = np.eye(41) + 0.2 * rng.normal(size=(41, 41))
    X = np.array([mix @ rng.normal(size=(41, 480)) * 10 for _ in range(8)], np.float32)
    Xd = X - X.mean(-1, keepdims=True)
    prior = np.einsum("nct,ndt->cd", Xd.astype(np.float64), Xd) / (len(X) * 480)
    return X, prior


def _stream_branch(br, X):
    out = {k: [] for k in br.keys}
    br.reset_state()
    for x in X:
        br.align(x)
        pS, pF = br.step_sf()
        out["S"].append(pS)
        out["F"].append(pF)
        if "I" in br.keys:
            out["I"].append(br.step_inc())
    return {k: np.array(v) for k, v in out.items()}


@pytest.mark.parametrize("spec", ["S=plain,F=plain,I=plain", "S=frc,F=adabn,I=adabn_frc",
                                  "S=adabn_frc,F=frc,I=adabn"])
def test_branch_matches_training_modules(tmp_path, stream, spec):
    X, prior = stream
    fake_blobs(tmp_path, prior)
    vf.export(tmp_path, tmp_path / "pcond.pt", spec)
    blob = torch.load(tmp_path / "pcond.pt", weights_only=False)
    ref = vf.reference(vf.blobs(tmp_path, ["S", "F", "I"]), blob, X)
    got = _stream_branch(sub.PCond2Branch(tmp_path / "pcond.pt"), X)
    for k in ("S", "F", "I"):
        assert np.abs(got[k] - ref[k]).max() < 1e-5, k


def test_state_resets_between_streams(tmp_path, stream):
    X, prior = stream
    fake_blobs(tmp_path, prior)
    vf.export(tmp_path, tmp_path / "pcond.pt", "S=adabn_frc,F=adabn_frc,I=adabn_frc")
    br = sub.PCond2Branch(tmp_path / "pcond.pt")
    a = _stream_branch(br, X)
    _stream_branch(br, X[::-1])
    b = _stream_branch(br, X)
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_refuses_bad_files(tmp_path, stream):
    X, prior = stream
    fake_blobs(tmp_path, prior)
    vf.export(tmp_path, tmp_path / "pcond.pt", "S=plain,F=plain")
    blob = torch.load(tmp_path / "pcond.pt", weights_only=False)
    blob["branches"]["S"]["variant"] = "bogus"
    torch.save(blob, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        sub.PCond2Branch(tmp_path / "bad.pt")
    blob["format"] = "pcond-plain-v1"
    torch.save(blob, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        sub.PCond2Branch(tmp_path / "bad.pt")
