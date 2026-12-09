"""v13 opt-in per-person InceptionMI / REVE paths of the PROTEUS stream model (personal_inc, personal_reve)."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("braindecode")

from track2 import proteus_package as pk  # noqa: E402
from track2 import proteus_submission as sub  # noqa: E402
from track2.deep_cnn import make_model  # noqa: E402
from track2.deep_inception_branch import CROP, plain_seed  # noqa: E402

CH = [f"E{i}" for i in range(41)]
PEOPLE = ["P01", "P02", "P03"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X, meta = [], {k: [] for k in ("subject", "session", "run", "start", "y")}
    for p in PEOPLE:
        mix = np.eye(41) + 0.2 * rng.normal(size=(41, 41))
        for j in range(18):
            y = j % 3
            x = rng.normal(size=(41, 480))
            x[y] += np.sin(2 * np.pi * (8 + 4 * y) * np.arange(480) / 120)
            X.append(mix @ x)
            for k, v in zip(meta, (p, "1", str(1 + j // 9), float(j), y)):
                meta[k].append(v)
    meta = {k: np.array(v) for k, v in meta.items()}
    meta["y"] = meta["y"].astype(int)
    return np.array(X, np.float32), meta


def inc_blob(path, seed, prior):
    torch.manual_seed(seed)
    ms = []
    for s in range(2):
        m = make_model("inceptionmi", 41, CROP)
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.3)
                mod.running_var.uniform_(0.5, 2.)
        ms.append(m.eval())
    torch.save(dict(format="inceptionmi-plain-v1", cfg={"model": "inceptionmi", "k0": 2.}, seeds=[0, 1], prior=prior,
                    people=None, plain=[plain_seed(m) for m in ms]), path)


def model(tmp_path, data, personal_seeds):
    """Package-like dir: general inceptionmi.pt (seed 0) + one personal file per person (given seeds)."""
    X, meta = data
    Xd = X - X.mean(-1, keepdims=True)
    prior = np.einsum("nct,ndt->cd", Xd.astype(np.float64), Xd) / (len(X) * 480)
    inc_blob(tmp_path / "inceptionmi.pt", 0, prior)
    W = pk.fit(X, meta, np.arange(len(X)), 120., CH, dict(views=["le"], router_view="le", w_max=0.5,
                                                         C_router=0.01, deep_w=0.), log=lambda *a: None)
    cfg = json.loads(str(W["config_json"]))
    cfg.update(inc_w=0.25, inc_crops=1)
    if personal_seeds is not None:
        for p, s in zip(PEOPLE, personal_seeds):
            inc_blob(tmp_path / f"inceptionmi_{p}.pt", s, prior)
        cfg.update(personal_inc=True)
    W = dict(W, config_json=np.array(json.dumps(cfg)))
    m = sub.StreamModel(W, dict(sfreq=120., ch_names=CH, n_chans=41, n_times=480, n_classes=3, device="cpu",
                                submission_dir=tmp_path))
    m.reset_state()
    return m


def stream(m, X):
    return np.array([m.decision(X[i:i + 1])[0] for i in range(len(X))])


def test_personal_inc_equal_to_general_reproduces_general(tmp_path, data):
    X, _ = data
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    P0 = stream(model(tmp_path / "a", data, None), X[:12])
    P1 = stream(model(tmp_path / "b", data, [0, 0, 0]), X[:12])   # every personal model = the general one
    np.testing.assert_allclose(P1, P0, atol=1e-10)


def test_personal_inc_changes_output_and_follows_router(tmp_path, data):
    X, _ = data
    m = model(tmp_path, data, [11, 12, 13])
    assert m.personal_inc is not None and len(m.personal_inc.obj) == 3
    P = stream(m, X[:6])
    (tmp_path / "g").mkdir()
    P0 = stream(model(tmp_path / "g", data, None), X[:6])
    assert np.abs(P - P0).max() > 1e-6
    np.testing.assert_allclose(P.sum(1), 1, atol=1e-9)


def test_personal_inc_requires_general_branch_and_same_prior(tmp_path, data):
    X, meta = data
    W = pk.fit(X, meta, np.arange(len(X)), 120., CH, dict(views=["le"], router_view="le", deep_w=0.),
               log=lambda *a: None)
    cfg = dict(json.loads(str(W["config_json"])), personal_inc=True)
    with pytest.raises(ValueError, match="personal_inc"):
        sub.StreamModel(dict(W, config_json=np.array(json.dumps(cfg))),
                        dict(sfreq=120., ch_names=CH, n_chans=41, n_times=480, n_classes=3, submission_dir=tmp_path))
    inc_blob(tmp_path / "inceptionmi.pt", 0, np.eye(41))
    for p in PEOPLE:
        inc_blob(tmp_path / f"inceptionmi_{p}.pt", 1, 2 * np.eye(41))
    cfg.update(inc_w=0.25)
    with pytest.raises(ValueError, match="prior"):
        sub.StreamModel(dict(W, config_json=np.array(json.dumps(cfg))),
                        dict(sfreq=120., ch_names=CH, n_chans=41, n_times=480, n_classes=3, submission_dir=tmp_path))


# ---------------------------------------------------------------- personal_mix (v13 50/50 general/personal)
def cnn_blob(path, name, seed, prior):
    """Training-format blob (deep_cnn) with two random seeds of `name` (shallow / fbcnet)."""
    torch.manual_seed(seed)
    states = [make_model(name, 41, 440).eval().state_dict() for _ in range(2)]
    torch.save(dict(cfg={"model": name, "k0": 2.}, seeds=[0, 1], prior=prior, people=PEOPLE, states=states), path)


def mix_model(d, data, mix, personal=True):
    """Package-like dir with general ShallowNet/FBCNet/InceptionMI and (personal=True) the per-person versions
    of all three, every personal model a different random network."""
    from track2.deep_fbcnet_branch import export as fbc_export
    X, meta = data
    Xd = X - X.mean(-1, keepdims=True)
    prior = np.einsum("nct,ndt->cd", Xd.astype(np.float64), Xd) / (len(X) * 480)
    cnn_blob(d / "shallow.pt", "shallow", 0, prior)
    cnn_blob(d / "fbc_train.pt", "fbcnet", 1, prior)
    fbc_export(str(d / "fbc_train.pt"), str(d / "fbcnet.pt"))
    inc_blob(d / "inceptionmi.pt", 0, prior)
    cfg = dict(views=["le"], router_view="le", w_max=0.5, C_router=0.01, deep=str(d / "shallow.pt"), deep_w=0.25,
               fbc=str(d / "fbcnet.pt"), fbc_w=0.25, fbc_crops=1, inc=str(d / "inceptionmi.pt"), inc_w=0.25, inc_crops=1)
    if personal:
        pd = d / "pers"
        pd.mkdir()
        for i, p in enumerate(PEOPLE):
            cnn_blob(pd / f"shallow-{p}.pt", "shallow", 10 + i, prior)
            cnn_blob(pd / f"fbc-{p}.pt", "fbcnet", 20 + i, prior)
            fbc_export(str(pd / f"fbc-{p}.pt"), str(d / f"fbcnet_{p}.pt"))
            inc_blob(d / f"inceptionmi_{p}.pt", 30 + i, prior)
        cfg.update(personal=str(pd), personal_min_post=0.1, personal_inc=True)
        if mix is not None:
            cfg.update(personal_mix=mix)
    W = pk.fit(X, meta, np.arange(len(X)), 120., CH, cfg, log=lambda *a: None)
    m = sub.StreamModel(W, dict(sfreq=120., ch_names=CH, n_chans=41, n_times=480, n_classes=3, device="cpu",
                                submission_dir=d))
    m.reset_state()
    return m


@pytest.mark.parametrize("case", ["one_equals_unmixed", "zero_equals_general"])
def test_personal_mix_endpoints(tmp_path, data, case):
    X, _ = data
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    if case == "one_equals_unmixed":
        P0 = stream(mix_model(tmp_path / "a", data, None), X[:8])
        P1 = stream(mix_model(tmp_path / "b", data, 1.0), X[:8])
    else:  # mix 0: every personal branch is the general one, i.e. the package without personal models
        P0 = stream(mix_model(tmp_path / "a", data, None, personal=False), X[:8])
        P1 = stream(mix_model(tmp_path / "b", data, 0.0), X[:8])
    np.testing.assert_allclose(P1, P0, atol=1e-6)


def test_personal_mix_half_is_between_and_validated(tmp_path, data):
    X, meta = data
    for n in "abc":
        (tmp_path / n).mkdir()
    P1 = stream(mix_model(tmp_path / "a", data, 1.0), X[:8])
    Ph = stream(mix_model(tmp_path / "b", data, 0.5), X[:8])
    assert np.abs(Ph - P1).max() > 1e-6
    np.testing.assert_allclose(Ph.sum(1), 1, atol=1e-9)
    with pytest.raises(ValueError, match="personal_mix"):
        mix_model(tmp_path / "c", data, 1.5)
