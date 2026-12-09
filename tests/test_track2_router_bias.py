"""Optional per-person router log-prior of the PROTEUS stream model (config "router_bias")."""

import json

import numpy as np
import pytest

from track2 import proteus_package as pk
from track2.proteus_submission import StreamModel

CH = ["C3", "C4", "Cz", "Pz", "Fz", "Oz"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    people, sessions, n = ["P01", "P02", "P03"], ["1", "2"], 24
    X, meta = [], {k: [] for k in ("subject", "session", "run", "start", "y")}
    for i, p in enumerate(people):
        mix = np.eye(len(CH)) + 0.3 * rng.normal(size=(len(CH), len(CH)))  # person-specific spatial mixing
        for s in sessions[: 2 if p == "P01" else 1]:
            for j in range(n):
                y = j % 3
                x = rng.normal(size=(len(CH), 480))
                x[y] += np.sin(2 * np.pi * (8 + 4 * y) * np.arange(480) / 120)
                X.append(mix @ x)
                for k, v in zip(meta, (p, s, str(1 + j // 12), float(j), y)):
                    meta[k].append(v)
    meta = {k: np.array(v) for k, v in meta.items()}
    meta["y"] = meta["y"].astype(int)
    return np.array(X, np.float32), meta


def fitted(data, **cfg):
    X, meta = data
    base = dict(views=["le"], router_view="le", w_max=0.5, C_router=0.01, deep_w=0.)
    return pk.fit(X, meta, np.arange(len(X)), 120., CH, {**base, **cfg}, log=lambda *a: None)


def stream(W, X, cfg_update=None):
    W = dict(W)
    if cfg_update is not None:
        cfg = json.loads(str(W["config_json"]))
        cfg.update(cfg_update)
        W["config_json"] = np.array(json.dumps(cfg))
    m = StreamModel(W, dict(sfreq=120., n_chans=len(CH), n_times=480, n_classes=3, device="cpu"))
    m.reset_state()
    P, E = [], []
    for i in range(len(X)):
        P.append(m.decision(X[i:i + 1])[0])
        E.append(m.E.copy())
    return np.array(P), np.array(E)


def test_zero_bias_is_bit_identical_to_absent(data):
    X, _ = data
    W = fitted(data)
    assert "router_bias" not in json.loads(str(W["config_json"]))
    P0, E0 = stream(W, X)
    P1, E1 = stream(W, X, {"router_bias": [0., 0., 0.]})
    np.testing.assert_array_equal(P0, P1)
    np.testing.assert_array_equal(E0, E1)


def test_bias_enters_before_accumulation(data):
    X, _ = data
    W = fitted(data)
    b = np.array([-1., 0.5, 0.25])
    _, E0 = stream(W, X[:5])
    _, E1 = stream(W, X[:5], {"router_bias": b.tolist()})
    decay = json.loads(str(W["config_json"]))["decay"]
    expect = np.array(  # E_n - E_n(no bias) = b * sum_{k<=n} decay^k
        [sum(decay ** k for k in range(n + 1)) for n in range(5)])[:, None] * b
    np.testing.assert_allclose(E1 - E0, expect, atol=1e-12)


def test_wrong_length_rejected(data):
    W = fitted(data)
    with pytest.raises(ValueError, match="router_bias"):
        stream(W, data[0][:1], {"router_bias": [0., 0.]})


def test_calibration_deterministic_and_normalised(data):
    W1, W2 = fitted(data, router_calibrate=True), fitted(data, router_calibrate=True)
    c1, c2 = json.loads(str(W1["config_json"])), json.loads(str(W2["config_json"]))
    assert c1["router_bias"] == c2["router_bias"]
    b, m = np.array(c1["router_bias"]), np.array(c1["fit"]["router_prior_mass"])
    assert b.shape == (3,)
    np.testing.assert_allclose(b, -np.log(m / m.mean()))
    # the rest of the fit is unchanged by the flag
    W0 = fitted(data)
    for k in W0:
        if k != "config_json":
            np.testing.assert_array_equal(W0[k], W1[k])
