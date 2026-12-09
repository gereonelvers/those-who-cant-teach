"""v32s: the person-expert mix X6 for streams the open-set recogniser does not accept (configuration key "pexp";
PCond2Branch._mix) against the cloud's reference (track2/v32s_lib.install_arm2, arm X6, with
track2/v31_pexp_lib.arm_weights / _probs), the teacher-prior rewrite of the builder (cfg "pop_ea_k0") and the package
definitions of gated-v32s / gated-v32sa."""

import copy
import importlib.util
import json
import os
import subprocess
import types

import numpy as np
import pytest
import torch

from track2 import proteus_package as pk
from track2.proteus_submission import PCond2Branch
from test_track2_insession import data, run  # noqa: F401  (data is a fixture)
from test_track2_v29 import _stranger
from test_track2_v30 import bed  # noqa: F401  (bed is a fixture)
from test_track2_v31 import BED, _model_c

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PEXP = {"g": 1.0, "T": 5.0, "k": 3}


def _branch(x6=None, r=0., ext=None, prune=0.05):
    Q = PCond2Branch.__new__(PCond2Branch)
    Q.g0, Q.g_pow, Q.prune, Q.ext_gate = 0.6, 2.0, prune, ext
    if x6 is not None:
        Q.x6, Q.x6_r = x6, r
    return Q


def _inputs(seed, P=10):
    g = torch.Generator().manual_seed(seed)
    shared = torch.randn(3, 4, 3, generator=g) * 2.0                 # crops x seeds x classes
    person = torch.randn(3, 4, P, 3, generator=g) * 2.0              # crops x seeds x people x classes
    rng = np.random.default_rng(seed)
    post = rng.dirichlet(np.ones(P) * rng.choice([0.2, 1.0, 5.0]))
    if seed % 5 == 0:
        post = np.zeros(P)
        post[3] = 1.0                                               # one person certain
    if seed % 7 == 0:
        post = np.full(P, 1.0 / P)                                  # ties everywhere: the top-3 cut keeps every tied entry
    return shared, person, post


def _reference(shared, person, post, r, prune=0.05, ext=None):
    """track2/v32s_lib.install_arm2 (arm X6) itself, on a stand-in base copy holding what the base hands to _mix."""
    try:
        from track2 import v32s_lib
    except (ImportError, FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"the cloud's reference is not importable here: {e!r}")
    Q = _branch(prune=prune, ext=ext)                               # x6 None: the class's _mix is v31's mix
    Q.keep_rfeat, Q.rfeat = False, None
    Q0 = types.SimpleNamespace(_pexp={"I": (shared, person, post)}, A=None, n=0, fn=0, a=None, rfeat=None)
    m = types.SimpleNamespace(pcond2=Q, _rec_gate=r)
    v32s_lib.install_arm2(m, Q0, None, "X6")
    return Q.step_inc()


@pytest.mark.parametrize("r", [None, 0.0, 0.3, 0.999, 1.0, 1.7])
def test_x6_mix_matches_the_reference(r):
    """PCond2Branch._mix with pexp (g 1, T 5, k 3) == v32s_lib.install_arm2 arm X6 to 1e-12 (in fact bit for bit), for the
    recogniser's gate shut (None, 0), part open, open; posteriors spread, peaked, certain and tied."""
    worst, moved = 0.0, 0.0
    for seed in range(40):
        shared, person, post = _inputs(seed)
        ref = _reference(shared, person, post, r)
        Q = _branch((1.0, 5.0, 3), 0. if r is None else float(r))
        out = Q._mix(shared, person, post)
        worst = max(worst, float(np.abs(out - ref).max()))
        v31 = _branch()._mix(shared, person, post)
        moved = max(moved, float(np.abs(out - v31).max()))
        assert np.isfinite(out).all() and abs(out.sum() - 1.0) < 1e-6      # float32 softmax of the networks
        if r is not None and r >= 1.0:
            assert np.array_equal(out, v31)                         # the recogniser accepts the stream: v31's mix, bit for bit
    assert worst < 1e-12, worst
    assert (moved > 1e-5) == (r is None or r < 1.0)      # r 0.999 moves the mix by 1e-3 of the full change


def test_x6_with_the_known4_gate_and_other_constants():
    """The package mix inside X6 keeps ext_gate (rec.deep_gate) as the reference's does; other T, k, g are honoured."""
    from track2 import v31_pexp_lib as L
    for seed in range(10):
        shared, person, post = _inputs(seed)
        ref = _reference(shared, person, post, 0.4, ext=0.5)
        assert np.abs(_branch((1.0, 5.0, 3), 0.4, ext=0.5)._mix(shared, person, post) - ref).max() < 1e-12
        for g, T, k in ((0.7, 2.0, 2), (1.0, 1.0, None), (0.0, 5.0, 3)):
            gg, pw = L.arm_weights(dict(g=("const", g), pw=("soft", T, k)), post, 0.05, None)
            arm = (1. - gg) * L._probs(shared) + gg * (pw @ L._probs(person))
            assert np.abs(_branch((g, T, k), 0.)._mix(shared, person, post) - arm).max() < 1e-12


def test_mix_without_the_key_is_v31s_bit_for_bit(tmp_path):
    """PCond2Branch._mix of this file without pexp == _mix of gated-v31's inference file (commit 1e8a5b9)."""
    src = subprocess.run(["git", "show", "1e8a5b9:track2/proteus_submission.py"], cwd=ROOT, capture_output=True)
    if src.returncode:
        pytest.skip("git history not available")
    (tmp_path / "sub31.py").write_bytes(src.stdout)
    spec = importlib.util.spec_from_file_location("sub31_for_v32_test", tmp_path / "sub31.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for seed in range(30):
        shared, person, post = _inputs(seed)
        for ext in (None, 0.3):
            old = mod.PCond2Branch.__new__(mod.PCond2Branch)
            old.g0, old.g_pow, old.prune, old.ext_gate = 0.6, 2.0, 0.05, ext
            assert np.array_equal(_branch(ext=ext)._mix(shared, person, post), old._mix(shared, person, post))


def test_model_hands_the_recogniser_gate_to_the_networks(data, bed):
    """StreamModel with pexp: before the networks of a window run, the branch holds the key's constants and that window's
    recogniser gate (0 where the recogniser gives none); without the key the branch holds nothing and the model is v31's."""
    X = np.concatenate([data[0][:30], _stranger()[:30]])
    for pexp in (PEXP, None):
        m = _model_c(bed, BED)
        m.pexp = None if pexp is None else (1.0, 5.0, 3)
        seen = []
        orig = m.pcond2.step_sf

        def spy(*a, _orig=orig, _m=m, **k):
            seen.append((getattr(_m.pcond2, "x6", None), getattr(_m.pcond2, "x6_r", None), _m._rec_gate))
            return _orig(*a, **k)
        m.pcond2.step_sf = spy
        run(m, X)
        assert len(seen) == len(X)
        if pexp is None:
            assert all(s[0] is None for s in seen)
        else:
            assert all(s[0] == (1.0, 5.0, 3) and s[1] == (0. if s[2] is None else float(s[2])) for s in seen)
            assert any(s[2] and s[2] > 0 for s in seen) and any(not s[2] for s in seen)
    a, b = run(_model_c(bed, BED), X), _model_c(bed, BED)
    b.pexp = None
    assert np.array_equal(a, run(b, X))


def test_load_checks(data, bed):
    from test_track2_v29 import _v29_model
    W = bed[0]
    with pytest.raises(ValueError):
        _v29_model(W, pexp=PEXP)                                     # the test bed's configuration has no pcond2 key
    with pytest.raises(ValueError, match="does not read"):
        pk.check_blocks({"pexp": {"g": 1.0, "T": 5.0, "k": 3, "temperature": 5.0}})
    pk.check_blocks({"pexp": PEXP})


def test_teacher_prior_rewrite(tmp_path):
    src = os.path.join(ROOT, "artifacts/track2/pop-recol.pt")
    if not os.path.exists(src):
        pytest.skip("teacher file not on this machine")
    old = pk.teacher_with_ea_k0(src, 5.0, tmp_path / "pop.pt")
    a, b = torch.load(src, weights_only=True), torch.load(tmp_path / "pop.pt", weights_only=True)
    assert old == 2.0 and float(b["ea_k0"]) == 5.0 and b["ea_k0"].dtype == torch.float64 and b["ea_k0"].dim() == 0
    assert sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a if k != "ea_k0")


def test_package_definitions():
    from track2 import reproduce as rp
    P = rp.packages("")
    v31, s, sa = P["pnpl-proteus-gated-v31"], P["pnpl-proteus-gated-v32s"], P["pnpl-proteus-gated-v32sa"]
    assert sorted(k for k in set(v31) | set(s) if v31.get(k) != s.get(k)) == ["agate", "pexp", "pop_ea_k0"]
    assert sorted(k for k in set(s) | set(sa) if s.get(k) != sa.get(k)) == ["agate"]
    assert s["pop_ea_k0"] == 5.0 and s["pexp"] == PEXP and s["sched"] == v31["sched"]
    assert {k: v for k, v in s["agate"].items() if k != "exempt"} == {"lo": -1000.0, "hi": -999.0, "gmin": 0.5, "t_min": 30, "c": 0.0}
    assert {k: v for k, v in sa["agate"].items() if k != "exempt"} == {"lo": 0.15, "hi": 0.277, "gmin": 0.5, "t_min": 30, "c": 0.0}
    assert s["agate"]["exempt"] == sa["agate"]["exempt"] == v31["agate"]["exempt"]


def test_v33_definition_and_card(data):
    """gated-v33 = gated-v32sa + k3p + the teacher term x 1.5; the builder writes the key, and the card names both pieces and the
    selection (proteus_package.declarations), without inventing a key the inference file does not read."""
    from test_track2_insession import fitted
    from test_track2_v29 import V28_INS
    from track2 import reproduce as rp
    P = rp.packages("")
    a, b = P["pnpl-proteus-gated-v32sa"], P["pnpl-proteus-gated-v33"]
    assert sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)) == ["k3p", "sched", "selection"]
    assert b["sched"]["teach"] == [0.075, 0.2055, 0.261, 0.234, 0.192, 0.123, 0.033] and {k: v for k, v in b["sched"].items() if k != "teach"} == {k: v for k, v in a["sched"].items() if k != "teach"}
    d = pk.declarations(b)
    assert "x 1.5" in d["product_schedule"]["teacher_term"] and "crop" in d["teacher_crop_mean_posterior"]["what"] and "NOT met" in d["selection"]["bar"]
    assert "teacher_term" not in pk.declarations(a)["product_schedule"] and "teacher_crop_mean_posterior" not in pk.declarations(a)
    with pytest.raises(ValueError):
        fitted(data, views=["le", "tsg", "erp", "le_car"], router_view="le_car", insession=V28_INS, k3p=True)      # no teacher
