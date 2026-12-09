"""v33: K3P, the teacher's fused posterior as the crop mean of its per-crop posteriors for osc and sh (configuration key
"k3p"; PopBranch.step) against the cloud's reference (track2/mstack_lib._k3p_step, reports/track2/maxstack.md piece k);
without the key PopBranch is gated-v32sa's (commit d58b23c) bit for bit; degenerate windows and crop layouts."""

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import types

import numpy as np
import pytest
import torch

from track2 import proteus_submission as ps
from track2.proteus_submission import PopBranch, StreamModel
from test_track2_insession import CH, data, fitted, model  # noqa: F401  (data is a fixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEACHER = os.path.join(ROOT, "artifacts/track2/pop-recol.pt")
C = 41


def _synthetic(seed, S=2, K=3, offsets=(0, 20, 40), scale=1.0):
    """A PopBranch with random weights of the teacher file's shapes (S seeds, K classes), no file needed."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape, s=1.0):
        return (torch.randn(*shape, generator=g) * s).float()
    p = PopBranch.__new__(PopBranch)
    p.device = torch.device("cpu")
    p.seeds, p.offsets = list(range(S)), list(offsets)
    p.ea_prior, p.ea_k0 = np.eye(C), 5.0
    p.reset_state()
    nb, m, nsh, ksh = 9, 32, 40, 13
    F = ps.POP_T // 2 + 1
    p.fb = torch.rand(nb, F, generator=g).float()
    p.osc_w, p.osc_b = r(nb, S * m, C, s=0.3), r(S, nb * m, s=0.1)
    p.osc_head_w, p.osc_head_b = r(S, K, nb * m * ps.POP_SEG, s=0.05 * scale), r(S, K, s=0.5)
    p.sh_w, p.sh_b = r(S * nsh, C, ksh, s=0.1), r(S * nsh, s=0.1)
    nsh_f = (ps.POP_CROP - ksh + 1 - 36) // 7 + 1
    p.sh_head_w, p.sh_head_b = r(S, K, nsh * nsh_f, s=0.05 * scale), r(S, K, s=0.5)
    p.lp = torch.rand(F, generator=g).float()
    p.slow_w, p.slow_b = r(S, 16, C, s=0.3), r(S, 16, s=0.1)
    p.slow_head_w, p.slow_head_b = r(S, K, 16 * (ps.POP_T // ps.POP_STEP // 2), s=0.1 * scale), r(S, K, s=0.5)
    p.stream_w = torch.tensor([0.5, 0.3, 0.2])
    p.S, p.wsum = S, float(p.stream_w.sum())
    return p


def _windows(seed, n=6):
    rng = np.random.default_rng(seed)
    mix = np.eye(C) + 0.2 * rng.normal(size=(C, C))
    return [mix @ (rng.normal(size=(C, ps.POP_T)) * 10.0) for _ in range(n)]


def _branches():
    out = [("synthetic", lambda: _synthetic(1)), ("synthetic-S3-K4", lambda: _synthetic(2, S=3, K=4)),
           ("synthetic-sharp", lambda: _synthetic(3, scale=20.0))]
    if os.path.exists(TEACHER):
        out.append(("teacher", lambda: PopBranch(TEACHER)))
    return out


def _reference_step():
    try:
        from track2 import mstack_lib
    except (ImportError, FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f"the cloud's reference is not importable here: {e!r}")
    return mstack_lib._k3p_step(ps)


def _same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in ("osc", "sh", "slow", "fused"))


@pytest.mark.parametrize("name,make", _branches())
def test_k3p_equals_the_reference(name, make):
    """PopBranch.step with k3p == track2/mstack_lib._k3p_step bit for bit (all four outputs and feats), through step_raw's
    causal alignment over a stream of windows."""
    ref_step = _reference_step()
    a = make()
    a.k3p = True
    b = copy.deepcopy(a)
    b.k3p = False
    b.step = types.MethodType(ref_step, b)
    for x in _windows(7):
        oa, ob = a.step_raw(x), b.step_raw(x)
        assert _same(oa, ob), name
        assert all(np.array_equal(a.feats[k], b.feats[k]) for k in ("osc", "sh", "slow"))
    assert b._k3p_calls == 6


@pytest.mark.parametrize("name,make", _branches())
def test_k3p_changes_only_the_fused_posterior(name, make):
    """k3p on against off: the stream posteriors (read by agate) and the feats (the x heads' views) are identical; the
    fused posterior moves, stays a probability vector and stays between the per-crop extremes."""
    a = make()
    b = copy.deepcopy(a)
    a.k3p = True
    moved = 0.0
    for x in _windows(11):
        oa, ob = a.step_raw(x), b.step_raw(x)
        for k in ("osc", "sh", "slow"):
            assert np.array_equal(oa[k], ob[k])
        assert all(np.array_equal(a.feats[k], b.feats[k]) for k in ("osc", "sh", "slow"))
        assert np.isfinite(oa["fused"]).all() and (oa["fused"] >= 0).all() and abs(float(oa["fused"].sum()) - 1.0) < 1e-5
        moved = max(moved, float(np.abs(oa["fused"] - ob["fused"]).max()))
    assert moved > 1e-6, name
    assert np.array_equal(a.ea_S, b.ea_S) and a.ea_n == b.ea_n


def _v32sa_module(tmp_path):
    src = subprocess.run(["git", "show", "d58b23c:track2/proteus_submission.py"], cwd=ROOT, capture_output=True)
    if src.returncode:
        pytest.skip("git history not available")
    (tmp_path / "sub32.py").write_bytes(src.stdout)
    spec = importlib.util.spec_from_file_location("sub32_for_k3p_test", tmp_path / "sub32.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name,make", _branches())
def test_without_the_key_is_v32sa_bit_for_bit(tmp_path, name, make):
    """PopBranch.step of this file without k3p == PopBranch.step of gated-v32sa's inference file (commit d58b23c), all four
    outputs and feats, on the same weights."""
    mod = _v32sa_module(tmp_path)
    a = make()
    assert a.k3p is False
    b = copy.deepcopy(a)
    b.step = types.MethodType(mod.PopBranch.step, b)
    for x in _windows(5):
        assert _same(a.step_raw(x), b.step_raw(x)), name
        assert all(np.array_equal(a.feats[k], b.feats[k]) for k in ("osc", "sh", "slow"))


@pytest.mark.parametrize("kind", ["zeros", "constant", "huge", "tiny", "one-channel"])
def test_degenerate_windows(kind):
    """Windows the teacher may meet: all zero, constant, huge, tiny, one live channel. k3p stays finite, a probability
    vector, equal to the reference, and leaves the stream posteriors untouched."""
    rng = np.random.default_rng(3)
    x = {"zeros": np.zeros((C, ps.POP_T)), "constant": np.full((C, ps.POP_T), 7.0),
         "huge": rng.normal(size=(C, ps.POP_T)) * 1e6, "tiny": rng.normal(size=(C, ps.POP_T)) * 1e-9,
         "one-channel": np.vstack([rng.normal(size=(1, ps.POP_T)) * 20, np.zeros((C - 1, ps.POP_T))])}[kind]
    ref_step = _reference_step()
    for _, make in _branches():
        a = make()
        b, c = copy.deepcopy(a), copy.deepcopy(a)
        a.k3p = True
        c.step = types.MethodType(ref_step, c)
        xa = x.astype(np.float32)                                       # step on the window as handed (no alignment)
        oa, ob, oc = a.step(xa), b.step(xa), c.step(xa)
        assert _same(oa, oc)
        for k in ("osc", "sh", "slow"):
            assert np.array_equal(oa[k], ob[k])
        assert np.isfinite(oa["fused"]).all() and abs(float(oa["fused"].sum()) - 1.0) < 1e-5


def test_crop_layouts():
    """One crop: K3P == the package's fused posterior bit for bit (mean of one); three identical crops: equal to float
    rounding; three distinct crops: different."""
    x = _windows(9, 1)[0].astype(np.float32)
    for offsets, exact in (((20,), True), ((20, 20, 20), False)):
        a = _synthetic(4, offsets=offsets, scale=5.0)
        b = copy.deepcopy(a)
        a.k3p = True
        oa, ob = a.step(x), b.step(x)
        if exact:
            assert _same(oa, ob)
        else:
            assert np.abs(oa["fused"] - ob["fused"]).max() < 1e-6
    a = _synthetic(1)
    b = copy.deepcopy(a)
    a.k3p = True
    assert np.abs(a.step(x)["fused"] - b.step(x)["fused"]).max() > 1e-4


def test_configuration_key(data, tmp_path):
    """k3p needs the teacher; absent, null or false leave it off; true switches the loaded teacher's k3p on (and the
    model's teacher then equals a PopBranch with k3p on, window for window)."""
    W = fitted(data)
    with pytest.raises(ValueError, match="k3p needs the teacher"):
        model(W, {"k3p": True})
    for v in (None, False):
        model(W, {"k3p": v})
    if not os.path.exists(TEACHER):
        pytest.skip("teacher file not on this machine")
    shutil.copy(TEACHER, tmp_path / "pop.pt")
    meta = dict(sfreq=120., n_chans=len(CH), n_times=480, n_classes=3, device="cpu", submission_dir=str(tmp_path))
    seen = {}
    for v in (True, None):
        W2 = dict(W)
        cfg = json.loads(str(W2["config_json"]))
        cfg.update(pop=True, k3p=v)
        W2["config_json"] = np.array(json.dumps(cfg))
        m = StreamModel(W2, meta)
        seen[v] = m.pop.k3p
        m.reset_state()
        assert m.pop.k3p is seen[v]                                       # reset_state does not touch the switch
    assert seen == {True: True, None: False}
