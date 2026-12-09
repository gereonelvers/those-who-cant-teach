"""v34: the night pipeline M1 (configuration key "night"; proteus_submission.NightBranch, StreamModel._night_mix) against
the cloud's reference (track2/night_ref.py on the fixed test cases of pnpl-track2-night:/port/y1/), the key absent =
the earlier inference file bit for bit, and degenerate inputs.

Files the reference tests need (not in Git; skipped without them):
  modal volume get pnpl-track2-night /port/y1/P02.pt .cache/track2/v34/port/P02.pt
  modal volume get pnpl-track2-night /port/y1/case_P02_shuffle0_m1.npz .cache/track2/v34/port/
  modal volume get pnpl-track2-night /port/y1/case_P02_shuffle0_port.npz .cache/track2/v34/port/
and the long stream (.cache/track2/v34/port/long660.npz: X = the windows of P04 sessions 1-3 and the first 94 of P02 in
recording order, data/track2/official/proteus_windows_uv.npz; see test_long_stream_no_cap).
"""

import copy
import importlib.util
import json
import os
import subprocess

import numpy as np
import pytest
import torch

from track2 import proteus_package as pk
from track2 import proteus_submission as ps
from track2 import v34_night_blob as vb
from track2.proteus_submission import NightBranch, StreamModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = os.path.join(ROOT, ".cache/track2/v34/port")
ALL_BLOB = os.path.join(ROOT, "artifacts/track2/night-v34-all.pt")
CFG = json.load(open(os.path.join(ROOT, "track2/night_port_cfg.json")))
CH41 = ['C2', 'CP2', 'P2', 'Pz', 'CPz', 'Cz', 'C1', 'CP1', 'P1', 'P3', 'PO7', 'P5', 'TP7', 'CP5', 'CP3', 'C3', 'PO8', 'P6', 'P4', 'TP8',
        'CP6', 'CP4', 'C6', 'C4', 'FC6', 'FC4', 'FC2', 'F6', 'F4', 'F2', 'AF4', 'AF3', 'F5', 'F3', 'F1', 'Fz', 'FC5', 'FC3', 'FC1', 'FCz', 'C5']
need_port = pytest.mark.skipif(not os.path.exists(os.path.join(PORT, "case_P02_shuffle0_m1.npz")), reason="fixed test cases not downloaded")


def _case(name):
    z = np.load(os.path.join(PORT, f"case_P02_shuffle0_{name}.npz"))
    return z["X"], z["P_ref"], json.loads(str(z["prm"]))


@pytest.fixture(scope="module")
def ref_blob():
    if not os.path.exists(os.path.join(PORT, "P02.pt")):
        pytest.skip("reference blob not downloaded")
    return torch.load(os.path.join(PORT, "P02.pt"), map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def blob_path(ref_blob, tmp_path_factory):
    """The reference's fold-P02 blob in the package format (night.pt), learner settings m1_prm."""
    p = tmp_path_factory.mktemp("night") / "night.pt"
    torch.save(vb.from_ref(ref_blob), p)
    return p


def _run(nb, X):
    nb.reset_state()
    return np.array([nb.step(np.asarray(x, np.float64)) for x in X])


# ----------------------------------------------------------------------------------------- against the reference
@need_port
@pytest.mark.parametrize("form", ["m1", "port"])
def test_equal_to_reference_bit_for_bit(ref_blob, tmp_path, form):
    """The port and night_ref.run_stream, both on the CPU, on the fixed case: equal to the last bit (M1, and M3 = "port")."""
    from track2 import night_ref
    X, _, prm = _case(form)
    assert prm == CFG[f"{form}_prm"]
    blob = vb.from_ref(ref_blob)
    blob["prm"] = prm
    torch.save(blob, tmp_path / "night.pt")
    torch.set_num_threads(1)
    P_ref, _, _ = night_ref.run_stream(ref_blob, prm, X, "cpu")
    P = _run(NightBranch(tmp_path / "night.pt", {"w": 0.05}, torch.device("cpu")), X)
    assert P.shape == P_ref.shape == (len(X), 3)
    assert np.array_equal(P, P_ref), float(np.abs(P - P_ref).max())


@need_port
def test_stored_reference_outputs(blob_path):
    """Against the stored outputs P_ref of the case, computed on a GPU (the spec's test: M1 the same arg max on >= 98% of
    the windows, M3 within 1e-4). Here on the CPU, where night_ref.run_stream itself (= the port, bit for bit, above)
    differs from the GPU's P_ref by up to 1.8e-4 for M3 (encoders in float32 on another device): every arg max equal,
    bound 5e-4. The 1e-4 of the spec is checked on a GPU in the chain (reports/track2/chain-v34.md)."""
    X, P_ref, _ = _case("m1")
    P = _run(NightBranch(blob_path, {"w": 0.05}, torch.device("cpu")), X)
    assert np.mean(P.argmax(1) == P_ref.argmax(1)) >= 0.98
    assert np.abs(P - P_ref).max() < 5e-3
    X, P_ref, prm = _case("port")
    b = torch.load(blob_path, weights_only=True)
    b["prm"] = prm
    p2 = blob_path.parent / "night_port.pt"
    torch.save(b, p2)
    P = _run(NightBranch(p2, {}, torch.device("cpu")), X)
    assert np.array_equal(P.argmax(1), P_ref.argmax(1)) and np.abs(P - P_ref).max() < 5e-4


@need_port
def test_causal_prefix_and_reset(blob_path):
    """The answer for window t is a function of windows 0..t (prefix runs equal the full run's first rows; a different
    tail leaves the first rows alone); reset_state starts a stream afresh (a second stream after reset = a fresh object)."""
    X, _, _ = _case("m1")
    nb = NightBranch(blob_path, {}, torch.device("cpu"))
    full = _run(nb, X[:90])
    for k in (1, 5, 6, 7, 33, 50, 51, 64):
        assert np.array_equal(_run(nb, X[:k]), full[:k])
    tail = np.concatenate([X[:40], X[::-1][:50]])
    assert np.array_equal(_run(nb, tail)[:40], full[:40])
    nb.reset_state()
    for x in X[100:160]:
        nb.step(np.asarray(x, np.float64))
    nb.reset_state()
    assert np.array_equal(np.array([nb.step(np.asarray(x, np.float64)) for x in X[:70]]), full[:70])


# ----------------------------------------------------------------------------------------- degenerate input
@need_port
def test_degenerate_windows(blob_path):
    X, _, _ = _case("m1")
    X = np.asarray(X, np.float64)
    nb = NightBranch(blob_path, {}, torch.device("cpu"))
    # very short streams: one window, two, five (before the learner's first fit) are answered and finite
    for k in (1, 2, 5):
        P = _run(nb, X[:k])
        assert P.shape == (k, 3) and np.isfinite(P).all() and np.allclose(P.sum(1), 1)
    # an all-zero window (what the package makes of a NaN window) is not answered and not taken in; the stream goes on
    nb.reset_state()
    out = [nb.step(x) for x in X[:10]]
    n0 = nb.n
    assert nb.step(np.zeros((41, 480))) is None and nb.n == n0
    assert nb.step(np.full((41, 480), 3.0)) is None and nb.n == n0          # every channel constant
    rest = [nb.step(x) for x in X[10:30]]
    assert all(q is not None and np.isfinite(q).all() for q in out + rest)
    assert np.array_equal(np.array(out + rest), _run(nb, X[:30]))           # = the stream without the two windows
    # one constant channel: answered, finite
    nb.reset_state()
    Y = X[:60].copy()
    Y[:, 7] = 2.5
    P = np.array([nb.step(y) for y in Y])
    assert np.isfinite(P).all() and not nb.failed
    # amplitude guard (100x): a window 1e6 times larger (after five windows) is left out; 9x (a real P05 window) is taken in
    nb.reset_state()
    for x in X[:6]:
        nb.step(x)
    assert nb.step(X[6] * 9.) is not None and nb.n == 7
    # amplitude guard: a window 1e6 times larger (after five windows) is left out, as it is
    nb.reset_state()
    a = [nb.step(x) for x in X[:6]]
    assert nb.step(X[6] * 1e6) is None and nb.n == 6
    assert nb.step(X[6] * 1e-6) is None and nb.n == 6
    b = [nb.step(x) for x in X[7:20]]
    nb2 = NightBranch(blob_path, {}, torch.device("cpu"))
    assert np.array_equal(np.array(a + b), _run(nb2, np.concatenate([X[:6], X[7:20]])))
    # the guard's history keeps finite amplitudes only, as the package's (a NaN window is zeros after _prepare)
    nb.reset_state()
    assert nb.step(np.full((41, 480), np.nan)) is None and nb.n == 0 and nb.amp == []


@need_port
def test_failure_stops_the_branch(blob_path, monkeypatch):
    X, _, _ = _case("m1")
    nb = NightBranch(blob_path, {}, torch.device("cpu"))
    nb.reset_state()
    for x in X[:10]:
        assert nb.step(np.asarray(x, np.float64)) is not None

    def boom(*a, **k):
        raise np.linalg.LinAlgError("test")
    monkeypatch.setattr(nb, "_learn", boom)
    assert nb.step(np.asarray(X[10], np.float64)) is None and nb.failed
    monkeypatch.undo()
    assert nb.step(np.asarray(X[11], np.float64)) is None                   # stopped for the rest of the stream
    nb.reset_state()
    assert not nb.failed and nb.step(np.asarray(X[0], np.float64)) is not None
    # a non-finite answer also stops it
    monkeypatch.setattr(nb, "_learn", lambda t, n: np.full(3, np.nan))
    assert nb.step(np.asarray(X[1], np.float64)) is None and nb.failed


@pytest.mark.skipif(not os.path.exists(os.path.join(PORT, "long660.npz")), reason="long stream not prepared")
def test_long_stream_no_cap(blob_path, ref_blob):
    """A 660-window stream (P04's three sessions + 94 windows of P02 in recording order, one stream): no cap (NightRef
    stops at its tmax of 400; the port grows its buffers): every window answered, bit for bit night_ref.run_stream with
    tmax 700, causal (a 450-window prefix = the full run's first rows), time per window and the buffers' size recorded."""
    import time
    from track2 import night_ref
    X = np.load(os.path.join(PORT, "long660.npz"))["X"]
    torch.set_num_threads(1)
    nb = NightBranch(blob_path, {}, torch.device("cpu"))
    t0 = time.perf_counter()
    P = _run(nb, X)
    dt = (time.perf_counter() - t0) / len(X)
    assert P.shape == (660, 3) and np.isfinite(P).all() and nb.n == 660 and len(nb.R) >= 660
    ref = night_ref.NightRef(ref_blob, CFG["m1_prm"], "cpu", tmax=700)
    ref.reset()
    P_ref = np.array([ref.step(x) for x in X])
    assert np.array_equal(P, P_ref), float(np.abs(P - P_ref).max())
    assert np.array_equal(_run(nb, X[:450]), P[:450])
    mb = (sum(a.nbytes for a in nb.e1) + sum(a.nbytes for a in nb.F.values()) + nb.R.nbytes) / 2 ** 20
    print(f"long stream: {1000 * dt:.1f} ms per window on one CPU thread, buffers {mb:.1f} MB")
    assert mb < 50


@need_port
def test_nmax(blob_path):
    X, _, _ = _case("m1")
    nb = NightBranch(blob_path, {"nmax": 12}, torch.device("cpu"))
    P = [nb.step(np.asarray(x, np.float64)) for x in X[:15]]
    assert all(q is not None for q in P[:12]) and all(q is None for q in P[12:])
    assert np.array_equal(np.array(P[:12]), _run(NightBranch(blob_path, {}, torch.device("cpu")), X[:12]))


def test_settings_outside_m1_are_refused(tmp_path, ref_blob):
    for bad in ({"gw": 1}, {"gviews": ["bp"]}, {"fviews": ["dc"]}, {"gc": 1}, {"vw": {"bp": 2.0}}, {"views": ["psd"]}, {"cviews": ["bp"]}):
        b = vb.from_ref(ref_blob)
        b["prm"] = dict(b["prm"], **bad)
        torch.save(b, tmp_path / "x.pt")
        with pytest.raises(ValueError):
            NightBranch(tmp_path / "x.pt", {}, torch.device("cpu"))
    b = vb.from_ref(ref_blob)
    b["format"] = "other"
    torch.save(b, tmp_path / "x.pt")
    with pytest.raises(ValueError):
        NightBranch(tmp_path / "x.pt", {}, torch.device("cpu"))
    torch.save(vb.from_ref(ref_blob), tmp_path / "x.pt")
    for cfg in ({"w": -0.1}, {"w": 1.5}, {"nmax": 3}):          # nmax: optional, absent = no limit
        with pytest.raises(ValueError):
            NightBranch(tmp_path / "x.pt", cfg, torch.device("cpu"))


def test_blob_layout(ref_blob):
    """night.pt holds plain tensors (weights_only load), the read-out weights transposed in the reference's layout."""
    b = vb.from_ref(ref_blob)
    assert b["format"] == "night-m1-v1" and len(b["enc"]) == 4 and b["prior"].dtype == torch.float64
    for k in ("dc", "bpt_1"):
        W = ref_blob["statics"][f"{k}/P02/W"]
        assert np.array_equal(b["statics"][f"{k}/WT"].numpy(), W.T) and b["statics"][f"{k}/WT"].is_contiguous()


@pytest.mark.skipif(not os.path.exists(ALL_BLOB), reason="shipped night.pt not built")
def test_shipped_blob_loads():
    nb = NightBranch(ALL_BLOB, {"w": 0.05}, torch.device("cpu"))
    b = torch.load(ALL_BLOB, weights_only=True)
    assert b["fold"] == "ALL" and b["prm"] == CFG["m1_prm"] and len(nb.nets) == 4
    rng = np.random.default_rng(0)
    P = [nb.step(rng.normal(size=(41, 480)) * 10.) for _ in range(60)]
    assert all(q is not None and np.isfinite(q).all() for q in P)


# ----------------------------------------------------------------------------------------- inside the package
@pytest.fixture(scope="module")
def pkg41():
    """A small fitted package on 41 synthetic channels (classical part only), in the montage the night branch needs."""
    rng = np.random.default_rng(1)
    X, meta = [], {k: [] for k in ("subject", "session", "run", "start", "y")}
    for p in ("P01", "P02", "P03"):
        mix = np.eye(41) + 0.2 * rng.normal(size=(41, 41))
        for j in range(40):
            y = int(rng.integers(3))
            x = rng.normal(size=(41, 480)) * 10.
            x[3 * y:3 * y + 3] += 10. * np.sin(2 * np.pi * (8 + 4 * y) * np.arange(480) / 120)
            X.append(mix @ x)
            for k, v in zip(meta, (p, "1", str(1 + j // 20), float(j), y)):
                meta[k].append(v)
    meta = {k: np.array(v) for k, v in meta.items()}
    meta["y"] = meta["y"].astype(int)
    X = np.array(X, np.float32)
    W = pk.fit(X, meta, np.arange(len(X)), 120., CH41, dict(views=["le", "tsg"], router_view="le", w_max=0.5, C_router=0.01, deep_w=0.),
               log=lambda *a: None)
    return W, X


def _model(W, sdir, update=None, device="cpu"):
    W = dict(W)
    if update:
        cfg = json.loads(str(W["config_json"]))
        cfg.update(update)
        W["config_json"] = np.array(json.dumps(cfg))
    m = StreamModel(W, dict(sfreq=120., n_chans=41, n_times=480, n_classes=3, device=device, submission_dir=str(sdir)))
    m.reset_state()
    return m


def _stream(m, X):
    m.reset_state()
    return np.array([m.decision(X[i:i + 1])[0] for i in range(len(X))])


def _old_module(commit):
    r = subprocess.run(["git", "show", f"{commit}:track2/proteus_submission.py"], cwd=ROOT, capture_output=True)
    if r.returncode:      # audit export: the earlier inference files are in the source repository's Git history only
        pytest.skip(f"commit {commit} of the source repository is not in this checkout's Git history")
    src = r.stdout
    path = os.path.join(ROOT, f".cache/track2/v34/submission_{commit}.py")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(src)
    spec = importlib.util.spec_from_file_location(f"sub_{commit}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("commit", ["d58b23c", "7339c7e"])
def test_key_absent_is_the_earlier_file_bit_for_bit(pkg41, tmp_path, commit):
    """Without the key (absent, null, false) the new file answers as gated-v32sa's file (d58b23c) and v33's (7339c7e)."""
    W, X = pkg41
    old = _old_module(commit)
    mo = old.StreamModel(dict(W), dict(sfreq=120., n_chans=41, n_times=480, n_classes=3, device="cpu", submission_dir=str(tmp_path)))
    ref = _stream(mo, X[:70])
    for upd in (None, {"night": None}, {"night": False}):
        m = _model(W, tmp_path, upd)
        assert m.night is None
        assert np.array_equal(_stream(m, X[:70]), ref)


@need_port
def test_package_product(pkg41, blob_path):
    """With the key: every window's answer = the package's answer x (p_night + 1e-6)^w, renormalised, with p_night from a
    stand-alone NightBranch on the same prepared windows; reset_state clears the branch; the warm-up leaves no trace."""
    W, X = pkg41
    sdir = blob_path.parent
    base = _model(W, sdir)
    m = _model(W, sdir, {"night": {"w": 0.05, "nmax": 400, "file": blob_path.name}})
    assert isinstance(m.night, NightBranch) and m.night.w == 0.05 and m.night.n == 0
    nb = NightBranch(blob_path, {"w": 0.05}, torch.device("cpu"))
    pb = _stream(base, X)
    pm = _stream(m, X)
    q = _run(nb, np.asarray(X, np.float64))
    want = pb * (q + 1e-6) ** 0.05
    want = want / want.sum(1, keepdims=True)
    assert np.array_equal(pm, want)
    assert (pm.argmax(1) != pb.argmax(1)).sum() >= 0              # (information: the product may move decisions)
    # a second stream after reset_state = a fresh model on it
    p2 = _stream(m, X[::-1][:50])
    m2 = _model(W, sdir, {"night": {"w": 0.05, "file": blob_path.name}})
    assert np.array_equal(p2, _stream(m2, X[::-1][:50]))
    # w = 0: the package's output (up to the renormalisation)
    m0 = _model(W, sdir, {"night": {"w": 0.0, "file": blob_path.name}})
    assert np.allclose(_stream(m0, X[:30]), pb[:30], atol=1e-15)


@need_port
def test_package_degenerate_and_fallback(pkg41, blob_path, monkeypatch):
    W, X = pkg41
    sdir = blob_path.parent
    base = _model(W, sdir)
    m = _model(W, sdir, {"night": {"file": blob_path.name}})
    Y = np.asarray(X[:40], np.float64).copy()
    Y[5] = np.nan                     # NaN window: zeros after _prepare; the night branch leaves it out
    Y[12, 4] = 0.                     # one flat channel
    Y[20] *= 1e5                      # amplitude outlier
    pm, pb = _stream(m, Y), _stream(base, Y)
    assert np.isfinite(pm).all() and np.allclose(pm.sum(1), 1.)
    assert np.array_equal(pm[5], pb[5]) and np.array_equal(pm[20], pb[20])
    assert m.night.n == 38 and not m.night.failed
    # a numerical failure inside the branch: the package answers alone from there on, the stream goes on
    m.reset_state()
    out = [m.decision(Y[i:i + 1])[0] for i in range(10)]
    monkeypatch.setattr(m.night, "_learn", lambda t, n: (_ for _ in ()).throw(np.linalg.LinAlgError("test")))
    out += [m.decision(Y[i:i + 1])[0] for i in range(10, 25)]
    assert m.night.failed
    assert np.array_equal(np.array(out[10:]), pb[10:25])
    # very short streams
    for k in (1, 2, 3):
        assert np.isfinite(_stream(m, Y[:k])).all()


def test_configuration(pkg41, tmp_path, ref_blob):
    W, X = pkg41
    torch.save(vb.from_ref(ref_blob), tmp_path / "night.pt")
    with pytest.raises(FileNotFoundError):
        _model(W, tmp_path, {"night": {"file": "missing.pt"}})
    m = _model(W, tmp_path, {"night": True})               # true: the defaults (w 0.05, night.pt)
    assert m.night.w == 0.05 and m.night.nmax is None and m.night.guard == 100.
    # CPU fallback: a CUDA device asked for without a GPU (or on a GPU machine: the branch follows the deep branches' device)
    mc = _model(W, tmp_path, {"night": True}, device="cuda")
    assert str(mc.night.dev) == str(mc.deep_device)
    assert np.isfinite(_stream(mc, X[:8])).all()


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data/track2/official/proteus_windows_uv.npz")), reason="released data not here")
def test_guard_leaves_every_released_window_in():
    """The night branch's amplitude rule (100x against the running median of the stream's earlier windows) flags no
    released window in any of the four delivery orders (largest ratio 9.1, P05 by task), unlike the package's 8x."""
    from track2.night_core import make_order
    d = dict(np.load(os.path.join(ROOT, "data/track2/official/proteus_windows_uv.npz")))
    A = np.log(np.median(d["X"].astype(np.float64).std(-1), axis=1) + 1e-12)
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    ses = d["session"].astype(str)
    worst = 0.
    for mode in ("chrono", "task", "shuffle", "runshuffle"):
        for p in sorted(set(subj)):
            for s in sorted(set(ses[subj == p])):
                amp = []
                for r in make_order(d, np.flatnonzero((subj == p) & (ses == s)), mode, 0):
                    if len(amp) >= 5:
                        worst = max(worst, abs(A[r] - float(np.median(amp))))
                    amp.append(A[r])
    assert np.log(8.) < worst < np.log(100.)
