"""Request R86: the six steps of track2/reproduce.py that the from-scratch rehearsal (reports/track2/chain-v34-rebuild.md, section 1)
could not run from the committed configuration. CPU, no network and no Modal call: downloads, extractions and launches are mocked."""
import hashlib
import inspect
import io
import json
import os
import sys
import types

import numpy as np
import pytest

from track2 import reproduce as R
from track2 import runid_modal as RM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V34T4 = "pnpl-proteus-gated-v34t4"


def _args(**kw):
    return types.SimpleNamespace(**{"prefix": "audit-", "only": V34T4, "force": False, "inplace": False, "rebuild_data": False,
                                    "corpus_dir": "", "gpu": False, "logdir": "", **kw})


# ---------------------------------------------------------------- 1. lock file of .venv-official2

def test_official2_lock_is_only_pinned_requirements():
    from packaging.requirements import Requirement
    lines = [x.strip() for x in open(os.path.join(ROOT, "requirements-official2-lock.txt"))]
    reqs = [Requirement(x) for x in lines if x and not x.startswith("#")]        # a uv status line does not parse
    assert len(reqs) == 191 and all(len(r.specifier) == 1 and next(iter(r.specifier)).operator == "==" for r in reqs)
    assert {"neuralbench", "neuralset"} <= {r.name for r in reqs} and not any("environment at" in x for x in lines)


# ---------------------------------------------------------------- 2. hf of the running environment

def test_hf_download_calls_the_hf_next_to_the_interpreter(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/hf").write_text("")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin/python"))
    cmds = []
    monkeypatch.setattr(R, "run", lambda cmd, **kw: cmds.append([str(c) for c in cmd]))
    R.hf_download("brain-bzh/reve-base", "dc2a075c")
    assert cmds == [[str(tmp_path / "bin/hf"), "download", "brain-bzh/reve-base", "--revision", "dc2a075c"]]


def test_hf_download_falls_back_to_the_python_api(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "a/python"))
    monkeypatch.setattr(R, "PY", str(tmp_path / "b/python"))
    monkeypatch.setattr(R, "run", lambda *a, **k: pytest.fail("no hf executable here"))
    got = []
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision=None: got.append((repo, revision)))
    R.hf_download("brain-bzh/reve-positions", "befa5b57")
    assert got == [("brain-bzh/reve-positions", "befa5b57")] and "snapshot_download" in capsys.readouterr().out


def test_no_stage_calls_hf_from_path():
    src = inspect.getsource(R)
    assert '["hf"' not in src and "'hf'," not in src
    assert inspect.getsource(R.stage_data).count("hf_download(repo, rev)") == 1 and "hf_download(REVEL_REPO" in inspect.getsource(R.stage_deep)


# ---------------------------------------------------------------- 4. window file: the pinned file if it is there, else extract and check

def _npz(path, X, **meta):
    base = dict(y=np.arange(len(X)) % 3, ch_names=np.array(["C2", "CP2", "P2"]), sfreq=np.array(120.0),
                subject=np.array(["P01"] * len(X)), run=np.array(["2"] * len(X)))
    np.savez(path, X=X, **{**base, **meta})
    return path


def _windows(n=6, seed=0):
    return (np.random.default_rng(seed).standard_normal((n, 3, 40)) * 30).astype(np.float32)


def test_fingerprint_passes_last_bit_differences_and_refuses_real_ones(tmp_path):
    X = _windows()
    ref = R.window_fingerprint(_npz(tmp_path / "ref.npz", X))
    assert R.windows_within_tolerance(R.window_fingerprint(_npz(tmp_path / "same.npz", X.copy())), ref)[0]
    Y = X.copy()
    Y[[0, 2, 5], [1, 0, 2], [3, 7, 39]] = np.nextafter(Y[[0, 2, 5], [1, 0, 2], [3, 7, 39]], np.inf, dtype=np.float32)
    ok, msg = R.windows_within_tolerance(R.window_fingerprint(_npz(tmp_path / "ulp.npz", Y)), ref)
    assert ok and "within the tolerance" in msg
    assert R.windows_within_tolerance(R.window_fingerprint(_npz(tmp_path / "all.npz", np.nextafter(X, np.inf, dtype=np.float32))), ref)[0]
    bad = {"two channels swapped": X[:, [1, 0, 2]], "shifted by one sample": np.roll(X, 1, axis=2),
           "scaled by 1 + 1e-5": X * np.float32(1.00001), "one sample + 0.5": X + np.pad(np.full((1, 1, 1), 0.5, np.float32), ((0, 5), (0, 2), (0, 39)))}
    for what, Z in bad.items():
        ok, msg = R.windows_within_tolerance(R.window_fingerprint(_npz(tmp_path / "bad.npz", Z.astype(np.float32))), ref)
        assert not ok and "beyond the tolerance" in msg, what
    ok, msg = R.windows_within_tolerance(R.window_fingerprint(_npz(tmp_path / "meta.npz", X, run=np.array(["3"] * 6))), ref)
    assert not ok and "metadata arrays differ: ['run']" in msg
    ok, msg = R.windows_within_tolerance(R.window_fingerprint(_npz(tmp_path / "short.npz", X[:5], y=np.arange(6) % 3,
                                                                   subject=np.array(["P01"] * 6), run=np.array(["2"] * 6))), ref)
    assert not ok and "X is float32 [5, 3, 40]" in msg


def test_check_windows_bit_for_bit_note_or_stop(monkeypatch, tmp_path, capsys):
    X = _windows()
    ref = _npz(tmp_path / "ref.npz", X)
    monkeypatch.setattr(R, "WINDOWS_SHA256", R.file_sha256(ref))
    (tmp_path / "fp.json").write_text(json.dumps(R.window_fingerprint(ref)))
    monkeypatch.setattr(R, "WINDOWS_FINGERPRINT", tmp_path / "fp.json")
    assert R.check_windows(ref) is True and "NOTE" not in capsys.readouterr().out
    Y = X.copy()
    Y[1, 1, 1] = np.nextafter(Y[1, 1, 1], np.inf, dtype=np.float32)
    assert R.check_windows(_npz(tmp_path / "linux.npz", Y)) is False
    out = capsys.readouterr().out
    assert "NOTE" in out and "not the pinned" in out and "chain-v34-rebuild.md" in out and "bit for bit" in out
    with pytest.raises(SystemExit, match="--rebuild-data"):
        R.check_windows(_npz(tmp_path / "wrong.npz", X[:, [2, 1, 0]]))


def _data_stage(monkeypatch, tmp_path, windows_exists):
    """stage_data with the harness, the venvs, the downloads and the extraction mocked; -> recorded commands."""
    for d in ("vendor/competition-main", "vendor/competition"):
        (tmp_path / d / "benchmark_utils").mkdir(parents=True)
    (tmp_path / "py-official").write_text("")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "PY_OFFICIAL", str(tmp_path / "py-official"))
    monkeypatch.setattr(R, "RELEASE", tmp_path / "data/track2/nm000290-v1.0.0")
    R.RELEASE.mkdir(parents=True)
    monkeypatch.setattr(R, "WINDOWS", tmp_path / "data/track2/official/proteus_windows_uv.npz")
    R.WINDOWS.parent.mkdir(parents=True)
    X = _windows()
    ref = _npz(tmp_path / "pinned.npz", X)
    monkeypatch.setattr(R, "WINDOWS_SHA256", R.file_sha256(ref))
    (tmp_path / "fp.json").write_text(json.dumps(R.window_fingerprint(ref)))
    monkeypatch.setattr(R, "WINDOWS_FINGERPRINT", tmp_path / "fp.json")
    if windows_exists:
        R.WINDOWS.write_bytes(ref.read_bytes())
    cmds, hf = [], []
    monkeypatch.setattr(R, "hf_download", lambda repo, rev: hf.append((repo, rev)))

    def run(cmd, **kw):
        cmd = [str(c) for c in cmd]
        cmds.append(cmd)
        if "track2/official_extract.py" in cmd:            # the 'Linux' extraction: one sample one float32 step away
            Y = X.copy()
            Y[0, 0, 0] = np.nextafter(Y[0, 0, 0], np.inf, dtype=np.float32)
            _npz(cmd[cmd.index("--out") + 1], Y)
    monkeypatch.setattr(R, "run", run)
    return cmds, hf


def _extracted(cmds):
    return any("track2/official_extract.py" in c for c in cmds)


def test_data_uses_the_pinned_file_when_it_is_there(monkeypatch, tmp_path, capsys):
    cmds, hf = _data_stage(monkeypatch, tmp_path, windows_exists=True)
    R.stage_data(_args())
    out = capsys.readouterr().out
    assert not _extracted(cmds) and "using the existing" in out and "equals the pinned value" in out and R.WINDOWS_SHA256 in out
    assert hf == list(R.HF_PINS.items()) and [c[2] for c in cmds] == ["track2.download_proteus"]


@pytest.mark.parametrize("flag", ["rebuild_data", "force"])
def test_data_extracts_again_only_when_asked(monkeypatch, tmp_path, capsys, flag):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=True)
    R.stage_data(_args(**{flag: True}))
    assert _extracted(cmds)
    out = capsys.readouterr().out
    assert "NOTE" in out and "within the tolerance" in out          # the mocked extraction differs in one last bit
    assert "--rebuild-data" in inspect.getsource(R.main)


def test_data_extracts_when_the_file_is_missing_and_accepts_a_tolerated_one_after(monkeypatch, tmp_path, capsys):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=False)
    R.stage_data(_args())
    assert _extracted(cmds) and "NOTE" in capsys.readouterr().out
    n = len(cmds)
    R.stage_data(_args())                                           # a second run keeps the tolerated file and does not stop
    assert not _extracted(cmds[n:]) and "another sha256 than the pinned one" in capsys.readouterr().out


def test_night_takes_encoders_trained_on_the_window_file_here():
    src = inspect.getsource(R.stage_night)
    assert 'rec[s]["data_sha256"] == want' in src and "want = windows_sha256()" in src


@pytest.mark.skipif(not os.path.exists(R.WINDOWS), reason="released windows not extracted on this machine")
def test_committed_fingerprint_is_the_pinned_file():
    fp = json.load(open(R.WINDOWS_FINGERPRINT))
    assert fp["sha256"] == R.WINDOWS_SHA256 and len(fp["meta"]) == 11 and fp["X"]["shape"] == [2655, 41, 480]
    if R.file_sha256(R.WINDOWS) == R.WINDOWS_SHA256:
        ok, msg = R.windows_within_tolerance(R.window_fingerprint(R.WINDOWS), fp)
        # audit export: the fingerprint was written on the Mac that made the pinned file. The float64 window sums of the same
        # bytes differ in their last bits with the CPU (order of summation; 1.07e-17 on Linux x86-64), so the source's
        # expectation of exactly "0.00e+00" holds on that machine only. Here: far below the tolerance of 1e-6.
        import re
        assert ok and float(re.search(r"window sum ([0-9.e+-]+) <=", msg).group(1)) < 1e-12


# ---------------------------------------------------------------- 5. corpus folder of the run-identity launcher

def test_runid_corpus_default_prefixed_and_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    assert R.runid_corpus(_args()) == "corpus" == R.RUNID_CORPUS == RM.CORPUS
    R.corpus_report("audit-").parent.mkdir(parents=True)
    R.corpus_report("audit-").write_text("{}")                   # stage corpus built /audit-corpus here
    assert R.runid_corpus(_args()) == "audit-corpus"
    assert R.runid_corpus(_args(prefix="other-")) == "corpus"
    assert R.runid_corpus(_args(corpus_dir="/mycorpus/")) == "mycorpus"
    assert RM.data_dir("corpus") == "runid-data" and RM.data_dir("audit-corpus") == "runid-data-audit-corpus"


def _runid_cmds(monkeypatch, tmp_path, **kw):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    cmds = []
    monkeypatch.setattr(R, "run", lambda cmd, **k: cmds.append([str(c) for c in cmd]))
    monkeypatch.setattr(R, "volume_get", lambda *a: False)
    monkeypatch.setattr(R, "wait_volume", lambda *a, **k: None)
    R.stage_runid(_args(**kw))
    (cmd,) = cmds
    assert cmd[1:4] == ["run", "--detach", "track2/runid_modal.py::main"] and cmd[cmd.index("--folds") + 1] == "ALL"
    return cmd


def test_runid_command_unchanged_by_default_and_names_a_rebuilt_corpus(monkeypatch, tmp_path):
    cmd = _runid_cmds(monkeypatch, tmp_path)
    assert "--corpus" not in cmd and cmd[cmd.index("--prefix") + 1] == "audit-"       # the command as before R86
    R.corpus_report("audit-").parent.mkdir(parents=True)
    R.corpus_report("audit-").write_text("{}")
    cmd = _runid_cmds(monkeypatch, tmp_path)
    assert cmd[cmd.index("--corpus") + 1] == "audit-corpus"
    cmd = _runid_cmds(monkeypatch, tmp_path, corpus_dir="corpus")
    assert "--corpus" not in cmd


def test_runid_launcher_reads_the_named_folder_and_the_recipe_no_external_rows():
    src = open(os.path.join(ROOT, "track2/runid_modal.py")).read()
    assert 'rt.build_ext(f"/ext/{corpus}", f"{OUT}/{data}")' in src and '"/ext/corpus"' not in src
    assert 'def main(jobs: str, folds: str = ",".join(PEOPLE), prefix: str = "", corpus: str = CORPUS)' in src
    assert 'def fold(name, cfg, held, data="runid-data")' in src and 'np.load(f"{OUT}/{data}/ext_X.npy"' in src
    assert R.RUNID_CFG["ext"] == []                                # runid_train.Fold then selects no external row
    assert "self.E = torch.as_tensor(np.array(EX[eidx.min():eidx.max() + 1]), device=dev) if len(eidx) else None" in \
        open(os.path.join(ROOT, "track2/runid_train.py")).read()


# ---------------------------------------------------------------- 6. shipped ZIPs from the GitHub releases

def _shipped(monkeypatch, tmp_path, name=V34T4, content=b"zip bytes", pin=None):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    (tmp_path / "artifacts/track2").mkdir(parents=True, exist_ok=True)
    (tmp_path / f"artifacts/track2/{name}.sha256").write_text(f"{pin or hashlib.sha256(content).hexdigest()}  {name}.zip\n")
    calls = []

    def dl(tag, fname, dst):
        calls.append((tag, fname))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "wb").write(content)
        return "gh"
    monkeypatch.setattr(R, "release_download", dl)
    return calls


def test_releases_name_existing_pins():
    assert R.RELEASES == {"pnpl-proteus-gated-v34b": "track2-v34b", "pnpl-proteus-gated-v34c": "track2-v34c", V34T4: "track2-v34t4"}
    for name in R.RELEASES:
        assert os.path.exists(os.path.join(ROOT, f"artifacts/track2/{name}.sha256")) and name in R.packages("")
    assert R.SHIPPED_CACHE.startswith("artifacts/track2/") and R.SHIPPED_CACHE.count("/") == 2      # a folder: ignored by Git


def test_a_shipped_zip_in_the_checkout_is_used_as_before(monkeypatch, tmp_path):
    calls = _shipped(monkeypatch, tmp_path)
    (tmp_path / f"artifacts/track2/{V34T4}.zip").write_bytes(b"anything")
    assert R.shipped_zip(V34T4) == tmp_path / f"artifacts/track2/{V34T4}.zip" and calls == []


def test_a_missing_zip_is_fetched_checked_and_reused(monkeypatch, tmp_path, capsys):
    calls = _shipped(monkeypatch, tmp_path)
    got = R.shipped_zip(V34T4)
    assert got == tmp_path / R.SHIPPED_CACHE / f"{V34T4}.zip" and got.read_bytes() == b"zip bytes"
    assert calls == [("track2-v34t4", f"{V34T4}.zip")] and "as committed" in capsys.readouterr().out
    assert not (tmp_path / f"artifacts/track2/{V34T4}.zip").exists()        # never the shipped file's own path
    assert R.shipped_zip(V34T4) == got and len(calls) == 1                   # cached and checked: not fetched again


def test_a_zip_with_another_checksum_is_removed_and_skipped(monkeypatch, tmp_path, capsys):
    _shipped(monkeypatch, tmp_path, pin="0" * 64)
    assert R.shipped_zip(V34T4) is None
    out = capsys.readouterr().out
    assert "not the committed" in out and "comparison skipped" in out and not (tmp_path / R.SHIPPED_CACHE / f"{V34T4}.zip").exists()


def test_an_unavailable_zip_is_skipped_with_a_message(monkeypatch, tmp_path, capsys):
    _shipped(monkeypatch, tmp_path)

    def fail(*a):
        raise RuntimeError("gh release download exited 1: release not found")
    monkeypatch.setattr(R, "release_download", fail)
    assert R.shipped_zip(V34T4) is None
    assert "could not fetch the shipped ZIP (gh release download exited 1" in capsys.readouterr().out
    calls = _shipped(monkeypatch, tmp_path, name="pnpl-proteus-gated-v28")
    assert R.shipped_zip("pnpl-proteus-gated-v28") is None and calls == []
    assert "no GitHub release is listed" in capsys.readouterr().out


def test_release_download_with_gh(monkeypatch, tmp_path):
    monkeypatch.setattr(R.shutil, "which", lambda x: "/usr/bin/gh" if x == "gh" else None)
    seen = []

    def sub_run(cmd, **kw):
        seen.append(cmd)
        d = cmd[cmd.index("--dir") + 1]
        open(os.path.join(d, cmd[cmd.index("--pattern") + 1]), "wb").write(b"from gh")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(R.subprocess, "run", sub_run)
    assert R.release_download("track2-v34t4", "x.zip", tmp_path / "cache/x.zip") == "gh"
    assert (tmp_path / "cache/x.zip").read_bytes() == b"from gh" and os.listdir(tmp_path / "cache") == ["x.zip"]
    assert seen[0][:3] == ["/usr/bin/gh", "release", "download"] and seen[0][3] == "track2-v34t4"
    assert seen[0][seen[0].index("--repo") + 1] == R.RELEASE_REPO


def test_release_download_over_https_without_gh(monkeypatch, tmp_path):
    import urllib.request
    monkeypatch.setattr(R.shutil, "which", lambda x: None)
    monkeypatch.setenv("GH_TOKEN", "tok")
    reqs = []

    def urlopen(req, timeout=None):
        reqs.append(req)
        if req.full_url.endswith("/releases/tags/track2-v34b"):
            body = json.dumps({"assets": [{"name": "y.zip", "url": "https://api.github.com/repos/o/r/releases/assets/7"}]}).encode()
        else:
            body = b"from https"
        r = io.BytesIO(body)
        r.__enter__, r.__exit__ = (lambda: r), (lambda *a: None)
        return r
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert R.release_download("track2-v34b", "y.zip", tmp_path / "y.zip") == "https"
    assert (tmp_path / "y.zip").read_bytes() == b"from https"
    assert reqs[0].full_url == f"https://api.github.com/repos/{R.RELEASE_REPO}/releases/tags/track2-v34b"
    assert reqs[1].get_header("Accept") == "application/octet-stream"
    assert all(r.unredirected_hdrs.get("Authorization") == "Bearer tok" and "Authorization" not in r.headers for r in reqs)


def test_compare_skips_instead_of_failing_when_no_shipped_zip_can_be_had(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    (tmp_path / "artifacts/track2/repro").mkdir(parents=True)
    (tmp_path / "reports/track2").mkdir(parents=True)
    (tmp_path / f"artifacts/track2/repro/audit-{V34T4}.zip").write_bytes(b"rebuilt")
    (tmp_path / f"artifacts/track2/{V34T4}.sha256").write_text("0" * 64 + f"  {V34T4}.zip\n")
    monkeypatch.setattr(R, "release_download", lambda *a: (_ for _ in ()).throw(RuntimeError("offline")))
    from track2 import deep_common
    monkeypatch.setattr(deep_common, "load", lambda *a, **k: (np.zeros((2, 41, 480), np.float32), {}, [], 120.0))
    monkeypatch.setattr(deep_common, "order_key", lambda meta: np.arange(2))
    monkeypatch.setattr(deep_common, "seg_session", lambda meta: np.zeros(2, int))
    monkeypatch.setattr(R, "run", lambda *a, **k: pytest.fail("nothing to stream"))
    monkeypatch.setenv("PNPL_BUDGET_OFF", "1")                      # the stage sets both; restored after the test
    monkeypatch.setattr(sys, "path", list(sys.path))
    R.stage_compare(_args(gpu=True, logdir=str(tmp_path / "logs")))
    out = capsys.readouterr().out
    assert "could not fetch the shipped ZIP (offline): comparison skipped" in out
    assert json.load(open(tmp_path / "reports/track2/reproduce-compare.json")) == {}
