"""Request R87: the opt-in path of stage `data` that downloads the pinned window file from a GitHub release asset
(--data-from-release, off by default). CPU, no network: release_download, the harness and the extraction are mocked."""
import inspect
import os

import pytest

from track2 import reproduce as R
from test_track2_reproduce_r86 import _args, _data_stage, _extracted

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _release(monkeypatch, content=None, fail=None):
    """release_download mocked: writes `content` (the pinned file's bytes by default) or raises `fail`; -> recorded calls."""
    calls = []

    def dl(tag, fname, dst):
        calls.append((tag, fname, str(dst)))
        if fail:
            raise fail
        open(dst, "wb").write(content if content is not None else (R.ROOT / "pinned.npz").read_bytes())
        return "gh"
    monkeypatch.setattr(R, "release_download", dl)
    return calls


def test_constants_name_the_file_the_stage_expects():
    assert R.WINDOWS_RELEASE_TAG == "track2-data-windows" and R.WINDOWS_ASSET == R.WINDOWS.name == "proteus_windows_uv.npz"
    assert "--data-from-release" in inspect.getsource(R.main)
    src = inspect.getsource(R.windows_from_release)
    assert "release_download(WINDOWS_RELEASE_TAG, WINDOWS_ASSET, part)" in src and "urllib" not in src      # the one helper


@pytest.mark.parametrize("exists", [False, True])
def test_flag_off_no_download_attempted(monkeypatch, tmp_path, exists):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=exists)
    calls = _release(monkeypatch)
    R.stage_data(_args())                                   # no data_from_release attribute: as before R87
    R.stage_data(_args(data_from_release=False))
    assert calls == [] and _extracted(cmds) is (not exists)


def test_flag_on_asset_with_the_pinned_sha_is_used(monkeypatch, tmp_path, capsys):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=False)
    calls = _release(monkeypatch)
    R.stage_data(_args(data_from_release=True))
    out = capsys.readouterr().out
    assert calls == [("track2-data-windows", "proteus_windows_uv.npz", str(R.WINDOWS) + ".release")]
    assert not _extracted(cmds) and R.file_sha256(R.WINDOWS) == R.WINDOWS_SHA256 and "equals the pinned value" in out
    assert not os.path.exists(str(R.WINDOWS) + ".release")
    R.stage_data(_args(data_from_release=True))             # the file is there now: used, not fetched again
    assert len(calls) == 1 and "using the existing" in capsys.readouterr().out


def test_flag_on_an_existing_file_is_not_replaced(monkeypatch, tmp_path):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=True)
    calls = _release(monkeypatch)
    R.stage_data(_args(data_from_release=True))
    assert calls == [] and not _extracted(cmds)


def test_flag_on_wrong_sha_is_refused(monkeypatch, tmp_path):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=False)
    _release(monkeypatch, content=b"not the pinned windows")
    with pytest.raises(SystemExit, match="not the pinned .*refused"):
        R.stage_data(_args(data_from_release=True))
    assert not R.WINDOWS.exists() and not os.path.exists(str(R.WINDOWS) + ".release") and not _extracted(cmds)


def test_flag_on_asset_missing_extracts_with_a_message(monkeypatch, tmp_path, capsys):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=False)
    _release(monkeypatch, fail=RuntimeError("gh release download exited 1: release not found; HTTPS: "
                                            "FileNotFoundError('release track2-data-windows has no asset proteus_windows_uv.npz')"))
    R.stage_data(_args(data_from_release=True))
    out = capsys.readouterr().out
    assert "could not fetch proteus_windows_uv.npz" in out and "extracting it from the PROTEUS release instead" in out
    assert _extracted(cmds) and "NOTE" in out               # the mocked extraction, checked as before
    assert not os.path.exists(str(R.WINDOWS) + ".release")


def test_flag_on_with_rebuild_data_extracts(monkeypatch, tmp_path):
    cmds, _ = _data_stage(monkeypatch, tmp_path, windows_exists=False)
    calls = _release(monkeypatch)
    R.stage_data(_args(data_from_release=True, rebuild_data=True))
    assert calls == [] and _extracted(cmds)


def test_publish_script_is_draft_and_attributes_proteus():
    src = open(os.path.join(ROOT, "scripts/track2_publish_windows.sh")).read()
    assert R.WINDOWS_SHA256 in src and R.WINDOWS_RELEASE_TAG in src and R.RELEASE_REPO in src
    assert "--draft" in src and "CC-BY-4.0" in src and "10.82901/nemar.nm000290" in src
