import hashlib
import subprocess

import pytest

from track2.download_proteus import download_entry, verify


def test_git_blob_checksum_and_existing_file_skip(tmp_path, monkeypatch):
    contents = b"participant_id\tage\nsub-P01\t18-29\n"
    entry = {"path": "participants.tsv", "size": len(contents), "checksum_algorithm": "git",
             "checksum": hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()}
    (tmp_path / entry["path"]).write_bytes(contents)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Verified file was downloaded again"))
    assert download_entry(entry, tmp_path) == "already_verified"


def test_resumed_download_is_verified_before_publishing(tmp_path, monkeypatch):
    contents = b"EDF test signal"
    entry = {"path": "sub-P01/signal.edf", "size": len(contents), "checksum_algorithm": "sha256",
             "checksum": hashlib.sha256(contents).hexdigest(), "bytes_url": "https://example.test/signal.edf"}
    dest = tmp_path / entry["path"]
    dest.parent.mkdir()
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(contents[:4])

    def curl(arguments, check):
        assert arguments[arguments.index("--continue-at") + 1] == "-"
        assert part.read_bytes() == contents[:4]
        assert not dest.exists()
        with part.open("ab") as handle:
            handle.write(contents[4:])

    monkeypatch.setattr(subprocess, "run", curl)
    assert download_entry(entry, tmp_path) == "downloaded_verified"
    assert dest.read_bytes() == contents
    assert not part.exists()
    dest.write_bytes(b"X" * len(contents))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify(dest, entry)


def test_reject_manifest_path_outside_dataset(tmp_path):
    with pytest.raises(ValueError, match="Invalid manifest path"):
        download_entry({"path": "../outside.edf"}, tmp_path)
