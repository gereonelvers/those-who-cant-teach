"""Build the one-file audit archive `pnpl-track2-audit-1060839.zip`: this repository, the submitted package and the pinned
window file, laid out so that the pipeline runs from the unpacked folder without Git and without access to GitHub releases.

    python3 tools/make_archive.py --shipped-zip <pnpl-proteus-gated-v34b.zip> --windows <proteus_windows_uv.npz> --out <folder>

Standard library only; needs `git` (the file list is `git ls-files` of the committed tree; the working tree must be clean).

The archive unpacks into `pnpl-track2-audit-1060839/` and holds

  every tracked file of this repository at HEAD                       (deflated; executable bits kept)
  README.txt                                                          tools/archive_README.txt with the commit and the sizes
  artifacts/track2/release/pnpl-proteus-gated-v34b.zip                the submitted package, stored; where stage `compare` looks
                                                                      for it before any download (sha256 in artifacts/track2/)
  data/track2/official/proteus_windows_uv.npz                         the pinned window file, stored; where stage `data` looks
  data/track2/official/proteus_windows_uv.npz.sha256
  data/track2/official/PROTEUS_ATTRIBUTION.txt                        source and licence (CC-BY-4.0) of the window file

Both large files are checked against their pinned sha256 before they are added. Time stamps are the commit's, so the same
commit and the same two files give the same archive bytes."""
import argparse
import hashlib
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TOP = "pnpl-track2-audit-1060839"
PACKAGE = "pnpl-proteus-gated-v34b"
WINDOWS_SHA256 = "6030e45a05f6f67a64b962756d6d04beef8afa6eb1c8ae8a60fdb3c5a6eaed5e"
ATTRIBUTION = """proteus_windows_uv.npz
sha256 6030e45a05f6f67a64b962756d6d04beef8afa6eb1c8ae8a60fdb3c5a6eaed5e, 210,226,322 bytes

Extracted cue windows of the PROTEUS release used by Track 2 of the EEG Foundation Challenge 2026: all 2,655 labelled cue
windows of the ten released people (14 sessions), in microvolts, with their labels and session metadata, as extracted by
track2/official_extract.py through the organizers' pipeline (neuroai 0.4.0, task `_motor_imagery_stream`). Every shipped
model of team PNPL was trained on this file.

Source and licence. This file is an extraction of the organizers' released data, unchanged except for windowing:
"PROTEUS BCI Bordeaux - EEG/EMG Foundation Challenge 2026, Track 02", NEMAR nm000290 v1.0.0
(https://nemar.org/dataset/nm000290, DOI 10.82901/nemar.nm000290), by Pauline Dreyer, Manon Bourdil, Loic Bechon,
Simon Kojima, Sebastien Velut, Sebastien Rimbert, Raphaelle Roy and Fabien Lotte; licensed CC-BY-4.0
(https://creativecommons.org/licenses/by/4.0/). Redistributed under that licence with this attribution; the original
authors do not endorse this extraction. Please cite the dataset when you use it.
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, check=True).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shipped-zip", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True, help="folder for the archive and its .sha256")
    ap.add_argument("--allow-dirty", action="store_true", help="for a trial build: take the working tree's files as they are")
    a = ap.parse_args()
    dirty = git("status", "--porcelain").strip()
    if dirty and not a.allow_dirty:
        sys.exit("the working tree has uncommitted changes: commit first (the archive names its commit)\n" + dirty[:800])
    commit = git("rev-parse", "HEAD").strip() + (" plus uncommitted changes" if dirty else "")
    stamp = time.gmtime(int(git("log", "-1", "--format=%ct").strip()))[:6]
    want_zip = (HERE / f"artifacts/track2/{PACKAGE}.sha256").read_text().split()[0]
    big = [(Path(a.shipped_zip), f"artifacts/track2/release/{PACKAGE}.zip", want_zip),
           (Path(a.windows), "data/track2/official/proteus_windows_uv.npz", WINDOWS_SHA256)]
    for src, _, want in big:
        got = sha256(src)
        if got != want:
            sys.exit(f"{src}: sha256 {got}, expected {want}")
    files = sorted(f for f in git("ls-files").split("\n") if f and (HERE / f).is_file())
    if "README.txt" in files:
        sys.exit("README.txt is tracked: the archive writes its own")
    readme = (HERE / "tools/archive_README.txt").read_text().format(
        commit=commit, date=time.strftime("%d %B %Y", time.gmtime(int(git("log", "-1", "--format=%ct").strip()))),
        zip_sha=want_zip, zip_bytes=f"{big[0][0].stat().st_size:,}", win_sha=WINDOWS_SHA256, win_bytes=f"{big[1][0].stat().st_size:,}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{TOP}.zip"

    def info(name, mode=0o644):
        zi = zipfile.ZipInfo(f"{TOP}/{name}", date_time=stamp)
        zi.external_attr = (0o100000 | mode) << 16
        zi.create_system = 3      # Unix: unzip restores the mode
        return zi

    with zipfile.ZipFile(dst, "w", allowZip64=True) as z:
        zi = info("README.txt")
        zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, readme)
        for f in files:
            p = HERE / f
            zi = info(f, 0o755 if p.stat().st_mode & 0o100 else 0o644)
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, p.read_bytes(), compresslevel=9)
        for name, text in ((big[1][1] + ".sha256", f"{WINDOWS_SHA256}  proteus_windows_uv.npz\n"),
                           ("data/track2/official/PROTEUS_ATTRIBUTION.txt", ATTRIBUTION)):
            zi = info(name)
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, text)
        for src, name, _ in big:      # already compressed: stored, streamed from disk
            zi = info(name)
            zi.compress_type = zipfile.ZIP_STORED
            with open(src, "rb") as fi, z.open(zi, "w", force_zip64=True) as fo:
                for b in iter(lambda: fi.read(1 << 22), b""):
                    fo.write(b)
    digest = sha256(dst)
    (out / f"{TOP}.zip.sha256").write_text(f"{digest}  {TOP}.zip\n")
    print(f"{dst.name}: {dst.stat().st_size:,} bytes, sha256 {digest}")
    print(f"commit {commit}; {len(files)} tracked files, README.txt, the shipped ZIP, the window file with sha256 and attribution")


if __name__ == "__main__":
    main()
