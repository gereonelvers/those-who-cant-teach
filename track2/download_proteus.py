"""Download the pinned public PROTEUS Track 2 release and verify its checksums."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.0.0"
BASE = f"https://data.nemar.org/nm000290/v{VERSION}/"


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Size mismatch: {path}")
    algorithm = entry["checksum_algorithm"]
    if algorithm == "git":
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
    elif algorithm == "sha256":
        digest = hashlib.sha256()
    else:
        raise ValueError(f"Unsupported checksum algorithm: {algorithm}")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["checksum"]:
        raise ValueError(f"Checksum mismatch: {path}")


def download_entry(entry, root):
    relative = PurePosixPath(entry["path"])
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Invalid manifest path: {entry['path']}")
    destination = root / relative
    if destination.exists():
        verify(destination, entry)
        return "already_verified"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if not partial.exists() or partial.stat().st_size != entry["size"]:
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "3", "--connect-timeout", "20", "--max-time", "300",
                        "--continue-at", "-", "--output", str(partial), entry["bytes_url"]],
                       check=True)
    verify(partial, entry)
    partial.replace(destination)
    return "downloaded_verified"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / f"data/track2/nm000290-v{VERSION}")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--report", type=Path, default=ROOT / "reports/track2/proteus-download.json")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.root / "manifest.json"
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                    "--output", str(manifest_path), BASE + "manifest.json"], check=True)
    entries = json.loads(manifest_path.read_text())
    counts, completed_bytes = Counter(), 0
    print(f"nm000290 v{VERSION}: {len(entries)} files, {sum(e['size'] for e in entries)/1e9:.3f} GB", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_entry, entry, args.root): entry for entry in entries}
        for number, future in enumerate(as_completed(futures), 1):
            counts[future.result()] += 1
            completed_bytes += futures[future]["size"]
            if number % 25 == 0 or number == len(entries):
                print(f"Verified {number}/{len(entries)} files, {completed_bytes/1e9:.3f} GB", flush=True)
    report = {"dataset": "nm000290", "version": VERSION, "source": BASE,
              "license": "CC-BY-4.0", "doi": "10.82901/nemar.nm000290",
              "root": str(args.root.resolve()), "files": len(entries), "bytes": completed_bytes,
              "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "checksum_algorithms": dict(Counter(e["checksum_algorithm"] for e in entries)),
              "status": "all_files_checksum_verified", "transfer_counts": dict(counts)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified dataset: {args.root}", flush=True)


if __name__ == "__main__":
    main()
