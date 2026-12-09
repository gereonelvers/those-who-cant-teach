"""One virtual environment per distinct Modal image definition (local stand-in).

A Modal image of the launchers is `debian_slim(python_version=V).pip_install(pins...)`. The environment of a function is
therefore decided by V and the pins. python_for(image) returns the interpreter of the virtual environment built from exactly
these: <envs>/<key>/bin/python, key = py<V>-<12 hex digits of the sha256 of the sorted pins>. It is built on first use with
uv (`uv venv --python V`, `uv pip install <pins>`), the same resolver input as Modal's `pip install <pins>`; the Docker image
(docker/Dockerfile.track2-audit) builds all of them ahead.

What the pins leave open (packages they pull in) is fixed in two ways: a committed lock file track2/local_backend/locks/<key>.txt
is passed as constraints when it exists (written by `modal local-envs --freeze` after the verified rebuild), and
PNPL_LOCAL_EXCLUDE_NEWER (default 2026-11-22T00:00:00Z, the day after the last rebuild on Modal that came back bit for bit;
empty = no limit) keeps later uploads out of the resolution.

PNPL_LOCAL_ENVS=current skips all of this and runs every function in the interpreter of the client (tests of the plumbing).
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import _runtime as rt

LOCKS = rt.SHIM.parent / "locks"
EXCLUDE_NEWER = "2026-11-22T00:00:00Z"


def key(spec):
    h = hashlib.sha256(json.dumps([spec["pip"], spec["pip_args"]], sort_keys=True).encode()).hexdigest()[:12]
    return f"py{spec['python']}-{h}"


def root():
    mode = os.environ.get("PNPL_LOCAL_ENVS") or ""
    return None if mode == "current" else Path(mode or rt.store() / "envs")


def _uv():
    uv = shutil.which("uv")
    if not uv:
        raise rt.LocalBackendError("uv is not on PATH; the local backend builds its Python environments with it "
                                   "(https://docs.astral.sh/uv/, or use the image of docker/Dockerfile.track2-audit)")
    return uv


def freeze(python):
    return subprocess.run([_uv(), "pip", "freeze", "--python", str(python)], capture_output=True, text=True, check=True).stdout


def python_for(image, log=print):
    """Interpreter for the functions of `image`; builds the environment if it is not there yet."""
    base = root()
    if image is None or base is None:
        return sys.executable
    spec = image.spec()
    d = base / key(spec)
    python = d / "bin/python"
    if (d / ".ready").exists():
        return python
    base.mkdir(parents=True, exist_ok=True)
    with open(base / f".{d.name}.lock", "w") as lock:       # two clients needing the same environment: one builds, one waits
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (d / ".ready").exists():
            return python
        uv = _uv()
        log(f"[local] building the environment {d.name}: Python {spec['python']}, {' '.join(spec['pip']) or '(no packages)'}",
            file=sys.stderr, flush=True)
        shutil.rmtree(d, ignore_errors=True)
        subprocess.run([uv, "venv", "--python", spec["python"], str(d)], check=True, stdout=sys.stderr)
        lock_file = LOCKS / f"{d.name}.txt"
        if spec["pip"]:
            cmd = [uv, "pip", "install", "--python", str(python), *spec["pip_args"]]
            newer = os.environ.get("PNPL_LOCAL_EXCLUDE_NEWER", EXCLUDE_NEWER)
            if lock_file.exists():
                cmd += ["--constraint", str(lock_file)]
            if newer:
                cmd += ["--exclude-newer", newer]
            subprocess.run(cmd + spec["pip"], check=True, stdout=sys.stderr)
        (d / ".ready").write_text(json.dumps(dict(spec=spec, locked=lock_file.exists(), freeze=freeze(python).splitlines()), indent=1))
    return python


def check_pins(image):
    """Pins of the image that the running interpreter does not meet: [(requirement, installed version or None)]."""
    import importlib.metadata as md
    import re
    bad = []
    for req in (image.spec()["pip"] if image is not None else []):
        m = re.fullmatch(r"\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;]+)\s*", req)
        try:
            have = md.version(m.group(1) if m else re.split(r"[<>=!~\[; ]", req.strip())[0])
        except md.PackageNotFoundError:
            have = None
        if have is None or (m and have != m.group(2)):
            bad.append((req, have))
    return bad
