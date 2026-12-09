"""How the local (Modal-free) rebuild was verified: a rented GPU container that knows nothing of Modal.

NOT part of the reproduction path (that is scripts/reproduce_local.sh, docs/track2/audit/LOCAL_REPRODUCTION.md). This script
only rents the machine: it builds docker/Dockerfile.track2-audit as it is, starts a container from it with one GPU (a Modal
Sandbox, used as a plain GPU rental: no Modal client is installed in the image, the container holds no Modal credentials,
and the pipeline's own check `assert_standin` refuses to run otherwise), unpacks the tracked files of one commit of this
repository there and runs the documented command. Run with an interpreter that has the Modal client (not .venv):

  python scripts/track2_local_rental.py inputs                    # once: pinned window file + shipped ZIP -> volume, sha256 checked
  python scripts/track2_local_rental.py src                       # tracked files of HEAD -> volume (tar of `git archive`)
  python scripts/track2_local_rental.py start <name> [--gpu A10G] [--cpu 16] [--memory 65536] [--hours 24]
  python scripts/track2_local_rental.py run <name> '<shell command in /work/repo>' [--log run]     # detached, logged
  python scripts/track2_local_rental.py sh <name> '<shell command>'                              # waits, prints
  python scripts/track2_local_rental.py put <name> <local file> <path in the container>         # get: the other way
  python scripts/track2_local_rental.py stop <name>
  python scripts/track2_local_rental.py publish <name> <rebuilt zip>      # /persist/out/<name>/<zip> -> pnpl-track2-timing, for the checks

Volume pnpl-track2-local (/persist in the container): /src/<commit>.tar.gz, /inputs, /logs/<name>/, /out/<name>/.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import modal

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("PNPL_RENTAL_STATE") or tempfile.gettempdir()) / "pnpl-track2-local-rental"
APP = "pnpl-track2-local"
VOL = "pnpl-track2-local"
WINDOWS_SHA = "6030e45a05f6f67a64b962756d6d04beef8afa6eb1c8ae8a60fdb3c5a6eaed5e"
ZIP_SHA = "71ea0de5a617d094306cafb42d90b9a577e63c1772de085891f31b0b67797d0d"
ZIP = "pnpl-proteus-gated-v34b.zip"


def image():
    """docker/Dockerfile.track2-audit, built from the context its .dockerignore describes (the two lock files and track2/)."""
    import shutil
    ctx = STATE / "ctx"
    shutil.rmtree(ctx, ignore_errors=True)
    (ctx / "docker").mkdir(parents=True)
    for f in ("requirements-lock.txt", "requirements-official2-lock.txt"):
        shutil.copy(ROOT / f, ctx / f)
    shutil.copy(ROOT / "docker/Dockerfile.track2-audit", ctx / "docker/Dockerfile.track2-audit")
    shutil.copytree(ROOT / "track2", ctx / "track2", ignore=shutil.ignore_patterns("__pycache__"))
    return modal.Image.from_dockerfile(str(ctx / "docker/Dockerfile.track2-audit"), context_dir=str(ctx))


def sh(*cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def cmd_inputs(a):
    """Copy the pinned window file and the shipped ZIP from the development volumes to /persist/inputs (inside Modal), checked."""
    app = modal.App(APP + "-inputs")
    vol = modal.Volume.from_name(VOL, create_if_missing=True)
    v34 = modal.Volume.from_name("pnpl-track2-v34")
    timing = modal.Volume.from_name("pnpl-track2-timing")

    @app.function(volumes={"/persist": vol, "/v34": v34, "/timing": timing}, timeout=1800, serialized=True)
    def copy(win_sha, zip_sha, zip_name):
        import hashlib, os, shutil      # noqa: E401
        os.makedirs("/persist/inputs", exist_ok=True)
        out = {}
        for src, dst, want in (("/v34/data/proteus_windows_uv.npz", "/persist/inputs/proteus_windows_uv.npz", win_sha),
                               (f"/timing/{zip_name}", f"/persist/inputs/{zip_name}", zip_sha)):
            shutil.copyfile(src, dst)
            got = hashlib.sha256(open(dst, "rb").read()).hexdigest()
            assert got == want, (dst, got, want)
            out[dst] = got
        vol.commit()
        return out
    with modal.enable_output(), app.run():
        print(json.dumps(copy.remote(WINDOWS_SHA, ZIP_SHA, ZIP), indent=1))


def cmd_publish(a):
    """Copy a rebuilt ZIP from /persist/out/<name>/ to pnpl-track2-timing:/<zip> (inside Modal), where the checks of
    track2/local_chk_modal.py read it. Prints its sha256."""
    app = modal.App(APP + "-publish")
    vol = modal.Volume.from_name(VOL)
    timing = modal.Volume.from_name("pnpl-track2-timing")

    @app.function(volumes={"/persist": vol, "/timing": timing}, timeout=1800, serialized=True)
    def copy(name, zip_name):
        import hashlib, os, shutil      # noqa: E401
        src, dst = f"/persist/out/{name}/{zip_name}", f"/timing/{zip_name}"
        assert not os.path.exists(dst), f"{dst} exists: a rebuilt ZIP never replaces a file on the volume"
        shutil.copyfile(src, dst)
        timing.commit()
        return dict(file=dst, bytes=os.path.getsize(dst), sha256=hashlib.sha256(open(dst, "rb").read()).hexdigest(), listing=sorted(os.listdir(f"/persist/out/{name}")))
    with modal.enable_output(), app.run():
        print(json.dumps(copy.remote(a.name, a.zip), indent=1))


def cmd_src(a):
    """Tracked files of HEAD as one tar on the volume; the commit must be pushed (the run is of a published commit)."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"      # LFS files (other tracks' packages) stay pointers, as in a clone without LFS
    STATE.mkdir(parents=True, exist_ok=True)
    tar = STATE / f"{commit}.tar.gz"
    if a.base:      # only what changed since a commit already on the volume: applied over that tree in the container
        files = subprocess.run(["git", "diff", "--name-only", "--diff-filter=d", a.base, "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        tar = STATE / f"{commit}.over.{a.base[:12]}.tar.gz"
        with open(tar, "wb") as f:
            p1 = subprocess.Popen(["git", "archive", "--format=tar", "HEAD", *files], cwd=ROOT, stdout=subprocess.PIPE)
            subprocess.run(["gzip", "-1"], stdin=p1.stdout, stdout=f, check=True)
    else:
        with open(tar, "wb") as f:
            p1 = subprocess.Popen(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, stdout=subprocess.PIPE)
            subprocess.run(["gzip", "-1"], stdin=p1.stdout, stdout=f, check=True)
    print(tar, tar.stat().st_size, hashlib.sha256(tar.read_bytes()).hexdigest() if tar.stat().st_size < 2 ** 28 else "")
    vol = modal.Volume.from_name(VOL, create_if_missing=True)
    with vol.batch_upload(force=True) as b:
        b.put_file(str(tar), f"/src/{tar.name}")
    tar.unlink()
    print(f"uploaded /src/{tar.name}")


def _sb(name):
    return modal.Sandbox.from_id((STATE / f"{name}.id").read_text().strip())


def cmd_start(a):
    app = modal.App.lookup(APP, create_if_missing=True)
    vol = modal.Volume.from_name(VOL, create_if_missing=True)
    with modal.enable_output():
        sb = modal.Sandbox.create("sleep", "infinity", image=image(), app=app, gpu=a.gpu, cpu=a.cpu, memory=a.memory,
                                  timeout=int(a.hours * 3600), volumes={"/persist": vol})
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / f"{a.name}.id").write_text(sb.object_id)
    print("sandbox", a.name, sb.object_id)


def cmd_sh(a):
    p = _sb(a.name).exec("bash", "-c", a.command)
    for line in p.stdout:
        print(line, end="")
    err = p.stderr.read()
    if err:
        print(err, file=sys.stderr, end="")
    sys.exit(p.wait())


def cmd_run(a):
    """Start a command detached in /work/repo with the pipeline's environment: no MODAL_* variable, no PYTHONPATH of the host."""
    script = f"""mkdir -p /work/logs /persist/logs/{a.name}
cat > /work/logs/{a.log}.sh <<'EOS'
for v in $(env | grep '^MODAL_' | cut -d= -f1); do unset "$v"; done
unset PYTHONPATH
cd /work/repo
{a.command}
EOS
cd /work && (setsid nohup bash -c 'bash /work/logs/{a.log}.sh; echo "EXIT $?"' > /work/logs/{a.log}.log 2>&1 < /dev/null &)
echo started /work/logs/{a.log}.log"""
    p = _sb(a.name).exec("bash", "-c", script)
    print(p.stdout.read(), p.stderr.read())


def cmd_put(a):
    """A small local file into the running container (a volume mounted at start does not show later uploads)."""
    import base64
    data = Path(a.local).read_bytes()
    p = _sb(a.name).exec("bash", "-c", f"base64 -d > '{a.remote}'")
    p.stdin.write(base64.b64encode(data))
    p.stdin.write_eof()
    p.stdin.drain()
    rc = p.wait()
    print(f"{a.local} -> {a.name}:{a.remote} ({len(data)} bytes, exit {rc})")


def cmd_get(a):
    import base64
    p = _sb(a.name).exec("bash", "-c", f"base64 -w0 '{a.remote}'")
    data = base64.b64decode(p.stdout.read())
    p.wait()
    Path(a.local).write_bytes(data)
    print(f"{a.name}:{a.remote} -> {a.local} ({len(data)} bytes)")


def cmd_stop(a):
    _sb(a.name).terminate()
    print("terminated", a.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inputs")
    s = sub.add_parser("src"); s.add_argument("--base", default="")      # noqa: E702
    s = sub.add_parser("publish"); s.add_argument("name"); s.add_argument("zip")      # noqa: E702
    s = sub.add_parser("start"); s.add_argument("name"); s.add_argument("--gpu", default="A10G"); s.add_argument("--cpu", type=float, default=16)      # noqa: E702
    s.add_argument("--memory", type=int, default=65536); s.add_argument("--hours", type=float, default=24)      # noqa: E702
    s = sub.add_parser("sh"); s.add_argument("name"); s.add_argument("command")      # noqa: E702
    s = sub.add_parser("run"); s.add_argument("name"); s.add_argument("command"); s.add_argument("--log", default="run")      # noqa: E702
    s = sub.add_parser("put"); s.add_argument("name"); s.add_argument("local"); s.add_argument("remote")      # noqa: E702
    s = sub.add_parser("get"); s.add_argument("name"); s.add_argument("remote"); s.add_argument("local")      # noqa: E702
    s = sub.add_parser("stop"); s.add_argument("name")      # noqa: E702
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
