"""Route A rehearsal from the audit archive (25 November 2026): a rented GPU container that knows nothing of Modal or GitHub.

Adapted from scripts/track2_local_rental.py. It builds docker/Dockerfile.track2-audit of the UNPACKED ARCHIVE as it is
(build context: the two lock files and track2/, as its .dockerignore says), starts a container from that image with one
A10G (a Modal Sandbox, used as a plain GPU rental: no Modal client in the image, no Modal credentials and no GitHub token in
the container), and mounts the volume pnpl-track2-exp2 at /persist, where the archive is (/persist/archive) and where logs
and results are copied (/persist/logs-a, /persist/out-a). Run with an interpreter that has the Modal client.

  python exp2a.py start <unpacked archive, for the image's build context> [--cpu 8 --memory 32768] [--rb <volumes of the route B rehearsal>]
  python exp2a.py sh '<shell command>'            # waits, prints
  python exp2a.py run '<shell command>' [--log run]   # detached in the unpacked archive, MODAL_* variables removed
  python exp2a.py stop
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import modal

STATE = Path(os.environ.get("EXP2_STATE") or (Path(__import__("tempfile").gettempdir()) / "pnpl-track2-exp2"))
APP, VOL, TOP = "pnpl-track2-exp2a", "pnpl-track2-exp2", "pnpl-track2-audit-1060839"


def image(root):
    root = Path(root)
    ctx = STATE / ("ctx-" + os.environ.get("EXP2_TAG", "a"))
    shutil.rmtree(ctx, ignore_errors=True)
    (ctx / "docker").mkdir(parents=True)
    for f in ("requirements-lock.txt", "requirements-official2-lock.txt"):
        shutil.copy(root / f, ctx / f)
    shutil.copy(root / "docker/Dockerfile.track2-audit", ctx / "docker/Dockerfile.track2-audit")
    shutil.copytree(root / "track2", ctx / "track2", ignore=shutil.ignore_patterns("__pycache__"))
    return modal.Image.from_dockerfile(str(ctx / "docker/Dockerfile.track2-audit"), context_dir=str(ctx))


def _sb():
    return modal.Sandbox.from_id((STATE / (os.environ.get("EXP2_TAG", "a") + ".id")).read_text().strip())


def cmd_start(a):
    app = modal.App.lookup(APP, create_if_missing=True)
    vol = modal.Volume.from_name(VOL, create_if_missing=True)
    with modal.enable_output():
        vols = {"/persist": vol}
        for v in [x for x in a.rb.split(",") if x]:      # outputs of the route B rehearsal (environment pnpl-track2-exp2), to seed a plumbing run
            vols[f"/rb/{v}"] = modal.Volume.from_name(v, environment_name="pnpl-track2-exp2")
        sb = modal.Sandbox.create("sleep", "infinity", image=image(a.unpacked), app=app, gpu="A10G", cpu=a.cpu, memory=a.memory,
                                  timeout=int(a.hours * 3600), volumes=vols)
    (STATE / (os.environ.get("EXP2_TAG", "a") + ".id")).write_text(sb.object_id)
    print("sandbox", sb.object_id)


def cmd_sh(a):
    p = _sb().exec("bash", "-c", a.command)
    for line in p.stdout:
        print(line, end="")
    err = p.stderr.read()
    if err:
        print(err, file=sys.stderr, end="")
    sys.exit(p.wait())


def cmd_run(a):
    script = f"""mkdir -p /work/logs
cat > /work/logs/{a.log}.sh <<'EOS'
for v in $(env | grep '^MODAL_' | cut -d= -f1); do unset "$v"; done
unset PYTHONPATH
cd /work/{TOP}
{a.command}
EOS
cd /work && (setsid nohup bash -c 'bash /work/logs/{a.log}.sh; echo "EXIT $?"' > /work/logs/{a.log}.log 2>&1 < /dev/null &)
echo started /work/logs/{a.log}.log"""
    p = _sb().exec("bash", "-c", script)
    print(p.stdout.read(), p.stderr.read())


def cmd_script(a):
    """Start a local script file detached in the container (bash), logging to /work/logs/<log>.log."""
    import base64
    data = base64.b64encode(Path(a.file).read_bytes()).decode()
    p = _sb().exec("bash", "-c", f"mkdir -p /work/logs && echo {data} | base64 -d > /work/logs/{a.log}.sh && cd /work && "
                   f"(setsid nohup bash /work/logs/{a.log}.sh > /work/logs/{a.log}.log 2>&1 < /dev/null &) ; echo started /work/logs/{a.log}.log")
    print(p.stdout.read(), p.stderr.read())


def cmd_stop(a):
    _sb().terminate()
    print("terminated")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("unpacked"); s.add_argument("--cpu", type=float, default=16)      # noqa: E702
    s.add_argument("--memory", type=int, default=65536); s.add_argument("--hours", type=float, default=24)      # noqa: E702
    s.add_argument("--rb", default="")
    s = sub.add_parser("sh"); s.add_argument("command")      # noqa: E702
    s = sub.add_parser("run"); s.add_argument("command"); s.add_argument("--log", default="run")      # noqa: E702
    s = sub.add_parser("script"); s.add_argument("file"); s.add_argument("--log", default="inner")      # noqa: E702
    sub.add_parser("stop")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
