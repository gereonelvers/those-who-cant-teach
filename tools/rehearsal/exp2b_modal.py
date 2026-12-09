"""Route B rehearsal from the audit archive (25 November 2026): the auditor's machine, in the cloud.

Adapted from the team's driver of the rehearsals of 21 November (track2/audit10_modal.py of the source repository). The
team's shared machine is too small for the pipeline's CPU parts (the night views peak at 6 GB), so the machine an auditor
would sit at is a Modal CPU container (app pnpl-track2-exp2b, environment main). It holds nothing of the team except the
archive pnpl-track2-audit-1060839.zip, read from the volume pnpl-track2-exp2 (/state/archive). It has NO GitHub token.
The pipeline's own Modal jobs are launched from inside it with the Modal client that scripts/bootstrap.sh installs, in a
Modal environment that was empty when the run started (pnpl-track2-exp2).

The container is a remote shell: it takes shell commands from the queue pnpl-track2-exp2b-cmd, runs each in the unpacked
archive with the audit environment (below) and keeps its log on the volume (/state/logs-b/<id>.log, UTC time per line).

  audit environment of a command: HOME=/root, PATH=/root/.local/bin + the system folders (not .venv/bin; no `modal` on
  PATH), MODAL_ENVIRONMENT=pnpl-track2-exp2, OMP_NUM_THREADS=8. The Modal login is the documented one
  (`.venv-modal/bin/modal token set`), from the workspace token handed in as EXP2_MT_ID / EXP2_MT_SECRET (never printed).

  modal run --detach exp2b_modal.py::up
  python exp2b_ctl.py run <id> '<shell>' | status [<id>] | wait <id> [s] | kill <id> | stop
"""
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

ENV = "pnpl-track2-exp2"
WORK = "/work/pnpl-track2-audit-1060839"
LOGS = "/work/logs"


def _token():
    """The active profile of ~/.modal.toml (read at launch; never printed)."""
    import tomllib
    p = Path.home() / ".modal.toml"
    if not p.exists():
        return {}
    for prof in tomllib.load(open(p, "rb")).values():
        if prof.get("active"):
            return {"EXP2_MT_ID": prof["token_id"], "EXP2_MT_SECRET": prof["token_secret"]}
    return {}


image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git", "curl", "ca-certificates", "rsync", "unzip", "procps")
         .pip_install("uv==0.13.8"))
app = modal.App("pnpl-track2-exp2b", image=image)
state = modal.Volume.from_name("pnpl-track2-exp2", create_if_missing=True)
queue = modal.Queue.from_name("pnpl-track2-exp2b-cmd", create_if_missing=True)
board = modal.Dict.from_name("pnpl-track2-exp2b-status", create_if_missing=True)


def audit_env():
    return {"HOME": "/root", "PATH": "/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8", "MODAL_ENVIRONMENT": ENV, "EXP2_MT_ID": os.environ["EXP2_MT_ID"],
            "EXP2_MT_SECRET": os.environ["EXP2_MT_SECRET"], "OMP_NUM_THREADS": "8"}


def _run(cid, sh, st):
    log = f"{LOGS}/{cid}.log"
    cwd = WORK if os.path.isdir(WORK) else "/work"
    st.update(state="running", start=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sh=sh)
    with open(log, "a") as f:
        f.write(f"{st['start']} $ {sh}\n")
        f.flush()
        p = subprocess.Popen(["bash", "-c", sh], cwd=cwd, env=audit_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", bufsize=1)
        st["pid"] = p.pid
        for line in p.stdout:
            f.write(time.strftime("%H:%M:%S ", time.gmtime()) + line)
            f.flush()
        rc = p.wait()
        st.update(state="done", rc=rc, end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        f.write(f"{st['end']} exit {rc}\n")


def _tail(path, n=25):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 6000))
            return f.read().decode(errors="replace").splitlines()[-n:]
    except OSError:
        return []


@app.function(cpu=8, memory=32768, timeout=20 * 3600, nonpreemptible=True,
              volumes={"/state": state}, secrets=[modal.Secret.from_dict(_token())])
def machine():
    os.makedirs(LOGS, exist_ok=True)
    jobs, last_sync = {}, 0.0

    def sync():
        os.makedirs("/state/logs-b", exist_ok=True)
        subprocess.run(["rsync", "-a", LOGS + "/", "/state/logs-b/"])
        board["status"] = {c: dict({k: v for k, v in s.items() if k != "thread"}, tail=_tail(f"{LOGS}/{c}.log")) for c, s in jobs.items()}
        board["alive"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            state.commit()
        except Exception as e:
            print("commit failed", repr(e)[:200], flush=True)

    while True:
        try:
            msg = queue.get(timeout=20)
        except Exception:
            msg = None
        if msg:
            cid, sh = msg["id"], msg["sh"]
            print(time.strftime("%H:%M:%S"), "command", cid, flush=True)
            if cid == "__stop__":
                while any(s.get("state") == "running" for s in jobs.values()):
                    time.sleep(5)
                sync()
                return {c: s.get("rc") for c, s in jobs.items()}
            if cid == "__kill__":
                pid = jobs.get(sh, {}).get("pid")
                if pid:
                    subprocess.run(["pkill", "-TERM", "-P", str(pid)])
                    subprocess.run(["kill", "-TERM", str(pid)])
                continue
            st = jobs.setdefault(cid, {})
            if st.get("state") == "running":
                continue
            t = threading.Thread(target=_run, args=(cid, sh, st), daemon=True)
            st["thread"] = t
            t.start()
        if time.time() - last_sync > 45 or msg:
            sync()
            last_sync = time.time()


@app.local_entrypoint()
def up():
    call = machine.spawn()
    print("machine call", call.object_id, flush=True)
