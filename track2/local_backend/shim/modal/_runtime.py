"""Runtime of the local stand-in for Modal (track2/local_backend): where volumes live, how container paths are realised,
how a function call is executed, and the record of what ran on which card.

Nothing here talks to a network service. A "remote" function call is one fresh Python process on this machine, in the virtual
environment built from the pins of the function's Modal image (_envs.py), with the image's files and the function's volumes
linked at the absolute paths the launcher names (/vol, /ext, /data, /hf, ...), exactly where a Modal container has them.

Environment variables (all optional):
  PNPL_LOCAL_STORE        folder for volumes, environments, call records (default <repository>/.cache/track2/local-backend)
  PNPL_LOCAL_MOUNT_ROOT   prefix of every container path (default "/": the launchers use absolute paths, so anything else is
                          for tests of the plumbing only)
  PNPL_LOCAL_ENVS         folder of the per-image virtual environments (default <store>/envs); "current" = run every function
                          in the interpreter that runs the client, without building anything (tests)
  PNPL_LOCAL_GPU_JOBS     GPU function calls in flight at once on this machine (default 1: sequential on one card; more
                          only where each call can have its own /tmp, see "the container's own /tmp" below)
  PNPL_LOCAL_GPUS         comma-separated CUDA device indices to spread the GPU jobs over (default: leave CUDA_VISIBLE_DEVICES alone)
  PNPL_LOCAL_CPU_JOBS     calls in flight at once of one CPU function (default: from the cores and memory of the machine and
                          what the function declares, at most 8)
  PNPL_LOCAL_EXCLUDE_NEWER  see _envs.py
"""

import fcntl
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import threading
import time
import uuid

SHIM = Path(__file__).resolve().parents[1]                  # .../track2/local_backend/shim
REPO = SHIM.parents[2]                                      # the repository root
BIN = SHIM.parent / "bin"


class LocalBackendError(RuntimeError):
    pass


class RemoteError(Exception):
    """A function call that failed in its worker process and whose exception could not be passed back as it was."""


def store():
    d = Path(os.environ.get("PNPL_LOCAL_STORE") or REPO / ".cache/track2/local-backend").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def mount_root():
    return os.environ.get("PNPL_LOCAL_MOUNT_ROOT") or "/"


def mpath(remote):
    """Container path -> path on this machine."""
    remote, root = str(remote), mount_root()
    if not remote.startswith("/"):
        raise LocalBackendError(f"container path {remote!r} is not absolute")
    return remote if root == "/" else os.path.join(root, remote.lstrip("/"))


def volume_dir(name):
    d = store() / "volumes" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


_NEED_ROOT = ("the local backend links volumes and image files at the absolute paths the launchers use and could not create "
              "{path} ({err}). Run it inside the image of docker/Dockerfile.track2-audit, or as root on the machine "
              "(docs/track2/audit/LOCAL_REPRODUCTION.md, 'Without Docker').")


def link(target, at):
    """Make the container path `at` a symbolic link to `target` (a volume folder or a local file / folder of an image).
    An existing link is re-pointed; an existing empty folder is replaced; anything else in the way stops the run."""
    target, at = str(target), Path(mpath(at))
    try:
        if at.is_symlink():
            if os.readlink(at) == target:
                return
        elif at.exists():
            if os.path.realpath(at) == os.path.realpath(target):
                return
            if at.is_dir() and not any(at.iterdir()):
                at.rmdir()
            else:
                raise LocalBackendError(f"{at} exists and is not a link made by the local backend; move it away, or run inside "
                                        "the image of docker/Dockerfile.track2-audit")
        at.parent.mkdir(parents=True, exist_ok=True)
        tmp = at.with_name(f".{at.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.lnk")
        os.symlink(target, tmp)
        os.replace(tmp, at)                                 # atomic: another worker linking the same path sees old or new
    except PermissionError as e:
        raise LocalBackendError(_NEED_ROOT.format(path=at, err=e)) from None


COPY_BELOW = 16 << 20      # bytes; see place()


def place(local, at):
    """A single file of an image at its container path. Small files (source code, tables) are copied, so that code which finds
    its folder through its own resolved path (`Path(__file__).resolve()`) sees the container path, as on Modal; large files
    (the window file) are linked."""
    if os.path.getsize(local) >= COPY_BELOW:
        return link(local, at)
    at = Path(mpath(at))
    try:
        with open(local, "rb") as f:
            data = f.read()
        if at.is_file() and not at.is_symlink() and at.read_bytes() == data:
            return
        if at.is_dir() and not at.is_symlink():
            raise LocalBackendError(f"{at} is a folder; the image puts the file {local} there")
        at.parent.mkdir(parents=True, exist_ok=True)
        tmp = at.with_name(f".{at.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.cp")
        with open(tmp, "wb") as f:
            f.write(data)
        shutil.copymode(local, tmp)
        os.replace(tmp, at)
    except PermissionError as e:
        raise LocalBackendError(_NEED_ROOT.format(path=at, err=e)) from None


def realise(image, volumes):
    """The files of an image and the volumes of a function, at their container paths."""
    for local, remote in (image.mounts if image is not None else []):
        if not os.path.exists(local):
            raise LocalBackendError(f"the image needs {local} (as {remote}), which is not there")
        (place if os.path.isfile(local) else link)(local, remote)
    for remote, vol in (volumes or {}).items():
        link(volume_dir(vol.name), remote)


# ---- the record of what ran --------------------------------------------------------------------------------------------------

def gpu_info():
    """Model, memory and driver of the cards nvidia-smi sees (the visible one first if CUDA_VISIBLE_DEVICES names one)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    cards = [dict(zip(("index", "name", "memory", "driver"), (c.strip() for c in line.split(",")))) for line in out.splitlines() if line.strip()]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis.isdigit():
        cards = [c for c in cards if c["index"] == vis] or cards
    return cards


def record(entry):
    """One JSON line per function call in <store>/provenance.jsonl: function, card, environment, seconds, peak memory."""
    with open(store() / "provenance.jsonl", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(entry) + "\n")


def assert_standin():
    """The pipeline must run without the Modal SDK: the module named `modal` in this process is this stand-in, no distribution
    called modal is installed in this interpreter, and no Modal credential is in reach."""
    import importlib.metadata as md
    import modal
    if not getattr(modal, "__pnpl_local_standin__", False):
        raise LocalBackendError(f"`import modal` resolved to {getattr(modal, '__file__', '?')}, not the local stand-in")
    if os.environ.get("PNPL_LOCAL_ALLOW_SDK") == "1":       # development machines that happen to have the SDK or a login
        return
    try:
        v = md.version("modal")
    except md.PackageNotFoundError:
        v = None
    if v is not None:
        raise LocalBackendError(f"the Modal SDK {v} is installed in {sys.executable}; the local backend refuses to run next to it "
                                "(PNPL_LOCAL_ALLOW_SDK=1 overrides)")
    cred = [k for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET") if os.environ.get(k)]
    if cred or os.path.exists(os.path.expanduser("~/.modal.toml")):
        raise LocalBackendError(f"Modal credentials are in reach ({cred or '~/.modal.toml'}); the local backend refuses to run with "
                                "them (PNPL_LOCAL_ALLOW_SDK=1 overrides)")


# ---- the container's own /tmp -------------------------------------------------------------------------------------------------
# On Modal every container has its own, empty /tmp, and the launchers use it (downloads, a copy of the corpus). Here:
#   private   where this process may create mount namespaces (root on a machine; `docker run --privileged`): every call runs
#             with its own empty folder mounted on /tmp, removed afterwards. Only then are several GPU jobs at once allowed.
#   shared    otherwise (an ordinary container): TMPDIR and every image variable that points below /tmp are moved to a
#             folder of the call, removed afterwards. /tmp paths written out in a function body are shared by the calls of
#             one `modal run`; the workers note the entries they create directly under /tmp (a Python audit hook), and when
#             the run ends those that did not exist when it started are removed. Nothing that was in /tmp before the run,
#             and nothing that holds the store, the repository, the interpreter, the working folder or the home folder, is
#             ever removed.

_PRIVATE = {}


def _protected():
    return [str(Path(p).resolve()) for p in (store(), REPO, sys.prefix, sys.base_prefix, os.getcwd(), os.path.expanduser("~")) if p]


def private_tmp():
    if "ok" not in _PRIVATE:
        under_tmp = any((p + "/").startswith("/tmp/") for p in _protected())
        ok = False
        if mount_root() == "/" and not under_tmp and os.environ.get("PNPL_LOCAL_PRIVATE_TMP") != "0":
            try:
                ok = subprocess.run(["unshare", "--mount", "--propagation", "private", "true"], capture_output=True, timeout=20).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
        _PRIVATE["ok"] = ok
    return _PRIVATE["ok"]


def tmp_manifest():
    d = store() / "calls"
    d.mkdir(exist_ok=True)
    return d / f"tmp-{os.environ.get('PNPL_LOCAL_RUN') or 'norun'}.txt"


def snapshot_tmp():
    """Start of a run in shared mode: what is in /tmp now is never removed by clean_shared_tmp."""
    if private_tmp():
        return
    before = tmp_manifest().with_suffix(".before")
    if not before.exists():
        before.write_text("\n".join(sorted(os.listdir("/tmp"))) + "\n")


def clean_shared_tmp():
    """End of a run in shared mode: remove what its workers created directly under /tmp (see above for what is spared)."""
    m = tmp_manifest()
    before = m.with_suffix(".before")
    if m.exists() and before.exists():
        keep, guard = set(before.read_text().split("\n")), _protected()
        for name in sorted(set(m.read_text().split("\n"))):
            p = f"/tmp/{name}"
            if not name or "/" in name or name in (".", "..") or name in keep or not os.path.lexists(p):
                continue
            if any((g + "/").startswith(p + "/") for g in guard):
                continue
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                os.unlink(p)
    m.unlink(missing_ok=True)
    before.unlink(missing_ok=True)


# ---- slots -------------------------------------------------------------------------------------------------------------------

def gpu_jobs():
    """GPU calls at once. More than one only where every call has its own /tmp (private_tmp); see there."""
    n = max(1, int(os.environ.get("PNPL_LOCAL_GPU_JOBS") or 1))
    if n > 1 and not private_tmp() and os.environ.get("PNPL_LOCAL_SHARED_TMP_OK") != "1":
        if not _PRIVATE.get("warned"):
            _PRIVATE["warned"] = True
            print(f"[local] PNPL_LOCAL_GPU_JOBS={n} needs a private /tmp per call, which this container cannot give (no right to "
                  "create mount namespaces): GPU jobs run one at a time", flush=True)
        return 1
    return n


def cpu_jobs(fn):
    """Calls in flight of one CPU function: bounded by the cores and the memory it declares (Modal's `cpu=`, `memory=` in MiB)."""
    if os.environ.get("PNPL_LOCAL_CPU_JOBS"):
        return max(1, int(os.environ["PNPL_LOCAL_CPU_JOBS"]))
    n = max(1, int((os.cpu_count() or 1) // max(1.0, float(fn.options.get("cpu") or 1))))
    mem = fn.options.get("memory")
    if mem:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 20
            n = min(n, max(1, int(total // float(mem[0] if isinstance(mem, (tuple, list)) else mem))))
        except (ValueError, OSError):
            pass
    return min(n, 8)


class GpuSlot:
    """One of PNPL_LOCAL_GPU_JOBS slots, held by the process that trains (a file lock under <store>/locks, so it also holds
    between separate client processes, e.g. the deep stage's four launches, and is released if the process dies)."""

    def __enter__(self):
        d = store() / "locks"
        d.mkdir(exist_ok=True)
        n = gpu_jobs()
        while True:
            for i in range(n):
                f = open(d / f"gpu-{i}.lock", "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    f.close()
                    continue
                self.f, self.i = f, i
                gpus = [g for g in (os.environ.get("PNPL_LOCAL_GPUS") or "").split(",") if g.strip()]
                if gpus:
                    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[i % len(gpus)].strip()
                return self
            time.sleep(1.0)

    def __exit__(self, *exc):
        self.f.close()


# ---- executing one call ------------------------------------------------------------------------------------------------------

ENTRY = {}      # file: the launcher this client process was started on; set by the CLI, the worker, or lazily from __main__


def entry_file():
    if not ENTRY.get("file"):
        ENTRY["file"] = os.environ.get("PNPL_LOCAL_ENTRY") or getattr(sys.modules.get("__main__"), "__file__", None)
        if not ENTRY["file"]:
            raise LocalBackendError("no launcher file: start through `modal run <file>` of track2/local_backend/bin")
    return str(Path(ENTRY["file"]).resolve())


def load_entry(path):
    """Import a launcher file the way `modal run <file>` does: as a module named after the file."""
    import importlib.util
    path = Path(path).resolve()
    ENTRY["file"] = str(path)
    os.environ["PNPL_LOCAL_ENTRY"] = str(path)
    name = path.stem
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) == str(path):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def raise_from(out):
    """Raise what a failed call left: the exception itself if this process can rebuild it, else its text."""
    err = None
    if out.get("error_pkl"):
        try:
            err = pickle.loads(out["error_pkl"])
        except Exception:      # noqa: BLE001 - e.g. an exception class of a package this interpreter does not have
            err = None
    if isinstance(err, Exception):
        raise err
    raise RemoteError(out["text"])


def child_env(image, python=None):
    """Environment of a worker: this stand-in first on PYTHONPATH (and on PATH as `modal`), the worker's interpreter as the
    `python` of PATH (as in the image), the repository if the image ships its Python source, the variables of the image."""
    env = dict(os.environ)
    paths = [str(SHIM)]
    if image is None or image.python_sources:
        paths.append(str(REPO))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    front = [str(BIN)] + ([str(Path(python).parent)] if python else [])
    env["PATH"] = os.pathsep.join(front + [p for p in env.get("PATH", "").split(os.pathsep) if p not in front])
    env["PNPL_LOCAL_STORE"] = str(store())
    env["PNPL_LOCAL_ENTRY"] = entry_file()
    env["PYTHONUNBUFFERED"] = "1"
    if image is not None:
        env.update({k: str(v) for k, v in image.env_vars.items()})
    return env


def execute(fn, args, kwargs, call_id):
    """Run one call of `fn` in a fresh process (retried as the function's `retries=` says). Returns the value or raises."""
    from . import _envs
    calls = store() / "calls"
    calls.mkdir(exist_ok=True)
    src, dst = calls / f"{call_id}.in.pkl", calls / f"{call_id}.out.pkl"
    image = fn.image
    with open(src, "wb") as f:
        pickle.dump(dict(key=fn.key, args=args, kwargs=kwargs, options=fn.overrides, call_id=call_id), f)
    python = _envs.python_for(image)
    retries = fn.options.get("retries") or 0
    retries = int(getattr(retries, "max_retries", retries))
    out = None
    tmp = store() / "tmp" / call_id
    cmd, env = [str(python), "-m", "modal._worker", str(src), str(dst)], child_env(image, python)
    if private_tmp():
        cmd = ["unshare", "--mount", "--propagation", "private", "sh", "-c", 'mount --bind "$0" /tmp && exec "$@"', str(tmp)] + cmd
    else:
        env["TMPDIR"] = str(tmp)
        env["PNPL_LOCAL_TMP_MANIFEST"] = str(tmp_manifest())
        for k, v in (image.env_vars.items() if image is not None else []):
            if str(v).startswith("/tmp/"):
                env[k] = str(tmp / str(v)[5:])
    moved = [env[k] for k, v in (image.env_vars.items() if image is not None and not private_tmp() else []) if str(v).startswith("/tmp/")]
    for attempt in range(retries + 1):
        dst.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for d in moved:      # a launcher that makes the folder does so under its /tmp name; the moved one has to exist too
            os.makedirs(d, exist_ok=True)
        try:
            rc = subprocess.run(cmd, env=env, cwd=str(REPO)).returncode
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if dst.exists():
            with open(dst, "rb") as f:
                out = pickle.load(f)
        else:
            out = dict(ok=False, error_pkl=None, text=f"the worker process of {fn.name} ended with exit code {rc} and no result "
                                                     "(killed, e.g. out of memory?)")
        if out["ok"]:
            break
        if attempt < retries:
            print(f"[local] {fn.name}: attempt {attempt + 1} failed, trying again (retries={retries})", flush=True)
    src.unlink(missing_ok=True)
    if out["ok"]:
        return out["value"]
    with open(store() / "failures.jsonl", "a") as f:
        f.write(json.dumps(dict(run=os.environ.get("PNPL_LOCAL_RUN", ""), function=fn.name, call=call_id, error=out["text"][-2000:])) + "\n")
    raise_from(out)


_POOLS, _POOL_LOCK, _CALLS, _TAKEN = {}, threading.Lock(), [], set()


def taken(fut):
    """The caller asked for this call's result (and so saw its exception): drain() no longer counts it."""
    _TAKEN.add(id(fut))
    return fut


def submit(fn, args, kwargs):
    """Queue a call; at most gpu_jobs() / cpu_jobs(fn) of a pool run at once. -> (call id, future)"""
    from concurrent.futures import ThreadPoolExecutor
    name = "gpu" if fn.gpu else f"cpu:{fn.key[1]}"
    with _POOL_LOCK:
        if name not in _POOLS:
            _POOLS[name] = ThreadPoolExecutor(gpu_jobs() if fn.gpu else cpu_jobs(fn), thread_name_prefix=f"pnpl-{name}")
    call_id = f"fc-local-{uuid.uuid4().hex[:16]}"
    fut = _POOLS[name].submit(execute, fn, args, kwargs, call_id)
    _CALLS.append(fut)
    return call_id, fut


def drain():
    """Wait for every call this process started (a launcher that spawns and returns leaves its work running on Modal; here
    the process stays until it is done). Returns the number of failed calls whose result nobody asked for."""
    bad, seen = 0, 0
    while seen < len(_CALLS):
        fut = _CALLS[seen]
        seen += 1
        try:
            fut.result()
        except BaseException:      # noqa: BLE001 - counted unless the launcher itself has looked at the result
            bad += id(fut) not in _TAKEN
    return bad
