"""`modal` command line of the local stand-in (track2/local_backend/bin/modal): the commands track2/reproduce.py issues.

  modal run [--detach] <file.py>[::<entrypoint>] [--name value ...]   import the launcher and call its local entrypoint;
                                                                      arguments as Modal derives them from the signature
  modal volume get [--force] <volume> <remote> [<local>]              copy out of <store>/volumes/<volume>
  modal volume put [--force] <volume> <local> [<remote>]
  modal volume ls <volume> [<path>]      modal volume rm [-r] <volume> <path>      modal volume create <name>      modal volume list
  modal app list [--json]                always empty: nothing keeps running after a command returns
  modal local-envs [--freeze] <file.py> ...   build (and with --freeze, write the lock files of) the environments of the launchers
  modal local-info                       store, environments, cards, as JSON

`run` returns when every function call it started has ended, with or without --detach. With --detach (the launchers that
hand the work to a cloud-side orchestrator and poll a volume) the exit status is 1 if any function call failed, so that the
calling stage stops instead of waiting for files that will not come.
"""

import argparse
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import time

from . import _api, _envs
from . import _runtime as rt


def _entry_args(fn, argv):
    """Modal's rule for a local entrypoint: every parameter is an option --<name with dashes>, typed by its annotation;
    booleans are --flag / --no-flag."""
    ap = argparse.ArgumentParser(prog=f"modal run ...::{fn.__name__}", description=fn.__doc__)
    for name, p in inspect.signature(fn).parameters.items():
        opt = "--" + name.replace("_", "-")
        ann = p.annotation if p.annotation is not inspect.Parameter.empty else (type(p.default) if p.default not in (inspect.Parameter.empty, None) else str)
        ann = {"str": str, "int": int, "float": float, "bool": bool}.get(ann, ann) if isinstance(ann, str) else ann
        req = p.default is inspect.Parameter.empty
        if ann is bool:
            ap.add_argument(opt, dest=name, action=argparse.BooleanOptionalAction, required=req, default=None if req else p.default)
        else:
            ap.add_argument(opt, dest=name, type=ann if ann in (str, int, float) else str, required=req, default=None if req else p.default)
    return vars(ap.parse_args(argv))


def cmd_run(argv):
    detach = False
    while argv and argv[0].startswith("-"):
        flag = argv.pop(0)
        if flag in ("--detach", "-d"):
            detach = True
        elif flag in ("--env", "-e", "--name", "-n"):
            argv.pop(0)
        elif flag not in ("-q", "--quiet", "-i", "--interactive", "--write-result"):
            raise SystemExit(f"modal run (local stand-in): unknown option {flag}")
    if not argv:
        raise SystemExit("modal run (local stand-in): no launcher file")
    ref, argv = argv[0], argv[1:]
    file, _, name = ref.partition("::")
    if not file.endswith(".py"):
        raise SystemExit(f"modal run (local stand-in): {file!r} is not a .py file (module references are not supported)")
    top = "PNPL_LOCAL_RUN" not in os.environ      # a launcher's entrypoint may call `modal volume put` etc.; a nested `run` joins its parent
    os.environ.setdefault("PNPL_LOCAL_RUN", f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{os.getpid()}")
    rt.assert_standin()
    sys.path.insert(0, os.getcwd())
    mod = rt.load_entry(file)
    path = str(Path(file).resolve())
    eps = {n: f for (f_, n), f in _api.ENTRYPOINTS.items() if f_ == path}
    if not eps:      # entrypoints the launcher took from another module of the repository
        eps = {n: f for (_, n), f in _api.ENTRYPOINTS.items() if getattr(mod, n, None) is f}
    if name:
        if name in eps:
            fn = eps[name]
        elif isinstance(getattr(mod, name, None), _api.Function):      # modal run file.py::function runs it as a remote call
            target = getattr(mod, name)
            fn = lambda **kw: print(target.remote(**kw))      # noqa: E731
            fn.__name__, fn.__doc__, fn.__signature__ = name, target.__doc__, inspect.signature(target.raw)
        else:
            raise SystemExit(f"modal run (local stand-in): {file} has no local entrypoint or function {name!r} (has: {sorted(eps)})")
    elif len(eps) == 1:
        fn = next(iter(eps.values()))
    else:
        raise SystemExit(f"modal run (local stand-in): {file} has {len(eps)} local entrypoints, name one with ::<name> ({sorted(eps)})")
    kwargs = _entry_args(fn, argv)
    cards = rt.gpu_info()
    print(f"[local] modal run {ref} on this machine (stand-in for Modal; store {rt.store()}; "
          f"GPU {cards[0]['name'] + ' ' + cards[0]['memory'] if cards else 'none visible'}; GPU jobs at once {rt.gpu_jobs()}; "
          f"/tmp per call: {'private' if rt.private_tmp() else 'shared'})", flush=True)
    run_id, n0 = os.environ["PNPL_LOCAL_RUN"], _failures(os.environ["PNPL_LOCAL_RUN"])
    if top:
        rt.snapshot_tmp()
    try:
        fn(**kwargs)
    finally:
        left = rt.drain()
        if top:
            rt.clean_shared_tmp()
    failed = _failures(run_id) - n0
    if left or (detach and failed):
        print(f"[local] {max(left, failed)} function call(s) of this run failed (see above and {rt.store() / 'failures.jsonl'})", file=sys.stderr, flush=True)
        return 1
    return 0


def _failures(run_id):
    p = rt.store() / "failures.jsonl"
    if not p.exists():
        return 0
    return sum(1 for line in p.read_text().splitlines() if line.strip() and json.loads(line).get("run") == run_id)


def _copy(src, dst, force):
    dst = Path(dst)
    if dst.exists() and not force:
        raise SystemExit(f"{dst} exists (use --force)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def cmd_volume(argv):
    ap = argparse.ArgumentParser(prog="modal volume")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get"); g.add_argument("--force", action="store_true"); g.add_argument("volume"); g.add_argument("remote"); g.add_argument("local", nargs="?", default=".")      # noqa: E702
    p = sub.add_parser("put"); p.add_argument("--force", "-f", action="store_true"); p.add_argument("volume"); p.add_argument("local"); p.add_argument("remote", nargs="?", default="/")      # noqa: E702
    ls = sub.add_parser("ls"); ls.add_argument("--json", action="store_true"); ls.add_argument("volume"); ls.add_argument("path", nargs="?", default="/")      # noqa: E702
    r = sub.add_parser("rm"); r.add_argument("-r", "--recursive", action="store_true"); r.add_argument("volume"); r.add_argument("path")      # noqa: E702
    c = sub.add_parser("create"); c.add_argument("volume"); c.add_argument("--version", default=None)      # noqa: E702
    li = sub.add_parser("list"); li.add_argument("--json", action="store_true")      # noqa: E702
    for sp in (g, p, ls, r, c, li):
        sp.add_argument("--env", "-e", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        names = sorted(d.name for d in (rt.store() / "volumes").glob("*") if d.is_dir())
        print(json.dumps([dict(name=n) for n in names]) if a.json else "\n".join(names))
        return 0
    base = rt.volume_dir(a.volume)
    if a.cmd == "create":
        return 0
    if a.cmd == "get":
        src = base / a.remote.lstrip("/")
        if not src.exists():
            print(f"modal volume get (local stand-in): {a.remote} not on the volume {a.volume}", file=sys.stderr)
            return 1
        local = Path(a.local)
        if src.is_file():      # as the Modal client: into an existing folder under its own name, else to the path given
            _copy(src, local / src.name if local.is_dir() else local, a.force)
            return 0
        start = base / str(PurePosixPath("/" + a.remote.strip("/")).parent).lstrip("/")      # paths relative to the parent of <remote>
        local.mkdir(parents=True, exist_ok=True)
        for f in sorted(x for x in src.rglob("*") if x.is_file()):
            _copy(f, local / f.relative_to(start), a.force)
        return 0
    if a.cmd == "put":
        src = Path(a.local)
        if not src.exists():
            print(f"modal volume put (local stand-in): {src} does not exist", file=sys.stderr)
            return 1
        remote = a.remote
        if src.is_file():
            dst = base / remote.lstrip("/")
            _copy(src, dst / src.name if remote.endswith("/") or dst.is_dir() else dst, a.force)
        else:
            for f in sorted(x for x in src.rglob("*") if x.is_file()):
                _copy(f, base / remote.lstrip("/") / f.relative_to(src), a.force)
        return 0
    if a.cmd == "ls":
        top = base / a.path.lstrip("/")
        if not top.exists():
            print(f"modal volume ls (local stand-in): {a.path} not on the volume {a.volume}", file=sys.stderr)
            return 1
        items = [top] if top.is_file() else sorted(top.iterdir())
        rel = [str(x.relative_to(base)) for x in items]
        print(json.dumps([dict(Filename=x) for x in rel]) if a.json else "\n".join(rel))
        return 0
    if a.cmd == "rm":
        top = base / a.path.lstrip("/")
        if not top.exists():
            print(f"modal volume rm (local stand-in): {a.path} not on the volume {a.volume}", file=sys.stderr)
            return 1
        if top.is_dir():
            if not a.recursive:
                print(f"modal volume rm (local stand-in): {a.path} is a folder (use -r)", file=sys.stderr)
                return 1
            shutil.rmtree(top)
        else:
            top.unlink()
        return 0
    return 2


def cmd_envs(argv):
    """Build the environment of every function of the given launchers; --freeze writes track2/local_backend/locks/<key>.txt."""
    freeze = "--freeze" in argv
    files = [a for a in argv if not a.startswith("-")]
    sys.path.insert(0, os.getcwd())
    done = {}
    for f in files:
        _api.REGISTRY.clear()
        rt.load_entry(f)
        for fn in list(_api.REGISTRY.values()):
            if fn.image is None:
                continue
            k = _envs.key(fn.image.spec())
            if k not in done:
                done[k] = dict(python=str(_envs.python_for(fn.image)), spec=fn.image.spec(), functions=[])
                if freeze and _envs.root() is not None:
                    _envs.LOCKS.mkdir(exist_ok=True)
                    (_envs.LOCKS / f"{k}.txt").write_text(_envs.freeze(done[k]["python"]))
            done[k]["functions"].append(f"{os.path.relpath(fn.key[0], rt.REPO)}::{fn.name}")
    print(json.dumps(done, indent=1))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "--version":
        import modal
        print(f"modal client version: {modal.__version__} (local stand-in, track2/local_backend; not the Modal SDK)")
        return 0
    if cmd == "run":
        return cmd_run(rest)
    if cmd == "volume":
        return cmd_volume(rest)
    if cmd == "app":
        if rest[:1] == ["list"]:
            print("[]" if "--json" in rest else "(no apps: the local stand-in keeps nothing running)")
        return 0
    if cmd == "local-envs":
        return cmd_envs(rest)
    if cmd == "local-info":
        print(json.dumps(dict(store=str(rt.store()), envs=str(_envs.root() or "current interpreter"), mount_root=rt.mount_root(),
                              gpus=rt.gpu_info(), gpu_jobs=rt.gpu_jobs(), private_tmp=rt.private_tmp(), python=sys.version.split()[0]), indent=1))
        return 0
    if cmd in ("setup", "token", "deploy", "serve", "shell", "environment", "secret", "profile"):
        raise SystemExit(f"modal {cmd}: not available in the local stand-in (track2/local_backend); nothing here needs a Modal account")
    raise SystemExit(f"modal {cmd}: unknown command of the local stand-in (track2/local_backend)")


if __name__ == "__main__":
    sys.exit(main())
