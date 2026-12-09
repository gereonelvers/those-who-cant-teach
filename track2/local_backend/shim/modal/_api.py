"""The objects of the Modal client the launchers touch (local stand-in; see __init__.py)."""

import contextlib
import copy
import os
from pathlib import Path
import pickle
import shutil
import sys

from . import _runtime as rt

REGISTRY = {}       # (file of the defining module, qualified name) -> Function
ENTRYPOINTS = {}    # (file of the defining module, name) -> plain function


def _module_file(raw):
    mod = sys.modules.get(raw.__module__)
    f = getattr(mod, "__file__", None) or raw.__code__.co_filename
    return str(Path(f).resolve())


# ---- images ------------------------------------------------------------------------------------------------------------------

class Image:
    """What a Modal image says about the environment: Python version and pip pins (-> the virtual environment of _envs.py),
    files to have at container paths, environment variables. Everything else (apt packages, shell commands) is recorded only."""

    def __init__(self):
        self.python_version = None
        self.pip, self.pip_args = [], []
        self.mounts, self.env_vars, self.python_sources, self.ignored = [], {}, [], []
        self.base = "debian_slim"

    def _with(self, **changes):
        new = copy.copy(self)
        for k in ("pip", "pip_args", "mounts", "python_sources", "ignored"):
            setattr(new, k, list(getattr(self, k)))
        new.env_vars = dict(self.env_vars)
        for k, v in changes.items():
            if isinstance(getattr(new, k), list):
                getattr(new, k).extend(v)
            elif isinstance(getattr(new, k), dict):
                getattr(new, k).update(v)
            else:
                setattr(new, k, v)
        return new

    @classmethod
    def debian_slim(cls, python_version=None, **kw):
        return cls()._with(python_version=python_version)

    @classmethod
    def micromamba(cls, python_version=None, **kw):
        return cls()._with(python_version=python_version, base="micromamba")

    @classmethod
    def from_registry(cls, tag, add_python=None, **kw):
        return cls()._with(python_version=add_python, base=f"registry:{tag}", ignored=[f"from_registry({tag})"])

    @classmethod
    def from_dockerfile(cls, path, add_python=None, **kw):
        return cls()._with(python_version=add_python, base=f"dockerfile:{path}", ignored=[f"from_dockerfile({path})"])

    @staticmethod
    def _flat(pkgs):
        out = []
        for p in pkgs:
            out.extend(p if isinstance(p, (list, tuple)) else [p])
        return [str(p) for p in out]

    def pip_install(self, *packages, index_url=None, extra_index_url=None, find_links=None, pre=False, extra_options="", **kw):
        args = []
        if index_url:
            args += ["--index-url", index_url]
        if extra_index_url:
            args += ["--extra-index-url", extra_index_url]
        if find_links:
            args += ["--find-links", find_links]
        if pre:
            args += ["--prerelease", "allow"]
        return self._with(pip=self._flat(packages), pip_args=args, ignored=[f"extra_options={extra_options}"] if extra_options else [])

    uv_pip_install = pip_install

    def pip_install_from_requirements(self, requirements_txt, **kw):
        lines = [ln.strip() for ln in Path(requirements_txt).read_text().splitlines()]
        return self.pip_install(*[ln for ln in lines if ln and not ln.startswith("#")], **kw)

    def env(self, vars):        # noqa: A002 - Modal's name
        return self._with(env_vars={k: str(v) for k, v in vars.items()})

    def add_local_file(self, local_path, remote_path, **kw):
        return self._with(mounts=[(str(Path(local_path).expanduser().absolute()), str(remote_path))])

    def add_local_dir(self, local_path, remote_path, **kw):
        return self._with(mounts=[(str(Path(local_path).expanduser().absolute()), str(remote_path))])

    copy_local_file = add_local_file
    copy_local_dir = add_local_dir

    def add_local_python_source(self, *modules, **kw):
        return self._with(python_sources=list(modules))

    def _ignore(what):      # noqa: N805 - builds a method
        def method(self, *a, **kw):
            return self._with(ignored=[f"{what}{a!r}"[:200]])
        method.__name__ = what
        return method

    apt_install = _ignore("apt_install")
    run_commands = _ignore("run_commands")
    run_function = _ignore("run_function")
    dockerfile_commands = _ignore("dockerfile_commands")
    workdir = _ignore("workdir")
    entrypoint = _ignore("entrypoint")
    shell = _ignore("shell")
    cmd = _ignore("cmd")
    pip_install_private_repos = _ignore("pip_install_private_repos")
    del _ignore

    @contextlib.contextmanager
    def imports(self):
        """As on Modal: imports that only the image has may fail in the client."""
        try:
            yield
        except ImportError:
            pass

    def spec(self):
        """What decides the virtual environment (see _envs.py)."""
        return dict(python=self.python_version or f"{sys.version_info[0]}.{sys.version_info[1]}", pip=sorted(set(self.pip)),
                    pip_args=list(self.pip_args))


class Mount:
    """Pre-1.0 way of shipping local files; accepted and ignored (the repository is on the machine)."""

    def __init__(self, *a, **kw):
        pass

    from_local_dir = from_local_file = from_local_python_packages = classmethod(lambda cls, *a, **kw: cls())


# ---- volumes -----------------------------------------------------------------------------------------------------------------

class _FileEntry:
    def __init__(self, path, is_dir, st):
        self.path, self.size, self.mtime = path, st.st_size, int(st.st_mtime)
        self.type = type("FileEntryType", (), {"name": "DIRECTORY" if is_dir else "FILE", "value": 2 if is_dir else 1,
                                               "__repr__": lambda s: s.name})()


class _BatchUpload:
    def __init__(self, vol, force):
        self.vol, self.force = vol, force

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _dst(self, remote):
        d = self.vol.local_path / str(remote).lstrip("/")
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists() and not self.force:
            raise FileExistsError(f"{remote} exists on the volume {self.vol.name} (force=True overwrites)")
        return d

    def put_file(self, local, remote):
        d = self._dst(remote)
        if hasattr(local, "read"):
            with open(d, "wb") as f:
                shutil.copyfileobj(local, f)
        else:
            shutil.copyfile(local, d)

    def put_directory(self, local, remote, recursive=True):
        for root, _, files in os.walk(local):
            for n in files:
                src = Path(root) / n
                self.put_file(src, Path(str(remote)) / src.relative_to(local))


class Volume:
    """A named folder: <store>/volumes/<name>. reload() and commit() have nothing to do on one machine."""

    def __init__(self, name):
        self.name = name

    @classmethod
    def from_name(cls, name, create_if_missing=False, **kw):
        return cls(name)

    lookup = from_name

    @classmethod
    @contextlib.contextmanager
    def ephemeral(cls, **kw):
        import uuid
        v = cls(f"ephemeral-{uuid.uuid4().hex[:8]}")
        try:
            yield v
        finally:
            shutil.rmtree(v.local_path, ignore_errors=True)

    @property
    def local_path(self):
        return rt.volume_dir(self.name)

    def reload(self):
        pass

    def commit(self):
        pass

    def read_only(self):
        return self

    def __reduce__(self):
        return (Volume, (self.name,))

    def iterdir(self, path="/", recursive=False):
        base = self.local_path
        top = base / str(path).lstrip("/")
        if not top.exists():
            raise FileNotFoundError(f"{path} not on the volume {self.name}")
        if top.is_file():
            yield _FileEntry(str(top.relative_to(base)), False, top.stat())
            return
        it = sorted(top.rglob("*")) if recursive else sorted(top.iterdir())
        for p in it:
            yield _FileEntry(str(p.relative_to(base)), p.is_dir(), p.stat())

    def listdir(self, path="/", recursive=False):
        return list(self.iterdir(path, recursive=recursive))

    def read_file(self, path):
        with open(self.local_path / str(path).lstrip("/"), "rb") as f:
            while chunk := f.read(1 << 22):
                yield chunk

    def remove_file(self, path, recursive=False):
        p = self.local_path / str(path).lstrip("/")
        if p.is_dir():
            if not recursive:
                raise IsADirectoryError(str(path))
            shutil.rmtree(p)
        else:
            p.unlink()

    def batch_upload(self, force=False):
        return _BatchUpload(self, force)


# ---- other named objects -----------------------------------------------------------------------------------------------------

class Secret:
    """No stage of the rebuild needs a secret. from_dict becomes environment variables; a named secret is ignored with a note."""

    def __init__(self, env=None, name=None):
        self.env, self.name = dict(env or {}), name

    @classmethod
    def from_dict(cls, env_dict=None, **kw):
        return cls({k: v for k, v in (env_dict or {}).items() if v is not None})

    @classmethod
    def from_name(cls, name, **kw):
        return cls(name=name)

    @classmethod
    def from_dotenv(cls, path=None, **kw):
        return cls(name=f"dotenv:{path}")

    @classmethod
    def from_local_environ(cls, env_keys):
        return cls({k: os.environ[k] for k in env_keys})


class Retries:
    def __init__(self, max_retries=0, **kw):
        self.max_retries = int(max_retries)


class _Schedule:
    def __init__(self, *a, **kw):
        self.a, self.kw = a, kw


Period = Cron = _Schedule


class _NotLocal:
    """Modal objects with no local meaning (shared dictionaries, queues): using one stops the run with a clear message."""

    def __init__(self, *a, **kw):
        pass

    @classmethod
    def from_name(cls, *a, **kw):
        return cls()

    def __getattr__(self, name):
        raise NotImplementedError(f"modal.{type(self).__name__}.{name} has no local stand-in (track2/local_backend)")


class Dict(_NotLocal): pass       # noqa: E701
class Queue(_NotLocal): pass      # noqa: E701


def is_local():
    return os.environ.get("PNPL_LOCAL_IN_WORKER") != "1"


@contextlib.contextmanager
def enable_output(*a, **kw):
    yield


# ---- functions ---------------------------------------------------------------------------------------------------------------

_CALLS = {}     # call id -> future, for FunctionCall.from_id in the process that spawned it


class FunctionCall:
    def __init__(self, object_id, future=None):
        self.object_id, self._future = object_id, future

    @classmethod
    def from_id(cls, object_id, **kw):
        return cls(object_id, _CALLS.get(object_id))

    def get(self, timeout=None):
        if self._future is not None:
            return rt.taken(self._future).result(timeout)
        out = rt.store() / "calls" / f"{self.object_id}.out.pkl"       # a call of an earlier process (e.g. a retried orchestrator)
        if not out.exists():
            from .exception import NotFoundError
            raise NotFoundError(f"{self.object_id}: no such call on this machine (its process is gone and left no result)")
        with open(out, "rb") as f:
            r = pickle.load(f)
        if r["ok"]:
            return r["value"]
        rt.raise_from(r)

    def cancel(self, **kw):
        if self._future is not None:
            self._future.cancel()

    def __reduce__(self):
        return (FunctionCall, (self.object_id,))


class Function:
    """A function registered with @app.function. Calls go to a fresh local process each (_runtime.execute)."""

    def __init__(self, raw, app, options, overrides=None):
        self.raw, self.app, self.options, self.overrides = raw, app, options, dict(overrides or {})
        self.key = (_module_file(raw), raw.__qualname__)
        self.name = raw.__name__
        self.__name__, self.__doc__, self.__qualname__, self.__module__ = raw.__name__, raw.__doc__, raw.__qualname__, raw.__module__

    def _opt(self, k):
        return self.overrides[k] if k in self.overrides else self.options.get(k)

    @property
    def image(self):
        return self._opt("image") or self.app.image

    @property
    def gpu(self):
        return self._opt("gpu")

    @property
    def volumes(self):
        return {**(self.app.volumes or {}), **(self._opt("volumes") or {})}

    @property
    def secrets(self):
        return list(self.app.secrets or []) + list(self._opt("secrets") or [])

    def with_options(self, **kw):
        return Function(self.raw, self.app, self.options, {**self.overrides, **kw})

    def local(self, *args, **kwargs):
        return self.raw(*args, **kwargs)

    __call__ = local

    def get_raw_f(self):
        return self.raw

    def spawn(self, *args, **kwargs):
        call_id, fut = rt.submit(self, args, kwargs)
        _CALLS[call_id] = fut
        return FunctionCall(call_id, fut)

    def remote(self, *args, **kwargs):
        return self.spawn(*args, **kwargs).get()

    def _gather(self, arg_tuples, kwargs, order_outputs, return_exceptions):
        from concurrent.futures import as_completed
        calls = [self.spawn(*a, **(kwargs or {})) for a in arg_tuples]
        futs = [rt.taken(c._future) for c in calls]
        for fut in (futs if order_outputs else as_completed(futs)):
            try:
                yield fut.result()
            except Exception as e:
                if not return_exceptions:
                    raise
                yield e

    def map(self, *iterables, kwargs=None, order_outputs=True, return_exceptions=False, **kw):
        return self._gather(list(zip(*iterables)), kwargs, order_outputs, return_exceptions)

    def starmap(self, iterable, *, kwargs=None, order_outputs=True, return_exceptions=False, **kw):
        return self._gather([tuple(a) for a in iterable], kwargs, order_outputs, return_exceptions)

    def for_each(self, *iterables, kwargs=None, ignore_exceptions=False):
        for _ in self.map(*iterables, kwargs=kwargs, return_exceptions=ignore_exceptions):
            pass

    def spawn_map(self, *iterables, kwargs=None):
        for a in zip(*iterables):
            self.spawn(*a, **(kwargs or {}))

    @classmethod
    def from_name(cls, app_name, name, **kw):
        from .exception import NotFoundError
        raise NotFoundError(f"modal.Function.from_name({app_name!r}, {name!r}): deployed functions do not exist in the local backend")

    lookup = from_name


class App:
    def __init__(self, name=None, *, image=None, secrets=(), volumes=None, **kw):
        self.name, self.image, self.secrets, self.volumes = name, image, list(secrets or []), dict(volumes or {})
        self.registered_functions, self.registered_entrypoints = {}, {}

    def function(self, *args, **options):
        def wrap(raw):
            fn = Function(raw, self, options)
            REGISTRY[fn.key] = fn
            self.registered_functions[fn.name] = fn
            return fn
        if len(args) == 1 and callable(args[0]) and not options:      # bare @app.function
            return wrap(args[0])
        return wrap

    def local_entrypoint(self, *args, **options):
        def wrap(raw):
            ENTRYPOINTS[(_module_file(raw), raw.__name__)] = raw
            self.registered_entrypoints[raw.__name__] = raw
            return raw
        if len(args) == 1 and callable(args[0]) and not options:
            return wrap(args[0])
        return wrap

    def cls(self, *args, **options):
        raise NotImplementedError("@app.cls has no local stand-in (track2/local_backend); no launcher of the rebuild uses it")

    @contextlib.contextmanager
    def run(self, *a, **kw):
        os.environ.setdefault("PNPL_LOCAL_RUN", f"apprun-{os.getpid()}")
        if is_local():
            rt.snapshot_tmp()
        try:
            yield self
        finally:
            rt.drain()
            if is_local():
                rt.clean_shared_tmp()

    def include(self, other):
        self.registered_functions.update(other.registered_functions)
        self.registered_entrypoints.update(other.registered_entrypoints)
        return self

    @classmethod
    def lookup(cls, name, **kw):
        return cls(name)


Stub = App
