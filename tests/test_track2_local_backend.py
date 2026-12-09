"""Plumbing of the local backend (track2/local_backend): the stand-in for the `modal` package and command line that
`python -m track2.reproduce ... --backend local` runs the unchanged launchers through. CPU only, seconds; no GPU, no network,
no environment is built (PNPL_LOCAL_ENVS=current runs every call in the interpreter of the test)."""

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHIM = ROOT / "track2/local_backend/shim"
MODAL = ROOT / "track2/local_backend/bin/modal"

TOY = '''
import json, os, tempfile, time
import modal
M = os.environ["PNPL_LOCAL_MOUNT_ROOT"]
image = (modal.Image.debian_slim(python_version="3.13").pip_install("numpy==2.5.3", "scipy==1.18.1")
         .env({"TOY_VAR": "from-image", "TOY_SCRATCH": "/tmp/toy_scratch"})
         .add_local_file(__file__, "/data/launcher.py").add_local_python_source("track2"))
app = modal.App("toy", image=image)
vol = modal.Volume.from_name("toy-vol", create_if_missing=True)
other = modal.Volume.from_name("toy-other")
STATE = {"calls": 0}

@app.function(gpu="A10G", cpu=4, memory=1024, timeout=60, volumes={"/vol": vol, "/ext": other}, max_containers=9)
def train(x, k=1, tag=""):
    t0 = time.time(); vol.reload()
    STATE["calls"] += 1
    os.makedirs(f"{M}/vol/{tag}out", exist_ok=True)
    time.sleep(0.15)
    info = dict(x=x, k=k, pid=os.getpid(), calls_in_this_process=STATE["calls"], t0=t0, t1=time.time(), var=os.environ.get("TOY_VAR"),
                scratch=os.environ.get("TOY_SCRATCH"), tmpdir=tempfile.gettempdir(), worker=os.environ.get("PNPL_LOCAL_IN_WORKER"),
                is_local=modal.is_local(), modal_file=modal.__file__, launcher_seen=os.path.exists(f"{M}/data/launcher.py"),
                ext_is_dir=os.path.isdir(f"{M}/ext"))
    json.dump(info, open(f"{M}/vol/{tag}out/{x}.json", "w")); vol.commit()
    if x == 13: raise ValueError("unlucky")
    return x * x * k

@app.function(cpu=1, retries=1, volumes={"/vol": vol})
def flaky(marker):
    p = f"{M}/vol/{marker}"
    if not os.path.exists(p):
        open(p, "w").write("1"); raise RuntimeError("first attempt")
    return "second attempt"

@app.function(cpu=1)
def scratch(name):
    os.makedirs(f"/tmp/{name}", exist_ok=True)
    open(f"/tmp/{name}/a.txt", "w").write("x")
    open(os.path.join(tempfile.gettempdir(), "private.txt"), "w").write("y")
    return os.path.exists(f"/tmp/{name}/a.txt")

@app.function(timeout=600, cpu=1)
def orchestrate(xs):
    calls = [(x, train.spawn(x, tag="orch-")) for x in xs]; res = []
    for x, c in calls:
        try: res.append(dict(x=x, ok=True, value=c.get(), id=c.object_id))
        except Exception as e: res.append(dict(x=x, ok=False, error=repr(e)))
    return res

@app.local_entrypoint()
def main(xs: str, k: int = 1, raw_dir: str = "", wait: bool = False, scale: float = 1.0):
    xs = json.loads(xs)
    out = dict(map=list(train.map(xs)), starmap=list(train.starmap([(x, k) for x in xs])), kw=train.remote(3, k=k, tag="kw-"),
               with_options=list(train.with_options(gpu="T4").starmap([(2, 5)], return_exceptions=True)), raw_dir=raw_dir, scale=scale,
               client_is_local=modal.is_local())
    json.dump(out, open(os.path.join(raw_dir, "main.json"), "w"))

@app.local_entrypoint()
def detached(xs: str):
    call = orchestrate.spawn(json.loads(xs)); print("orchestrator", call.object_id)

@app.local_entrypoint()
def errors(raw_dir: str):
    r = list(train.starmap([(1, 1), (13, 1)], return_exceptions=True))
    json.dump([repr(x) for x in r] + [flaky.remote("flaky-marker")], open(os.path.join(raw_dir, "errors.json"), "w"))

@app.local_entrypoint()
def tmp(name: str):
    print(list(scratch.map([name, name])))
'''


@pytest.fixture
def box(tmp_path):
    """A toy launcher and an environment in which the stand-in keeps everything under tmp_path."""
    (tmp_path / "toy.py").write_text(TOY)
    (tmp_path / "home").mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PNPL_", "MODAL_"))}
    env.update(PNPL_LOCAL_STORE=str(tmp_path / "store"), PNPL_LOCAL_MOUNT_ROOT=str(tmp_path / "mnt"), PNPL_LOCAL_ENVS="current",
               PNPL_LOCAL_PYTHON=sys.executable, HOME=str(tmp_path / "home"), PYTHONPATH="")

    def run(*args, check=True):
        r = subprocess.run([str(MODAL), *map(str, args)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        if check and r.returncode:
            raise AssertionError(f"modal {' '.join(map(str, args))} -> {r.returncode}\n{r.stdout}\n{r.stderr}")
        return r
    run.path, run.env = tmp_path, env
    return run


@pytest.fixture
def shim():
    """The stand-in imported as `modal` in this process."""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "modal" or k.startswith("modal.")}
    sys.path.insert(0, str(SHIM))
    import modal
    yield modal
    sys.path.remove(str(SHIM))
    for k in [k for k in sys.modules if k == "modal" or k.startswith("modal.")]:
        del sys.modules[k]
    sys.modules.update(saved)


def test_entrypoint_arguments_follow_the_signature(shim):
    from modal._cli import _entry_args

    def main(jobs: str, kind: str = "cnn", wait: int = 0, raw_dir: str = "", force: bool = False, scale: float = 1.0):
        pass
    a = _entry_args(main, ["--jobs", '[{"name": "a b"}]', "--wait", "1", "--raw-dir", "/x y", "--force", "--scale", "0.5"])
    assert a == dict(jobs='[{"name": "a b"}]', kind="cnn", wait=1, raw_dir="/x y", force=True, scale=0.5)
    assert _entry_args(main, ["--jobs", "j", "--no-force"])["force"] is False
    with pytest.raises(SystemExit):
        _entry_args(main, ["--kind", "reve"])          # --jobs is required
    with pytest.raises(SystemExit):
        _entry_args(main, ["--jobs", "j", "--raw_dir", "x"])      # Modal spells options with dashes


def test_image_pins_decide_the_environment(shim):
    from modal import _envs
    a = shim.Image.debian_slim(python_version="3.13").pip_install("torch==2.14.0", "numpy==2.5.3").pip_install("pyriemann==0.12")
    b = shim.Image.debian_slim(python_version="3.13").pip_install("pyriemann==0.12", "numpy==2.5.3", "torch==2.14.0").env({"A": "1"}).add_local_python_source("track2")
    c = shim.Image.debian_slim(python_version="3.13").pip_install("torch==2.14.0", "numpy==2.5.4", "pyriemann==0.12")
    d = shim.Image.debian_slim(python_version="3.12").pip_install("torch==2.14.0", "numpy==2.5.3", "pyriemann==0.12")
    assert _envs.key(a.spec()) == _envs.key(b.spec())            # same pins in another order, other files: the same environment
    assert len({_envs.key(x.spec()) for x in (a, c, d)}) == 3     # another pin or another Python: another environment
    assert a.pip == ["torch==2.14.0", "numpy==2.5.3", "pyriemann==0.12"] and a.env_vars == {} and b.env_vars == {"A": "1"}
    assert b.python_sources == ["track2"] and a.python_sources == []      # images are values: a was not changed by building b
    e = a.add_local_file("/some/windows.npz", "/data/w.npz").add_local_dir("~/cache/reve", "/hf/hub/reve").apt_install("git").run_commands("true")
    assert e.mounts == [("/some/windows.npz", "/data/w.npz"), (os.path.expanduser("~/cache/reve"), "/hf/hub/reve")]
    assert _envs.key(e.spec()) == _envs.key(a.spec())
    assert _envs.check_pins(shim.Image.debian_slim().pip_install("pytest==0.0.1", "no-such-dist-pnpl==1")) == [("no-such-dist-pnpl==1", None), ("pytest==0.0.1", pytest.__version__)]


def test_volumes_and_image_files_are_linked_at_the_container_paths(shim, tmp_path, monkeypatch):
    from modal import _runtime as rt
    monkeypatch.setenv("PNPL_LOCAL_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("PNPL_LOCAL_MOUNT_ROOT", str(tmp_path / "mnt"))
    a, b = shim.Volume.from_name("pnpl-a", create_if_missing=True), shim.Volume.from_name("pnpl-b")
    src = tmp_path / "windows.npz"
    src.write_text("w")
    image = shim.Image.debian_slim().add_local_file(src, "/data/proteus_windows_uv.npz")
    rt.realise(image, {"/vol": a, "/ext": b})
    assert os.readlink(tmp_path / "mnt/vol") == str(tmp_path / "store/volumes/pnpl-a")
    assert os.readlink(tmp_path / "mnt/ext") == str(tmp_path / "store/volumes/pnpl-b")
    at = tmp_path / "mnt/data/proteus_windows_uv.npz"
    assert at.read_text() == "w" and not at.is_symlink()             # a small file is a copy: its resolved path is the container path
    src.write_text("w2")
    rt.realise(image, {})
    assert at.read_text() == "w2"                                    # ... and follows the repository's file
    monkeypatch.setattr(rt, "COPY_BELOW", 1)
    with pytest.raises(rt.LocalBackendError, match="not a link made by the local backend"):
        rt.realise(image, {})                                        # a file in the way is never replaced by a link
    at.unlink()
    rt.realise(image, {})
    assert at.is_symlink() and os.readlink(at) == str(src)           # a large file (the windows) is linked
    (tmp_path / "mnt/vol/x.txt").write_text("1")                     # written at the mount path = written to the volume
    assert [e.path for e in a.listdir("/")] == ["x.txt"] and b"".join(a.read_file("x.txt")) == b"1"
    rt.realise(None, {"/vol": b})                                    # another function mounts another volume at the same path
    assert os.readlink(tmp_path / "mnt/vol") == str(tmp_path / "store/volumes/pnpl-b") and not (tmp_path / "mnt/vol/x.txt").exists()
    (tmp_path / "mnt/busy").mkdir()
    (tmp_path / "mnt/busy/file").write_text("someone else's")
    with pytest.raises(rt.LocalBackendError, match="not a link made by the local backend"):
        rt.realise(None, {"/busy": a})
    with pytest.raises(rt.LocalBackendError, match="which is not there"):
        rt.realise(shim.Image.debian_slim().add_local_file(tmp_path / "missing", "/data/m"), {})
    assert rt.mpath("/vol/runs") == str(tmp_path / "mnt/vol/runs")
    monkeypatch.setenv("PNPL_LOCAL_MOUNT_ROOT", "/")
    assert rt.mpath("/vol/runs") == "/vol/runs"                      # the real backend: the launchers' absolute paths, unchanged


def test_run_passes_arguments_and_maps_in_order_one_gpu_job_at_a_time(box):
    box("run", "toy.py::main", "--xs", "[3, 1, 2]", "--k", "2", "--raw-dir", box.path, "--scale", "0.25")
    out = json.loads((box.path / "main.json").read_text())
    assert out["map"] == [9, 1, 4] and out["starmap"] == [18, 2, 8] and out["kw"] == 18 and out["with_options"] == [20]
    assert out["raw_dir"] == str(box.path) and out["scale"] == 0.25 and out["client_is_local"] is True
    vol = box.path / "store/volumes/toy-vol"
    assert os.readlink(box.path / "mnt/vol") == str(vol) and os.readlink(box.path / "mnt/ext") == str(box.path / "store/volumes/toy-other")
    info = [json.loads(p.read_text()) for p in sorted((vol / "out").glob("*.json"))]
    assert {i["x"] for i in info} == {1, 2, 3}
    for i in info + [json.loads((vol / "kw-out/3.json").read_text())]:
        assert i["var"] == "from-image" and i["worker"] == "1" and i["is_local"] is False and i["launcher_seen"] and i["ext_is_dir"]
        assert i["calls_in_this_process"] == 1                       # a fresh process per call, as a fresh container
        assert Path(i["modal_file"]).is_relative_to(SHIM)            # `import modal` inside the function is the stand-in
        assert i["tmpdir"].startswith(str(box.path / "store/tmp/")) and i["scratch"] == i["tmpdir"] + "/toy_scratch"
    prov = [json.loads(ln) for ln in (box.path / "store/provenance.jsonl").read_text().splitlines()]
    gpu = sorted((p["start"], p["seconds"]) for p in prov if p["function"] == "train")
    assert len(gpu) == 8 and all(p["gpu_request"] in ("A10G", "T4") and p["ok"] and p["gpu_slot"] == 0 for p in prov)
    runs = sorted((i["t0"], i["t1"]) for i in info)                  # the three calls of the last fan-out did not overlap
    assert all(a[1] <= b[0] for a, b in zip(runs, runs[1:]))
    assert not list((box.path / "store/tmp").iterdir())              # the calls' own temporary folders are gone


def test_spawn_orchestrator_detach_and_exit_status(box):
    r = box("run", "--detach", "toy.py::detached", "--xs", "[4, 5]")
    assert "orchestrator fc-local-" in r.stdout
    vol = box.path / "store/volumes/toy-vol"
    assert sorted(p.name for p in (vol / "orch-out").iterdir()) == ["4.json", "5.json"]       # there when the command returns
    r = box("run", "--detach", "toy.py::detached", "--xs", "[6, 13]", check=False)
    assert r.returncode == 1 and "1 function call(s) of this run failed" in r.stderr            # the orchestrator swallowed it; the stage must not wait
    fails = [json.loads(ln) for ln in (box.path / "store/failures.jsonl").read_text().splitlines()]
    assert len(fails) == 1 and fails[0]["function"] == "train" and "ValueError: unlucky" in fails[0]["error"]
    assert box("app", "list", "--json").stdout.strip() == "[]"


def test_exceptions_and_retries(box):
    box("run", "toy.py::errors", "--raw-dir", box.path)
    assert json.loads((box.path / "errors.json").read_text()) == ["1", "ValueError('unlucky')", "second attempt"]
    r = box("run", "toy.py::main", "--xs", "[13]", "--raw-dir", box.path, check=False)
    assert r.returncode != 0 and "ValueError: unlucky" in r.stderr
    assert box("run", "toy.py", "--xs", "[1]", check=False).returncode != 0          # three entrypoints: one must be named
    assert box("run", "toy.py::nothing", check=False).returncode != 0


def test_volume_commands_as_the_modal_client(box):
    src = box.path / "payload"
    (src / "sub").mkdir(parents=True)
    (src / "a.pt").write_text("A")
    (src / "sub/b.json").write_text("B")
    assert box("volume", "ls", "v", "/data", check=False).returncode == 1
    box("volume", "create", "v")
    box("volume", "put", "v", src / "a.pt", "/data/a.pt")
    box("volume", "put", "--force", "v", src, "/runs/job")
    assert box("volume", "put", "v", src / "a.pt", "/data/a.pt", check=False).returncode != 0      # exists, no --force
    assert box("volume", "ls", "v", "/runs/job").stdout.split() == ["runs/job/a.pt", "runs/job/sub"]
    assert "a.pt" in box("volume", "ls", "v", "/data").stdout
    box("volume", "get", "--force", "v", "/runs/job/", box.path / "got")              # a folder lands under its own name
    assert (box.path / "got/job/a.pt").read_text() == "A" and (box.path / "got/job/sub/b.json").read_text() == "B"
    box("volume", "get", "--force", "v", "/data/a.pt", box.path / "x.part")           # a file to the path given
    assert (box.path / "x.part").read_text() == "A"
    box("volume", "get", "v", "/data/a.pt", box.path / "got")                         # ... or into an existing folder
    assert (box.path / "got/a.pt").read_text() == "A"
    r = box("volume", "get", "--force", "v", "/data/missing.pt", box.path / "m.part", check=False)
    assert r.returncode == 1 and not (box.path / "m.part").exists()                    # what reproduce.volume_get relies on
    assert box("volume", "rm", "v", "/runs", check=False).returncode == 1
    box("volume", "rm", "-r", "v", "/runs")
    assert not (box.path / "store/volumes/v/runs").exists()


def test_shared_tmp_is_cleaned_after_the_run_and_nothing_else(box):
    """An ordinary container cannot give every call its own /tmp: what the calls create directly under /tmp goes when the
    run ends; what was there before, and the folders the backend itself lives in, stay."""
    name, old = f"pnpl-test-{uuid.uuid4().hex}", f"pnpl-test-old-{uuid.uuid4().hex}"
    os.makedirs(f"/tmp/{old}")
    try:
        r = box("run", "toy.py::tmp", "--name", name)
        assert "[True, True]" in r.stdout and not os.path.exists(f"/tmp/{name}")
        box("run", "toy.py::tmp", "--name", old)
        assert os.path.exists(f"/tmp/{old}/a.txt")                   # existed before the run: never removed
        assert (box.path / "store/provenance.jsonl").exists() and (box.path / "toy.py").exists()
    finally:
        import shutil
        shutil.rmtree(f"/tmp/{old}", ignore_errors=True)
        shutil.rmtree(f"/tmp/{name}", ignore_errors=True)


def test_tmp_recorder_spares_the_backends_own_folders(shim):
    from modal._worker import tmp_recorder
    made = set()
    hook = tmp_recorder(made, ["/tmp/pytest-x/store/", "/tmp/src/"])
    hook("open", ("/tmp/corpus/sup1_X.npy", "wb", os.O_WRONLY | os.O_CREAT))
    hook("open", ("/tmp/read-only.txt", "r", os.O_RDONLY))
    hook("open", ("/tmp/pytest-x/store/calls/a.out.pkl", "wb", os.O_WRONLY | os.O_CREAT))
    hook("os.mkdir", ("/tmp/mne_data", 0o777, -1))
    hook("os.mkdir", ("/tmp/src/artifacts", 0o777, -1))
    hook("shutil.copyfile", ("/ext/a", "/tmp/copied/a"))
    hook("os.rename", ("/tmp/pytest-x/store/a", b"/tmp/renamed"))
    hook("open", (7, "w", os.O_WRONLY))
    hook("import", ("x", None, None, None, None))
    assert made == {"corpus", "mne_data", "copied", "renamed"}


def test_refuses_to_run_next_to_modal_credentials(box):
    env = dict(box.env, MODAL_TOKEN_ID="ak-x", MODAL_TOKEN_SECRET="as-x")
    r = subprocess.run([str(MODAL), "run", "toy.py::tmp", "--name", "x"], cwd=box.path, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "Modal credentials are in reach" in r.stderr
    (box.path / "home/.modal.toml").write_text("[x]\n")
    r = box("run", "toy.py::tmp", "--name", "x", check=False)
    assert r.returncode != 0 and "Modal credentials are in reach" in r.stderr


def test_every_launcher_of_the_rebuild_loads_under_the_stand_in(box):
    """The launchers of track2/local_backend/launchers.txt import with the stand-in and nothing else, and every function's
    environment comes from its own modal.Image pins."""
    files = (ROOT / "track2/local_backend/launchers.txt").read_text().split()
    r = subprocess.run([str(MODAL), "local-envs", *files], cwd=ROOT, env=box.env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    envs = json.loads(r.stdout)
    fns = {f: k for k, e in envs.items() for f in e["functions"]}
    for f in ("track2/modal_pretrain_data.py::prep_one", "track2/modal_pretrain.py::build", "track2/modal_deep.py::cnn_fold",
              "track2/modal_deep.py::reve_fold", "track2/pop_known_permea.py::v15_fit_pe", "track2/runtype_modal.py::fold",
              "track2/runid_modal.py::fold", "track2/v34_night_modal.py::train_job", "track2/modal_compare.py::stream"):
        assert f in fns, f
    assert envs[fns["track2/modal_pretrain_data.py::prep_one"]]["spec"]["python"] == "3.12"
    assert "numpy==2.5.3" in envs[fns["track2/modal_deep.py::cnn_fold"]]["spec"]["pip"]
    assert "numpy==2.5.4" in envs[fns["track2/runtype_modal.py::fold"]]["spec"]["pip"]
    assert fns["track2/modal_deep.py::cnn_fold"] != fns["track2/runtype_modal.py::fold"]
    assert all("torch==2.14.0" in envs[fns[f]]["spec"]["pip"] for f in fns if f.endswith(("::fold", "::cnn_fold", "::train_job", "::v15_fit_pe")))


def test_reproduce_backend_switch_leaves_the_modal_path_alone(monkeypatch):
    from track2 import reproduce as rp
    assert rp.BACKEND == "modal" and "local_backend" not in rp.MODAL
    monkeypatch.setattr(rp, "MODAL", rp.MODAL)
    monkeypatch.setattr(rp, "BACKEND", "modal")
    monkeypatch.setenv("PATH", os.environ["PATH"])
    for k in ("PNPL_TRACK2_BACKEND", "PNPL_LOCAL_PYTHON"):           # use_backend sets both: registered here, so they are undone
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    rp.use_backend("local")
    assert rp.BACKEND == "local" and rp.MODAL == str(MODAL) and os.access(rp.MODAL, os.X_OK)
    assert os.environ["PATH"].split(os.pathsep)[0] == str(MODAL.parent) and os.environ["PNPL_LOCAL_PYTHON"] == sys.executable


def test_reproduce_takes_the_backend_from_the_command_line(monkeypatch):
    from track2 import reproduce as rp
    seen = []
    monkeypatch.setattr(rp, "STAGES", dict(night=lambda args: seen.append((rp.BACKEND, rp.MODAL, args.backend))))
    monkeypatch.setattr(rp, "MODAL", "/somewhere/modal")
    monkeypatch.setattr(rp, "BACKEND", "modal")
    monkeypatch.setenv("PATH", os.environ["PATH"])
    for k in ("PNPL_TRACK2_BACKEND", "PNPL_LOCAL_PYTHON"):           # use_backend sets both: registered here, so they are undone
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setattr(sys, "argv", ["reproduce", "night", "--prefix", "t-"])
    rp.main()
    monkeypatch.setattr(sys, "argv", ["reproduce", "night", "--prefix", "t-", "--backend", "local"])
    rp.main()
    assert seen == [("modal", "/somewhere/modal", "modal"), ("local", str(MODAL), "local")]


def test_no_personal_or_machine_paths_in_the_local_backend():
    files = [p for p in (ROOT / "track2/local_backend").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [ROOT / "scripts/reproduce_local.sh", ROOT / "docker/Dockerfile.track2-audit"]
    for p in files:
        text = p.read_text()
        for bad in ("/home/", "/Users/", "gereon"):
            assert bad not in text, (p, bad)
    assert textwrap.dedent(TOY)      # the toy launcher above is the only "launcher" these tests execute
