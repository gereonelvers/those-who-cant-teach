"""One function call of the local stand-in, in its own process: `python -m modal._worker <call.in.pkl> <call.out.pkl>`.

The process is what a Modal container is for the call: it imports the launcher again, puts the image's files and the function's
volumes at their container paths, waits for a free GPU slot if the function asks for a GPU, runs the function body, and writes
the return value (or the exception) for the caller. It also appends the call to <store>/provenance.jsonl with the card it ran on.
"""

import os
import pickle
import resource
import sys
import time
import traceback

_DST_ARG = ("os.symlink", "os.link", "os.rename", "shutil.copyfile", "shutil.move", "shutil.copytree")


def tmp_recorder(made, spare):
    """Audit hook of the shared-/tmp mode (_runtime.py): notes the entries this process creates directly under /tmp, except
    below the folders in `spare` (the store, the repository, the call's own TMPDIR)."""
    writing = os.O_WRONLY | os.O_RDWR | os.O_CREAT

    def hook(event, args):
        if event == "open":
            path, flags = args[0], args[2]
            if not (isinstance(flags, int) and flags & writing):
                return
        elif event == "os.mkdir":
            path = args[0]
        elif event in _DST_ARG:
            path = args[1]
        else:
            return
        try:
            path = os.fspath(path)
        except TypeError:
            return
        if isinstance(path, bytes):
            path = path.decode(errors="replace")
        if path.startswith("/tmp/") and not any((path + "/").startswith(s) for s in spare):
            made.add(path[5:].split("/", 1)[0])
    return hook


def main():
    src, dst = sys.argv[1:3]
    os.environ["PNPL_LOCAL_IN_WORKER"] = "1"
    from modal import _api, _envs
    from modal import _runtime as rt
    rt.assert_standin()
    with open(src, "rb") as f:
        call = pickle.load(f)
    rt.load_entry(os.environ["PNPL_LOCAL_ENTRY"])
    key = tuple(call["key"])
    if key not in _api.REGISTRY:
        raise rt.LocalBackendError(f"function {key} is not registered by {os.environ['PNPL_LOCAL_ENTRY']}")
    fn = _api.REGISTRY[key].with_options(**call["options"])
    image = fn.image
    for s in fn.secrets:
        os.environ.update(s.env)
        if s.name:
            print(f"[local] {fn.name}: the Modal secret {s.name!r} does not exist here and is ignored", flush=True)
    if _envs.root() is not None or os.environ.get("PNPL_LOCAL_CHECK_PINS") == "1":
        bad = _envs.check_pins(image)
        if bad:
            raise rt.LocalBackendError(f"{fn.name}: the interpreter {sys.executable} does not hold the pins of the function's "
                                       f"Modal image: {bad}")
    entry = dict(function=fn.name, launcher=os.path.relpath(key[0], rt.REPO), call=call["call_id"], gpu_request=str(fn.gpu) if fn.gpu else None,
                 env=_envs.key(image.spec()) if image is not None else None, python=sys.version.split()[0], pid=os.getpid(),
                 run=os.environ.get("PNPL_LOCAL_RUN", ""), queued=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    made = set()      # shared-/tmp mode: what this call creates directly under /tmp (removed when the run ends)
    if os.environ.get("PNPL_LOCAL_TMP_MANIFEST"):
        spare = [str(p).rstrip("/") + "/" for p in (rt.store(), rt.REPO, os.environ.get("TMPDIR") or rt.store())]
        sys.addaudithook(tmp_recorder(made, spare))

    def body():
        rt.realise(image, fn.volumes)
        entry["start"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        t0 = time.time()
        try:
            return dict(ok=True, value=fn.raw(*call["args"], **call["kwargs"]))
        except BaseException as e:      # noqa: BLE001 - passed to the caller, as Modal does
            text = "".join(traceback.format_exception(type(e), e, e.__traceback__))
            print(f"[local] {fn.name} raised:\n{text}", file=sys.stderr, flush=True)
            try:
                err = pickle.dumps(e)
            except Exception:      # noqa: BLE001 - an exception that cannot cross the process boundary travels as text
                err = None
            return dict(ok=False, error_pkl=err, text=text)
        finally:
            entry["seconds"] = round(time.time() - t0, 1)

    if fn.gpu:
        with rt.GpuSlot() as slot:
            cards = rt.gpu_info()
            entry.update(gpu_slot=slot.i, gpu=cards[0]["name"] if cards else None, gpus=cards)
            if not cards:
                print(f"[local] {fn.name} asks for a GPU ({fn.gpu}) and nvidia-smi shows none; running anyway", flush=True)
            out = body()
    else:
        out = body()
    failed_children = rt.drain()          # calls the function spawned and did not wait for
    entry.update(ok=out["ok"], failed_children=failed_children,
                 peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                 peak_rss_children_mb=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024))
    rt.record(entry)
    if made:
        with open(os.environ["PNPL_LOCAL_TMP_MANIFEST"], "a") as f:
            f.write("\n".join(sorted(made)) + "\n")
    try:
        blob = pickle.dumps(out)
    except Exception as e:      # noqa: BLE001 - a return value that cannot cross the process boundary
        out = dict(ok=False, error_pkl=None, text=f"the return value of {fn.name} cannot be pickled: {e!r}")
        blob = pickle.dumps(out)
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, dst)
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
