# Local backend: the Modal launchers on one machine

`python -m track2.reproduce <stage> --backend local` runs the training stages of the Track 2 rebuild on the machine it is started on. It needs no Modal account, no Modal client and no credentials. The guide for auditors is [`docs/track2/audit/LOCAL_REPRODUCTION.md`](../../docs/track2/audit/LOCAL_REPRODUCTION.md); the one command is `bash scripts/reproduce_local.sh`.

## How it works

The training stages are Modal launchers (`track2/*_modal.py`, `track2/modal_*.py`). They are not changed. With `--backend local`, `track2/reproduce.py` calls `bin/modal` of this folder wherever it would call the `modal` command, and that command puts `shim/` on `PYTHONPATH`. Inside `shim/` is a package named `modal` that stands in for the part of the Modal client the launchers use:

| Modal | Stand-in |
|---|---|
| `modal run [--detach] file.py::entry --args` | imports the launcher, calls its local entrypoint with the arguments parsed as Modal derives them from the signature, and returns when every call it started has ended |
| `f.remote`, `f.spawn`, `f.map`, `f.starmap` | one fresh Python process per call; GPU functions one after the other on the local card, CPU functions a few at a time; results in call order; `retries=` honoured |
| `modal.Image…pip_install(pins)` | one virtual environment per distinct definition, built with uv from the same Python version and pins; a worker refuses to run if its interpreter does not hold the pins |
| `.add_local_file`, `.add_local_dir`, `.env` of an image | linked at the same container paths; variables set |
| `modal.Volume`, `volumes={"/vol": …}` | a folder `<store>/volumes/<name>`, linked at the mount path; `reload` and `commit` do nothing |
| `modal volume get / put / ls / rm / create`, `modal app list` | the same commands on those folders; the app list is empty |
| `gpu=`, `timeout=`, `memory=`, `max_containers=` | recorded, not enforced; the card of every GPU call goes to `<store>/provenance.jsonl` |
| a container's own `/tmp` | a mount namespace per call where allowed; otherwise see `_runtime.py`, "the container's own /tmp" |

The stand-in is not the Modal SDK and does not talk to Modal. It refuses to start when the SDK is installed in its interpreter or when Modal credentials are in reach (`_runtime.assert_standin`).

## Files

| File | Content |
|---|---|
| `bin/modal` | the command `reproduce.py` calls in place of `modal` |
| `shim/modal/_api.py` | `App`, `Function`, `FunctionCall`, `Image`, `Volume`, `Secret` |
| `shim/modal/_runtime.py` | store, container paths, slots, `/tmp`, execution of one call, the provenance record |
| `shim/modal/_worker.py` | the process of one function call |
| `shim/modal/_envs.py` | virtual environments from image pins |
| `shim/modal/_cli.py` | `run`, `volume`, `app list`, `local-envs`, `local-info` |
| `launchers.txt` | the launchers of the audited package's rebuild (their environments are built ahead) |
| `locks/<environment>.txt` | what the environments held in the verified rebuild; passed to uv as constraints |
| `report.py` | the summary `scripts/reproduce_local.sh` prints and writes |

## Limits

- Only what the launchers of the rebuild use is implemented. `@app.cls`, `modal.Dict` and `modal.Queue` stop with a message.
- One rebuild at a time per machine: the mount paths (`/vol`, `/ext`, ...) are links shared by all processes.
- Several GPU jobs at once need a private `/tmp` per job, that is the right to create mount namespaces (root on a machine, or a privileged container). An ordinary container runs GPU jobs one after the other.
- Time-outs and memory limits of the functions are not enforced.

Tests: `tests/test_track2_local_backend.py`.
