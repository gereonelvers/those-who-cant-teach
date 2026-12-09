"""Local stand-in for the part of the Modal client the Track 2 launchers use (track2/local_backend/README.md).

NOT the Modal SDK. This package is importable as `modal` only when track2/local_backend/shim is put on PYTHONPATH, which
`python -m track2.reproduce ... --backend local` and track2/local_backend/bin/modal do. With it the unmodified launchers
(track2/*_modal.py, track2/modal_*.py) run on the machine they are started on:

  modal.App / @app.function / @app.local_entrypoint    registered as on Modal; nothing is deployed
  f.remote / f.spawn / f.map / f.starmap / f.for_each  one fresh local process per call, in the virtual environment built from
                                                       the function's image pins; GPU functions one after the other on the local
                                                       card (PNPL_LOCAL_GPU_JOBS), CPU functions a few at a time
  modal.Volume                                         a folder under <store>/volumes/<name>, linked at the mount path
  modal.Image                                          its pins choose the virtual environment; its files are linked at their
                                                       container paths; its environment variables are set; nothing is built
  gpu=, timeout=, memory=, max_containers= ...         recorded, not enforced (`retries=` is honoured)

See _runtime.py for the environment variables and _cli.py for the `modal` command line.
"""

from . import exception, gpu
from ._api import (App, Cron, Dict, Function, FunctionCall, Image, Mount, Period, Queue, Retries, Secret, Stub, Volume,
                   enable_output, is_local)

__pnpl_local_standin__ = True
__version__ = "0+pnpl.local"
__all__ = ["App", "Cron", "Dict", "Function", "FunctionCall", "Image", "Mount", "Period", "Queue", "Retries", "Secret", "Stub",
           "Volume", "enable_output", "exception", "gpu", "is_local"]
