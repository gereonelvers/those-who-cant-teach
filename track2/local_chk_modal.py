"""Checks of a ZIP rebuilt WITHOUT Modal (scripts/reproduce_local.sh; docs/track2/audit/LOCAL_REPRODUCTION.md) against the shipped
ZIP. The checks themselves are the ones of the from-scratch rehearsals on Modal, with their job bodies reused unchanged through
.local() (track2/audit10_chk_modal.py), so the numbers can be read next to reports/track2/chain-v34-rebuild.md. They are run on
Modal because that is where the earlier checks ran (same card type, same images); nothing here builds or changes a package.
App pnpl-track2-local-chk; the ZIPs are read from pnpl-track2-timing:/<name>.zip, results go to pnpl-track2-timing:/local-chk.

  zipdiff   CPU: member by member (bytes), weights.npz array by array, the configuration, every network file tensor by tensor
  probs     GPU, one container: all 2,655 released windows, every session a stream, recording order and one fixed permutation;
            shipped, rebuilt, shipped again (the third run measures what the same ZIP gives twice in one container)
  stress    GPU: track2/stress_test.py, 27 cases

  modal volume put pnpl-track2-timing artifacts/track2/repro/<prefix>pnpl-proteus-gated-v34b.zip /<prefix>pnpl-proteus-gated-v34b.zip
  modal run track2/local_chk_modal.py::main --rebuilt <prefix>pnpl-proteus-gated-v34b [--shipped pnpl-proteus-gated-v34b] [--no-again] [--no-stress]
  .venv/bin/python -m track2.local_chk_report <prefix>pnpl-proteus-gated-v34b      # -> reports/track2/local-rebuild-checks.json
Only modal and the standard library are imported at module level; remote functions return plain Python types.
"""

import json
import time

import modal

from track2 import audit10_chk_modal as a10

app = modal.App("pnpl-track2-local-chk")
vol = a10.vol                      # pnpl-track2-timing
STATE = "/vol/local-chk"
GPU = a10.GPU


@app.function(image=a10.ms.image.add_local_python_source("track2"), gpu=GPU, timeout=3600, cpu=8, memory=32768, volumes={"/vol": vol})
def stress_job(name):
    a10.c31.STATE = STATE
    return a10.c31.stress_job.local(name)


@app.function(image=a10.mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def probs_job(label, names):
    a10.c31rb.STATE = STATE
    return a10.c31rb.probs_job.local(label, names)


@app.function(image=a10.mf.image.add_local_python_source("track2"), timeout=2 * 3600, cpu=4, memory=24576, volumes={"/vol": vol})
def zipdiff_job(label, a, b):
    a10.STATE = STATE
    return a10.zipdiff_job.local(label, a, b)


@app.local_entrypoint()
def main(rebuilt: str, shipped: str = "pnpl-proteus-gated-v34b", again: bool = True, stress: bool = True):
    """--no-again: probs without the third run (shipped again); --no-stress: without the stress test (the local rebuild runs
    the same 27 cases on its own GPU with --stress)."""
    calls = [("zipdiff", zipdiff_job.spawn(rebuilt, shipped, rebuilt)),
             ("probs", probs_job.spawn(rebuilt, [shipped, rebuilt] + ([shipped] if again else [])))]
    if stress:
        calls.append(("stress", stress_job.spawn(rebuilt)))
    for kind, c in calls:
        try:
            print(f"[local-chk {time.strftime('%H:%M:%S')}] {kind}: {json.dumps(c.get(), default=str)[:1500]}", flush=True)
        except Exception as e:      # noqa: BLE001 - reported; the other checks still count
            print(f"[local-chk {time.strftime('%H:%M:%S')}] FAILED {kind}: {e!r}"[:1500], flush=True)
