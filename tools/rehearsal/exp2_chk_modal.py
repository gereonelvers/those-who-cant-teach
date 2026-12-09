"""Checks of the ZIPs rebuilt in the rehearsals of 25 and 26 November 2026 from the audit archive (REHEARSAL_RESULTS.md) against
the shipped ZIP. A copy of track2/local_chk_modal.py with the app name and the result folder changed; the job bodies are the
ones of the earlier rehearsals, reused unchanged through .local() (track2/audit10_chk_modal.py). App pnpl-track2-exp2chk; the
ZIPs are read from pnpl-track2-timing:/<name>.zip, results go to pnpl-track2-timing:/exp2-chk.

  zipdiff   CPU: member by member (bytes), weights.npz array by array, the configuration, every network file tensor by tensor
  probs     GPU, one container: all 2,655 released windows, every session a stream, recording order and one fixed permutation;
            shipped, rebuilt, shipped again
  stress    GPU: track2/stress_test.py, 27 cases

  modal run track2/exp2_chk_modal.py::main --rebuilt <name on the volume, without .zip>
"""
import json
import time

import modal

from track2 import audit10_chk_modal as a10

app = modal.App("pnpl-track2-exp2chk")
vol = a10.vol                      # pnpl-track2-timing
STATE = "/vol/exp2-chk"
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
    calls = [("zipdiff", zipdiff_job.spawn(rebuilt, shipped, rebuilt)),
             ("probs", probs_job.spawn(rebuilt, [shipped, rebuilt] + ([shipped] if again else [])))]
    if stress:
        calls.append(("stress", stress_job.spawn(rebuilt)))
    for kind, c in calls:
        try:
            print(f"[exp2-chk {time.strftime('%H:%M:%S')}] {kind}: {json.dumps(c.get(), default=str)[:1500]}", flush=True)
        except Exception as e:      # noqa: BLE001 - reported; the other checks still count
            print(f"[exp2-chk {time.strftime('%H:%M:%S')}] FAILED {kind}: {e!r}"[:1500], flush=True)
