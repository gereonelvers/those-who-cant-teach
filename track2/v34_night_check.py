"""gated-v34 onward: a rebuilt night.pt (track2/reproduce.py, stage `night`) against the shipped one
(artifacts/track2/night-v34-all.pt, sha256 3189dab2...).

  blob     the two files record for record (a torch file is a ZIP archive of records) and tensor for tensor.
           "content_identical" = every record equal except `.data/serialization_id`. torch writes that record itself:
           20 digits of a hash of the record names, which depends on the platform's C++ library (Linux and macOS give
           different digits for the same content), then 20 digits of a checksum of the contents. So the file's sha256
           can equal the shipped one only when the file is written on Linux, as the shipped one was; on a Mac
           "content_identical" is the statement that every tensor and every setting is equal, bit for bit.
  streams  the night branch of the inference file (track2/proteus_submission.NightBranch) with the shipped and with the
           rebuilt file, and the streaming reference (track2/night_ref.run_stream) with the rebuilt one, on every released
           session in the four delivery orders of track2/night_core.make_order at draw 0: 14 sessions x 4 orders = 56
           streams, 10,620 windows, CPU. Reports the largest difference of the night probabilities, the decisions of the
           night branch that differ, and what the difference can move in a package's output at the night weights in use.
  auto     blob, then streams only if a tensor or a setting differs (what the stage runs).

  .venv/bin/python -m track2.v34_night_check auto artifacts/track2/night/<prefix>v34/night-v34-all.pt --report <json>
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "artifacts/track2/night-v34-all.pt"
WINDOWS = ROOT / "data/track2/official/proteus_windows_uv.npz"
MODES = ("chrono", "task", "shuffle", "runshuffle")
WEIGHTS = (0.04, 0.02)          # night weight of gated-v34b / v34t4, and of gated-v34c
SERIAL = ".data/serialization_id"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _records(path):
    z = zipfile.ZipFile(path)
    return {n.split("/", 1)[1]: z.read(n) for n in z.namelist()}


def _tensors(b, pre=""):
    """Flat {name: value} of a night-m1-v1 blob: tensors as numpy arrays, everything else as it is."""
    import torch
    out = {}
    for k, v in (b.items() if isinstance(b, dict) else enumerate(b)):
        name = f"{pre}{k}"
        if isinstance(v, (dict, list)) and k not in ("prm", "enc_cfg"):
            out.update(_tensors(v, name + "/"))
        else:
            out[name] = v.numpy() if isinstance(v, torch.Tensor) else v
    return out


def blob(new, shipped=SHIPPED):
    import torch
    ra, rb = _records(shipped), _records(new)
    differ = sorted(n for n in set(ra) | set(rb) if ra.get(n) != rb.get(n))
    ta, tb = (_tensors(torch.load(p, map_location="cpu", weights_only=True)) for p in (shipped, new))
    rep = dict(shipped=str(shipped), shipped_sha256=sha(shipped), rebuilt=str(new), rebuilt_sha256=sha(new), records=len(ra),
               records_that_differ=differ, same_record_names=sorted(ra) == sorted(rb),
               serialization_id=dict(shipped=ra.get(SERIAL, b"").decode(), rebuilt=rb.get(SERIAL, b"").decode()))
    rep["file_identical"] = rep["shipped_sha256"] == rep["rebuilt_sha256"]
    rep["content_identical"] = bool(rep["same_record_names"] and set(differ) <= {SERIAL})
    arr = [k for k in ta if isinstance(ta[k], np.ndarray)]
    bad, worst = [], {}
    for k in sorted(set(ta) | set(tb)):
        a, b_ = ta.get(k), tb.get(k)
        if isinstance(a, np.ndarray) and isinstance(b_, np.ndarray) and a.shape == b_.shape and a.dtype == b_.dtype:
            if not np.array_equal(a, b_):
                bad.append(k)
                g = k.split("/")[0]
                d = float(np.abs(a.astype(np.float64) - b_).max())
                worst[g] = dict(max_abs_diff=max(d, worst.get(g, {}).get("max_abs_diff", 0.0)),
                                max_rel_to_largest=max(d / float(np.abs(a).max() + 1e-300), worst.get(g, {}).get("max_rel_to_largest", 0.0)))
        elif not (not isinstance(a, np.ndarray) and not isinstance(b_, np.ndarray) and a == b_):
            bad.append(k)
    rep.update(tensors=len(arr), entries=len(ta), entries_that_differ=bad, largest_difference_by_group=worst,
               encoders_that_differ=sorted({int(k.split("/")[1]) for k in bad if k.split("/")[0] in ("enc", "head_w", "head_b")}))
    rep["all_entries_equal"] = not bad
    return rep


def _ref_blob(b):
    """night_ref.NightRef's blob from the package file (the read-out weights back in the reference's layout)."""
    st = {}
    for k, v in b["statics"].items():
        a, n = k.split("/")
        st[f"{a}/ALL/W" if n == "WT" else f"{a}/ALL/{n}"] = v.numpy().T if n == "WT" else v.numpy()
    return dict(fold="ALL", enc_cfg=dict(b["enc_cfg"]), enc=[{k: v.numpy() for k, v in sd.items()} for sd in b["enc"]],
                head_w=[v.numpy() for v in b["head_w"]], head_b=[v.numpy() for v in b["head_b"]], prior=b["prior"].numpy(),
                eps=float(b["eps"]), k0=float(b["k0"]), statics=st)


def _job(a):
    new, shipped, mode, person = a
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(ROOT), str(ROOT / "vendor/competition-main")]
    import torch
    torch.set_num_threads(1)
    from track2 import night_ref
    from track2.night_core import make_order
    from track2.proteus_submission import NightBranch
    d = dict(np.load(WINDOWS))
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    ses = d["session"].astype(str)
    bn = torch.load(new, map_location="cpu", weights_only=True)
    ref, prm = _ref_blob(bn), dict(bn["prm"])
    A, B = NightBranch(shipped, {"w": WEIGHTS[0]}, "cpu"), NightBranch(new, {"w": WEIGHTS[0]}, "cpu")
    out = []
    for s in sorted(set(ses[subj == person])):
        rows = make_order(d, np.flatnonzero((subj == person) & (ses == s)), mode, 0)
        X, y = d["X"][rows], d["y"][rows]
        P = []
        for nb in (A, B):
            nb.reset_state()
            q = [nb.step(X[i]) for i in range(len(X))]
            P.append(np.array([np.full(3, np.nan) if v is None else v for v in q]))
        Pa, Pb = P
        Pr, _, _ = night_ref.run_stream(ref, prm, X, "cpu")
        ok = np.isfinite(Pa).all(1) & np.isfinite(Pb).all(1)
        dl = np.abs(np.log(Pa[ok] + 1e-6) - np.log(Pb[ok] + 1e-6))
        ne = np.flatnonzero(Pa[ok].argmax(1) != Pb[ok].argmax(1))
        top2 = np.sort(Pa[ok], 1)
        out.append(dict(mode=mode, person=person, session=s, windows=int(len(X)), unanswered=int((~ok).sum()), failed=bool(A.failed or B.failed),
                        max_abs_diff=float(np.abs(Pa[ok] - Pb[ok]).max()), mean_abs_diff=float(np.abs(Pa[ok] - Pb[ok]).mean()),
                        max_abs_dlog=float(dl.max()), decisions_equal=int(ok.sum() - len(ne)),
                        margins_of_differing=[float(top2[i, -1] - top2[i, -2]) for i in ne],
                        bit_identical=bool(ok.all() and np.array_equal(Pa, Pb)), rebuilt_port_equals_reference=bool(np.array_equal(Pb, Pr)),
                        night_correct_shipped=int((Pa[ok].argmax(1) == y[ok]).sum()), night_correct_rebuilt=int((Pb[ok].argmax(1) == y[ok]).sum())))
    return out


def streams(new, shipped=SHIPPED, workers=0):
    import multiprocessing as mp
    people = sorted({s.split("/")[-1] for s in np.load(WINDOWS)["subject"]})
    jobs = [(str(new), str(shipped), m, p) for m in MODES for p in people]
    res, t0 = [], time.time()
    with mp.get_context("spawn").Pool(workers or max(1, min(10, (os.cpu_count() or 2) - 2))) as pool:
        for r in pool.imap_unordered(_job, jobs):
            res += r
            print("[night-check]", len(res), "streams", f"{time.time() - t0:.0f}s", flush=True)
    res.sort(key=lambda r: (MODES.index(r["mode"]), r["person"], r["session"]))
    n = sum(r["windows"] for r in res)
    dl = max(r["max_abs_dlog"] for r in res)
    return dict(streams=len(res), people=len(people), windows=n, orders=list(MODES), all_answered=all(r["unanswered"] == 0 and not r["failed"] for r in res),
                all_bit_identical=all(r["bit_identical"] for r in res), max_abs_diff=max(r["max_abs_diff"] for r in res),
                mean_abs_diff=float(sum(r["mean_abs_diff"] * r["windows"] for r in res) / n), decisions_equal=sum(r["decisions_equal"] for r in res),
                decisions_that_differ=n - sum(r["decisions_equal"] for r in res),
                margins_of_differing=sorted(m for r in res for m in r["margins_of_differing"]),
                max_abs_dlog_night=dl, largest_shift_of_a_package_log_probability={f"w={w:g}": w * dl for w in WEIGHTS},
                rebuilt_port_equals_reference_on=sum(r["rebuilt_port_equals_reference"] for r in res),
                night_correct_shipped=sum(r["night_correct_shipped"] for r in res), night_correct_rebuilt=sum(r["night_correct_rebuilt"] for r in res),
                note="released windows are training windows of both files' encoders", streams_list=res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["blob", "streams", "auto"])
    ap.add_argument("new")
    ap.add_argument("--shipped", default=str(SHIPPED))
    ap.add_argument("--report", default="")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    rep = {}
    if a.what in ("blob", "auto"):
        rep["blob"] = blob(a.new, a.shipped)
        b = rep["blob"]
        print("[night-check] file identical:", b["file_identical"], "| content identical (every record but torch's serialization id):",
              b["content_identical"], "| tensors and settings that differ:", len(b["entries_that_differ"]), "of", b["entries"],
              "| encoders that differ:", b["encoders_that_differ"], "|", json.dumps(b["largest_difference_by_group"]), flush=True)
    if a.what == "streams" or (a.what == "auto" and not rep["blob"]["all_entries_equal"]):
        rep["streams"] = streams(a.new, a.shipped, a.workers)
        print("[night-check]", json.dumps({k: v for k, v in rep["streams"].items() if k != "streams_list"}), flush=True)
    elif a.what == "auto":
        print("[night-check] every tensor equals the shipped file's: the night branch computes the same numbers; streams not run", flush=True)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(rep, indent=1))
        print("[night-check] wrote", a.report)


if __name__ == "__main__":
    main()
