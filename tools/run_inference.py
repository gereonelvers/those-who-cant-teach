"""Inference only: stream released PROTEUS windows through a submission ZIP, as the evaluation does.

    .venv/bin/python tools/run_inference.py artifacts/track2/release/pnpl-proteus-gated-v34b.zip --streams 2 --per-stream 12
    .venv/bin/python tools/run_inference.py <package.zip> --device cuda                 # every released window (2,655)
    .venv/bin/python tools/run_inference.py <package.zip> --out probs.npz               # keep the class probabilities

Protocol (the one of `track2/reproduce.py compare` and of the organizers' `predict_streams`): the ZIP is unpacked,
`submission.py` is imported, `Solver().load_model(meta)` returns the model; every participant x session is one stream that
starts from `copy.deepcopy(model)` and `reset_state()`, and its windows are given one at a time in the worker's order (runs by
run number). The printed accuracy is in-sample for a package trained on the release: it shows that the ZIP runs, not how good
it is.

Needs: scripts/bootstrap.sh (the harness checkout under vendor/), the window file (`reproduce data --data-from-release`) and
the pinned `brain-bzh/reve-base` snapshot in the Hugging Face cache (`reproduce data` fetches it; or REVE_BASE_WEIGHTS=<path
to model.safetensors>). No network access is used. The networks are sized for a GPU: on a CPU with 4 threads a window took
7 s and the process peaked at 5.6 GB of memory (measured on 24 November 2026, 60 windows of 3 streams)."""
import argparse
import copy
import importlib.util
import os
import resource
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--windows", default=str(ROOT / "data/track2/official/proteus_windows_uv.npz"))
    ap.add_argument("--streams", type=int, default=0, help="only the first N participant x session streams (0: all 14)")
    ap.add_argument("--per-stream", type=int, default=0, help="only the first N windows of every stream (0: all)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (meta['device'], as the worker sets it)")
    ap.add_argument("--out", default="", help="write probabilities, predictions, labels and row indices to this .npz")
    a = ap.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "vendor/competition-main")]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from track2.deep_common import load, order_key, seg_session
    X, meta, ch, sf = load(a.windows)
    order, seg = order_key(meta), seg_session(meta)
    tmp = Path(tempfile.mkdtemp(prefix="pnpl-infer-"))
    try:
        zipfile.ZipFile(a.zip).extractall(tmp)
        spec = importlib.util.spec_from_file_location("pnpl_submission", tmp / "submission.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        t0 = time.time()
        model = mod.Solver.__new__(mod.Solver).load_model(dict(sfreq=sf, ch_names=ch, n_chans=len(ch), n_times=X.shape[-1],
                                                               n_classes=3, device=a.device, submission_dir=tmp))
        print(f"loaded {Path(a.zip).name} in {time.time() - t0:.1f} s on {a.device}", flush=True)
        rows, proba, last, c, n_streams, n_in = [], [], None, None, 0, 0
        t0 = time.time()
        for i in order:
            if seg[i] != last:
                if a.streams and n_streams == a.streams:
                    break
                c = copy.deepcopy(model)
                c.reset_state()
                last, n_streams, n_in = seg[i], n_streams + 1, 0
            if a.per_stream and n_in == a.per_stream:
                continue
            p = c.decision(X[i:i + 1])[0]                       # predict() returns the argmax of exactly this
            rows.append(int(i))
            proba.append(p)
            n_in += 1
        secs = time.time() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rows, proba = np.array(rows), np.array(proba)
    pred, y = model.classes[proba.argmax(1)], meta["y"][rows]
    assert np.isfinite(proba).all() and np.allclose(proba.sum(1), 1., atol=1e-6)
    print(f"{len(rows)} windows of {n_streams} streams in {secs:.1f} s ({1000 * secs / max(len(rows), 1):.0f} ms per window); "
          f"probabilities finite and normalised; accuracy on these windows {100 * float((pred == y).mean()):.2f}% "
          f"(in-sample for a package trained on the release); peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
    for s in dict.fromkeys(seg[rows].tolist()):
        m = seg[rows] == s
        print(f"  {s}: {int(m.sum())} windows, {int((pred[m] == y[m]).sum())} correct")
    if len(rows) == len(X):
        from track2.deep_common import cell_score
        print(f"cell-mean balanced accuracy over all released windows: {100 * cell_score(meta, np.ones(len(X), bool), pred[np.argsort(rows)])[0]:.2f}%")
    if a.out:
        np.savez(a.out, rows=rows, proba=proba, pred=pred, y=y)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
