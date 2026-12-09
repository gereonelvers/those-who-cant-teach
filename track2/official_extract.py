"""Extract every PROTEUS cue window through the organizer's neuralbench pipeline.

Run with the upstream worker stack (``.venv-official``, neuroai PR 300) and the
upstream harness checkout on ``sys.path``::

    .venv-official/bin/python track2/official_extract.py \
        --harness vendor/competition-main --task _motor_imagery_stream \
        --out data/track2/official/proteus_windows.npz

The task config's preprocessing (120 Hz, 0.1-75 Hz, notch, per-recording
RobustScaler, clamp 20) and window (1 s after the cue, 4 s) are used as is;
only the split is ignored: all windows are written with their subject,
session, task and run so we can build our own forward-session splits.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default=str(ROOT / "vendor/competition-main"))
    ap.add_argument("--data-dir", default=str(ROOT / "data/track2/official"))
    ap.add_argument("--task", default="_motor_imagery_stream")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out", default=str(ROOT / "data/track2/official/proteus_windows.npz"))
    args = ap.parse_args()

    sys.path.insert(0, args.harness)
    from benchmark_utils.nb_task import _quiet_neuro_logs, _task_data_config
    from neuralbench.data import Data
    _quiet_neuro_logs()

    cfg = _task_data_config("eeg", args.task, args.dataset, args.data_dir,
                            {"batch_size": 64, "num_workers": 0, "pin_memory": False,
                             "persistent_workers": False, "seed": 33})
    data = Data(**cfg)
    loaders = data.prepare()

    X, y, rows = [], [], []
    for split, loader in loaders.items():
        ds = loader.dataset
        trig = ds.triggers.reset_index(drop=True)
        for i in range(len(ds)):
            item = ds[i]
            X.append(np.asarray(item.data["neuro"], dtype=np.float32).squeeze(0)
                     if item.data["neuro"].ndim == 3 else np.asarray(item.data["neuro"], dtype=np.float32))
            y.append(int(np.asarray(item.data["target"]).reshape(-1).argmax()))
            r = trig.iloc[i]
            rows.append(dict(split=split, subject=str(r["subject"]), session=str(r.get("session")),
                             task=str(r.get("task")), run=str(r.get("run")), start=float(r["start"]),
                             code=int(r["code"]), timeline=str(r["timeline"])))
    neuro = loaders["test"].dataset.extractors["neuro"]
    ch_names = list(neuro._channels.keys())
    X = np.stack(X)
    assert all(row["code"] == lab for row, lab in zip(rows, y)), "target/code mismatch"
    meta = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    # Canonical row order: split, subject, session, task, run, cue onset. The loader's own order within
    # a split changed between installs (task name vs run number); the shipped models were trained on
    # this order, and every reports/track2/deep-probs-*.json row refers to it.
    rank = {"train": 0, "val": 1, "test": 2}
    o = np.lexsort((meta["start"], meta["run"].astype(int), meta["task"], meta["session"], meta["subject"],
                    np.array([rank[s] for s in meta["split"]])))
    X, y, meta = X[o], np.array(y)[o], {k: v[o] for k, v in meta.items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=X, y=np.array(y), ch_names=np.array(ch_names),
             sfreq=float(neuro.frequency), **meta)
    summary = dict(task=args.task, shape=list(X.shape), sfreq=float(neuro.frequency),
                   ch_names=ch_names, n_by_split={s: int((meta["split"] == s).sum())
                                                  for s in ("train", "val", "test")},
                   subjects_by_split={s: sorted(set(meta["subject"][meta["split"] == s]))
                                      for s in ("train", "val", "test")})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
