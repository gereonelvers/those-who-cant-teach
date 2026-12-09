"""Package checks of the upload candidate gated-v31 (= gated-v30 + the adaptive opening "agate", form A75, P04 exempt): the cloud side.

Nothing here builds or changes a package. One app of its own (pnpl-track2-v31-pkg), so that the spend of these checks is counted
apart. Four kinds of job, each one container on an A100 (40 GB requested; Modal does not always hold to it):

  rehearse   track2/modal_fullscale_rehearsal.py::rehearse UNCHANGED (the organizers' predict_streams, B = 1, a fresh copy per stream):
             the two full-scale rehearsals of gated-v31 (8 replicas, 21,240 windows; random permutation seed 0 and chronological) and
             one of gated-v30 in the same launch. Result: pnpl-track2-timing:/rehearsal/<zip>__<tag>.json.
  stress     track2/stress_test.py on the ZIP on the volume (27 cases). Result: /chain-v31pkg/stress__<zip>.json.
  pair       the same rehearsal function, one replica (2,655 windows, random permutation, seed 0), for several ZIPs ONE AFTER THE OTHER
             IN ONE CONTAINER (v31, v30, v30, v31): the time per window of two packages on the same node, which rehearsals in separate
             containers cannot give (15 November: the same ZIP at 111 and 164 ms on two nodes of one type).
             Result: /chain-v31pkg/pair__<tag>.json.
  agate      the check specific to v31, on the real ZIP as the worker loads it (Solver.load_model, device cuda), every stream through
             the organizers' predict_streams with a recording wrapper around StreamModel.decision (the wrapper reads, it changes
             nothing): per window the probabilities, the raw recognition gate and the person it was granted for, the heads' gate
             before and after the opening, the agreement statistic d, the opening s, the stream's person and the latch, the teacher's
             three stream posteriors. The same stream is run on the same weights with {"agate": None} (StreamModel(weights, meta,
             overrides=...), the package's own class). Checked in the container, per stream:
               - d against an independent re-computation from the recorded stream posteriors (mean pairwise Cohen kappa of the
                 running-sum-normalised decisions);  s against the documented rule re-implemented here from the recorded raw gate
                 and person (same person on every granted window, not exempt, window index >= t_min);  heads' gate after =
                 gate before * (1 - (1 - gmin) s);
               - no probability differs from the key-off run before the first window on which the opening acts (gate before > 0
                 and s > 0); a stream on which it never acts is bit-identical to the key-off run;
               - finite, rows sum to one, the in-session step never fell back.
             Stream kinds: "real" (a released session, recording order or one permutation), "rotated" (a real session with its
             channels rolled against the names: nobody's), "noise" (coloured Gaussian noise through a random mixing matrix),
             "surrogate" (a real session, every channel's phases randomised independently), "splice" (windows of one person followed
             by windows of another). Extra passes: "prefix" (the first k windows alone and with another tail: must equal the first k
             rows of the full run: causal) and "sequence" (several streams through ONE predict_streams call against each alone:
             nothing passes from stream to stream). Result: /chain-v31pkg/agate__<label>.json.

  v30eq      the built gated-v30 (its own file and weights) against the built gated-v31 with the key off and as built, bit for bit, on
             streams other than the Mac's own check used (v31-built-equivalence.json). Result: /chain-v31pkg/v30eq__<label>.json.

One cloud-side orchestrator fans the jobs out, skips every job whose result file is on the volume, and records its calls on the volume
(/chain-v31pkg/state-<run>.json) so that a second launch with the same --run re-attaches instead of queueing a job twice.

  .venv/bin/python -m track2.chain_v31pkg_run jobs                  # -> .cache/track2/chain-v31pkg/jobs.json
  modal run --detach track2/chain_v31pkg_modal.py::main --jobs @.cache/track2/chain-v31pkg/jobs.json --run v31pkg

Only modal and the standard library are imported at module level; remote functions return plain Python types.
"""

import json
import time
from pathlib import Path

import modal

from track2 import modal_fullscale_rehearsal as mf
from track2 import modal_stress_test as ms

app = modal.App("pnpl-track2-v31-pkg")
vol = mf.vol                       # pnpl-track2-timing
STATE = "/vol/chain-v31pkg"
GPU = "A100-40GB"


def _result(job):
    k = job["kind"]
    if k == "rehearse":
        return f"/vol/rehearsal/{job['name']}__{job['tag']}.json"
    if k == "stress":
        return f"{STATE}/stress__{job['name']}.json"
    if k == "pair":
        return f"{STATE}/pair__{job['tag']}.json"
    if k == "v30eq":
        return f"{STATE}/v30eq__{job['label']}.json"
    return f"{STATE}/agate__{job['label']}.json"


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def rehearse_job(name, reps, order_mode, order_seed, cfg, tag):
    """modal_fullscale_rehearsal.rehearse unchanged; the result goes to /vol/rehearsal/<name>__<tag>.json. Returns a short summary."""
    r = mf.rehearse.local(name, reps, -1, 0.0, 0.0, 0, order_mode, order_seed, cfg, tag)
    return {k: r[k] for k in ("name", "gpu", "reps", "windows", "total_s", "ms_per_window", "final_tier", "order_mode", "order_seed")}


@app.function(image=ms.image.add_local_python_source("track2"), gpu=GPU, timeout=3600, cpu=8, memory=32768, volumes={"/vol": vol})
def stress_job(name):
    """track2/stress_test.py on /vol/<name>.zip, device cuda; the result goes to /vol/chain-v31pkg/stress__<name>.json."""
    import os
    import subprocess
    Path("/repo/reports/track2").mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "/repo/track2/stress_test.py", f"/vol/{name}.zip"], check=True)
    res = json.loads(Path("/repo/reports/track2/stress-test.json").read_text())
    os.makedirs(STATE, exist_ok=True)
    with open(f"{STATE}/stress__{name}.json", "w") as f:
        json.dump(res, f)
    vol.commit()
    return {k: [len(rows), sum(bool(r.get("ok") and r.get("valid")) for r in rows.values())] for k, rows in res.items()}


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=3 * 3600, cpu=8, memory=49152, volumes={"/vol": vol})
def pair_job(names, tag, reps=1, order_mode="shuffle", order_seed=0):
    """The unchanged rehearsal function for each ZIP of `names` in turn, in this one container. Returns and writes the runs."""
    import gc
    import hashlib
    import os

    import torch
    runs = []
    for i, name in enumerate(names):
        r = mf.rehearse.local(name, reps, -1, 0.0, 0.0, 0, order_mode, order_seed, None, None)
        ms_streams = sorted(s["ms"] for s in r["streams"])
        runs.append(dict(position=i, name=name, gpu=r["gpu"], windows=r["windows"], total_s=r["total_s"], load_s=r["load_s"], ms_per_window=r["ms_per_window"],
                         ms_per_window_without_load=round(1000 * (r["total_s"] - r["load_s"]) / r["windows"], 1), ms_stream_median=ms_streams[len(ms_streams) // 2],
                         final_tier=r["final_tier"], dropped=r["dropped"], pred_first=r["pred_first"], order_first=r["order_first"],
                         sha256=hashlib.sha256(open(f"/vol/{name}.zip", "rb").read()).hexdigest()))
        print(json.dumps({k: v for k, v in runs[-1].items() if k not in ("pred_first", "order_first")}), flush=True)
        del r
        gc.collect()
        torch.cuda.empty_cache()
    out = dict(tag=tag, names=list(names), reps=reps, order_mode=order_mode, order_seed=order_seed, runs=runs)
    os.makedirs(STATE, exist_ok=True)
    with open(f"{STATE}/pair__{tag}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return {k: v for k, v in out.items() if k != "runs"} | {"ms_per_window": [[r["name"], r["ms_per_window"]] for r in runs]}


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=2 * 3600, cpu=8, memory=32768, volumes={"/vol": vol})
def agate_job(label, streams, name="pnpl-proteus-gated-v31", override=None):
    """The v31-specific check on the real ZIP (module docstring, "agate"). `streams`: list of stream specifications.
    override (a dict merged into the package's own "agate" key, e.g. other thresholds lo / hi): the key-on model is then NOT the
    package as built but the package's weights and class with that key (StreamModel(weights, meta, overrides=...)); used once, to
    exercise the ramp 0 < s < 1 with the gate open, which no released stream reaches in the package as built (in-sample
    agreement 0.47 to 0.91 against hi = 0.272)."""
    import hashlib
    import importlib.util
    import os
    import sys
    import tempfile
    import zipfile

    import numpy as np
    import torch
    sys.path.insert(0, "/harness")
    from benchmark_utils.streaming import predict_streams

    zp = f"/vol/{name}.zip"
    sha = hashlib.sha256(open(zp, "rb").read()).hexdigest()
    tmp = Path(tempfile.mkdtemp())
    zipfile.ZipFile(zp).extractall(tmp)
    d = np.load(mf.DATA_REMOTE)
    X, y = d["X"], d["y"]
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    ses = d["session"].astype(str)
    chrono = np.lexsort((d["start"], d["run"].astype(int), d["session"], d["subject"]))
    spec = importlib.util.spec_from_file_location("pnpl_v31pkg_submission", tmp / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = dict(sfreq=120., n_classes=3, device="cuda", ch_names=[str(c) for c in d["ch_names"]], n_chans=41, n_times=480, submission_dir=tmp)
    on = mod.Solver.__new__(mod.Solver).load_model(meta)                    # the package as the worker loads it
    with np.load(tmp / "weights.npz", allow_pickle=False) as w:
        W = {k: w[k] for k in w.files}
    off = mod.StreamModel(W, meta, overrides={"agate": None})              # the same weights, the key off
    if override:
        on = mod.StreamModel(W, meta, overrides={"agate": {**dict(on.cfg["agate"]), **override}})
    people = [str(q).split("/")[-1] for q in on.cfg["people"]]
    ag = dict(on.cfg["agate"])
    exempt = [int(i) for i in ag.get("exempt") or []]
    lo, hi, gmin, t_min, c = float(ag["lo"]), float(ag["hi"]), float(ag["gmin"]), int(ag["t_min"]), float(ag.get("c", 0.))
    assert on.agate is not None and off.agate is None and off.cfg.get("agate") is None
    budget_off = bool(getattr(on.budget, "off", False))

    # ---- the recording wrapper (reads only)
    REC = []
    o_dec = mod.StreamModel.decision

    def decision(self, Xb):
        co = self.co
        t0, n0 = int(co.t), len(getattr(co, "ag_d", []) or [])
        p = o_dec(self, Xb)
        co = self.co
        stepped = int(co.t) == t0 + 1
        r = dict(p=np.asarray(p, np.float64)[0].copy(), stepped=stepped, ins_fail=bool(self._ins_fail), known=float(self._known),
                 known_id=(None if (self._known_id is None or not self._known > 0) else int(self._known_id)), model=id(self))
        if stepped:
            r["g_pre"] = float(np.clip((co.gsum / co.t - co.g_lo) / co.g_width, 0., 1.))
            r["g"] = float(co.Gt[-1])
        if co.ag is not None:
            r["ag_new"] = len(co.ag_d) == n0 + 1
            if r["ag_new"]:
                r["d"], r["s"] = co.ag_d[-1], float(co.ag_s[-1])
                r["ts"] = None if self._tstreams is None else np.asarray([np.asarray(v, np.float64).reshape(-1) for v in self._tstreams])
            r["ag_id"], r["ag_mixed"] = co.ag_id, bool(co.ag_mixed)
        REC.append(r)
        return p
    mod.StreamModel.decision = decision

    def run(model, segs):
        """segs: [(stream id, windows array)] through ONE predict_streams call. Returns {stream id: [records]}."""
        del REC[:]

        def loader():
            for sid, Xs in segs:
                for j in range(len(Xs)):
                    yield (torch.as_tensor(Xs[j:j + 1]).to("cuda"), np.zeros(1, np.int64), dict(stream_id=np.array([sid]), record_id=np.array([f"{sid}|w{j}"]), onset=np.array([float(j)])))
        predict_streams(model, loader())
        out, k = {}, 0
        for sid, Xs in segs:
            out[sid] = REC[k:k + len(Xs)]
            assert len({r["model"] for r in out[sid]}) == 1 and out[sid][0]["model"] != id(model)       # a fresh copy per stream, never the loaded model
            k += len(Xs)
        return out

    # ---- inputs
    def rows_of(person, session, order="recording", seed=20261116):
        r = chrono[(subj[chrono] == person) & (ses[chrono] == str(session))]
        return r if order == "recording" else r[np.random.default_rng(seed).permutation(len(r))]

    def windows(s):
        k = s["kind"]
        if k == "real":
            r = rows_of(s["person"], s["session"], s.get("order", "recording"))
            return X[r], y[r]
        if k == "rotated":
            r = rows_of(s["person"], s["session"])
            return np.roll(X[r], int(s["rotate"]), axis=1), None
        if k == "surrogate":            # every channel's phases randomised independently: each channel keeps its spectrum, the channels lose what they share
            r = rows_of(s["person"], s["session"])
            rng = np.random.default_rng(int(s.get("seed", 1)))
            F = np.fft.rfft(X[r].astype(np.float64), axis=-1)
            ph = np.exp(2j * np.pi * rng.random(F.shape))
            ph[..., 0] = 1.
            return np.fft.irfft(np.abs(F) * ph, n=X.shape[-1], axis=-1).astype(np.float32), None
        if k == "noise":                # AR(1) sources through a random mixing matrix, at the released data's overall scale
            rng = np.random.default_rng(int(s.get("seed", 2)))
            n = int(s.get("n", 189))
            z = rng.standard_normal((n, X.shape[1], X.shape[2] + 200))
            for t in range(1, z.shape[-1]):
                z[..., t] += 0.95 * z[..., t - 1]
            A = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))[0] * np.exp(0.5 * rng.standard_normal(X.shape[1]))
            v = np.einsum("ij,njt->nit", A, z[..., 200:])
            return (v * (float(X[:400].std()) / v.std())).astype(np.float32), None
        if k == "splice":
            parts = [X[rows_of(p_, s_)[:int(n_)]] for p_, s_, n_ in s["parts"]]
            return np.concatenate(parts), None
        raise ValueError(k)

    def kappa_d(ts):
        """Independent re-computation of the statistic: [d after each window] from the list of (3 x K) stream posteriors."""
        out, dec, run_sum = [], [], None
        for P in ts:
            P = np.maximum(np.asarray(P, np.float64), 1e-9)
            P = P / P.sum(1, keepdims=True)
            run_sum = P.copy() if run_sum is None else run_sum + P
            dec.append((P / run_sum).argmax(1))
            D = np.array(dec)
            n, K, ks, m = len(D), P.shape[1], 0., 0
            for a in range(D.shape[1]):
                for b in range(a + 1, D.shape[1]):
                    po = float((D[:, a] == D[:, b]).mean())
                    pe = float(sum((D[:, a] == q).mean() * (D[:, b] == q).mean() for q in range(K)))
                    ks += (po - pe) / max(1. - pe, 1e-9)
                    m += 1
            out.append(ks / m)
        return out

    def analyse(s, ron, roff, yy):
        """One stream: the key-on records (and key-off records) -> plain summary with the checks."""
        P = np.array([r["p"] for r in ron])
        n = len(P)
        e = dict(id=s["id"], kind=s["kind"], windows=n, finite=bool(np.isfinite(P).all()), max_row_sum_error=float(np.abs(P.sum(1) - 1.).max()),
                 ins_fail_any=bool(any(r["ins_fail"] for r in ron)), windows_reaching_the_heads=int(sum(r["stepped"] for r in ron)))
        known = np.array([r["known"] for r in ron])
        e["raw_gate"] = dict(windows_open=int((known > 0).sum()), mean=round(float(known.mean()), 4), first_open=(int(np.flatnonzero(known > 0)[0]) if (known > 0).any() else None),
                             granted_for={people[k]: int(sum(r["known_id"] == k for r in ron)) for k in sorted({r["known_id"] for r in ron if r["known_id"] is not None})},
                             open_without_a_person=int(sum(r["known"] > 0 and r["known_id"] is None for r in ron)))
        last = ron[-1]
        e["stream_person"] = None if last.get("ag_id") is None else people[last["ag_id"]]
        e["latched_off_more_than_one_or_none_named"] = bool(last.get("ag_mixed"))
        # the heads' window index t of each record that reached the heads (the opening's t)
        st = [r for r in ron if r["stepped"]]
        ok_stat = all(r.get("ag_new") for r in st) and not any(r.get("ag_new") for r in ron if not r["stepped"])
        st = [r for r in st if r.get("ag_new")]
        dd = np.array([np.nan if r["d"] is None else r["d"] for r in st], float)
        ss = np.array([r["s"] for r in st])
        gp, gg = np.array([r["g_pre"] for r in st]), np.array([r["g"] for r in st])
        # (1) d re-computed independently (windows whose posteriors were unusable are skipped by the package: d None)
        use = [i for i, r in enumerate(st) if r["d"] is not None]
        d_ref = kappa_d([st[i]["ts"] for i in use]) if use else []
        e["d_max_abs_diff_to_recomputation"] = float(np.max(np.abs(dd[use] - np.array(d_ref)))) if use else None
        e["statistic_windows"], e["windows_without_usable_posteriors"] = len(use), int(len(st) - len(use))
        # (2) s by the documented rule, from the recorded raw gate and person
        s_ref, pid, mixed = [], None, False
        for t, r in enumerate(st):
            if r["known"] > 0:
                if r["known_id"] is None:
                    mixed = True
                elif pid is None:
                    pid = r["known_id"]
                elif r["known_id"] != pid:
                    mixed = True
            allowed = pid is not None and not mixed and pid not in exempt
            s_ref.append(0. if (r["d"] is None or t < t_min or not allowed) else float(np.clip((r["d"] - c / np.sqrt(t + 1.) - lo) / (hi - lo), 0., 1.)))
        s_ref = np.array(s_ref)
        e["s_max_abs_diff_to_rule"] = float(np.abs(ss - s_ref).max()) if len(st) else None
        e["rule_person"], e["rule_latched"] = (None if pid is None else people[pid]), mixed
        # (3) heads' gate after = before * (1 - (1 - gmin) s)
        e["gate_max_abs_diff_to_formula"] = float(np.abs(gg - gp * (1. - (1. - gmin) * ss)).max()) if len(st) else None
        acted = (gp > 0) & (ss > 0)
        e["windows_on_the_ramp_with_the_gate_open"] = int(((gp > 0) & (ss > 0) & (ss < 1)).sum())
        e["opening"] = dict(windows_acted=int(acted.sum()), first_window_acted=(int(np.flatnonzero(acted)[0]) if acted.any() else None), windows_s_positive=int((ss > 0).sum()),
                            windows_s_positive_before_t_min=int((ss[:t_min] > 0).sum()), s_mean_from_t_min=(round(float(ss[t_min:].mean()), 4) if len(ss) > t_min else None),
                            d_range_from_t_min=([round(float(np.nanmin(dd[t_min:])), 4), round(float(np.nanmax(dd[t_min:])), 4)] if len(dd) > t_min and np.isfinite(dd[t_min:]).any() else None),
                            gate_before_mean_from_t_min=(round(float(gp[t_min:].mean()), 4) if len(gp) > t_min else None), gate_after_mean_from_t_min=(round(float(gg[t_min:].mean()), 4) if len(gg) > t_min else None),
                            gate_before_open_windows=int((gp > 0).sum()), gate_after_min_ratio=(round(float((gg[gp > 0] / gp[gp > 0]).min()), 4) if (gp > 0).any() else None))
        e["statistic_updated_exactly_on_the_windows_that_reach_the_heads"] = bool(ok_stat)
        # (4) against the key-off run of the same stream
        if roff is not None:
            Q = np.array([r["p"] for r in roff])
            diff = np.flatnonzero((P != Q).any(1))
            first_acted = None
            if acted.any():             # position in the stream of the first heads' window on which the opening acted
                idx = [i for i, r in enumerate(ron) if r["stepped"] and r.get("ag_new")]
                first_acted = idx[int(np.flatnonzero(acted)[0])]
            e["against_key_off"] = dict(bit_identical=bool(len(diff) == 0), first_window_that_differs=(int(diff[0]) if len(diff) else None), first_window_opening_acted=first_acted,
                                        windows_that_differ=int(len(diff)), max_abs_change=float(np.abs(P - Q).max()), decisions_changed=int((P.argmax(1) != Q.argmax(1)).sum()),
                                        raw_gate_equal=bool(np.array_equal(known, np.array([r["known"] for r in roff]))), key_off_finite=bool(np.isfinite(Q).all()),
                                        key_off_ins_fail_any=bool(any(r["ins_fail"] for r in roff)),
                                        nothing_differs_before_the_opening_acts=bool(len(diff) == 0 or (first_acted is not None and diff[0] >= first_acted)))
            if yy is not None:
                e["in_sample_accuracy"] = dict(key_on=round(float((P.argmax(1) == yy).mean()), 4), key_off=round(float((Q.argmax(1) == yy).mean()), 4))
        tol = 1e-12
        e["checks"] = dict(finite=e["finite"] and e["max_row_sum_error"] < 1e-9, statistic=e["d_max_abs_diff_to_recomputation"] is None or e["d_max_abs_diff_to_recomputation"] < 1e-9,
                           rule=e["s_max_abs_diff_to_rule"] is None or e["s_max_abs_diff_to_rule"] <= tol, gate_formula=e["gate_max_abs_diff_to_formula"] is None or e["gate_max_abs_diff_to_formula"] <= tol,
                           not_before_t_min=e["opening"]["windows_s_positive_before_t_min"] == 0, statistic_windows=bool(ok_stat),
                           key_off=roff is None or e["against_key_off"]["nothing_differs_before_the_opening_acts"])
        return e, P

    out = dict(label=label, zip=name, sha256=sha, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), people=people, agate=ag, exempt=[people[i] for i in exempt],
               inference_budget_off=budget_off, override=override, as_built=not override, streams=[], prefix=[], sequence=[])
    full = {}
    with torch.inference_mode():
        for s in streams:
            if s["kind"] in ("prefix", "sequence"):
                continue
            Xs, yy = windows(s)
            ron = run(on, [(s["id"], Xs)])[s["id"]]
            roff = run(off, [(s["id"], Xs)])[s["id"]]
            e, P = analyse(s, ron, roff, yy)
            e["spec"] = {k: v for k, v in s.items() if k != "id"}
            full[s["id"]] = (Xs, P)
            out["streams"].append(e)
            print(json.dumps({k: e[k] for k in ("id", "windows", "stream_person", "opening", "against_key_off", "checks") if k in e})[:900], flush=True)
        for s in streams:
            if s["kind"] == "prefix":       # the first k windows alone, and with another tail: equal to the first k rows of the full run
                Xs, P = full[s["of"]]
                for k in s["lengths"]:
                    r = run(on, [(f"{s['of']}|first{k}", Xs[:k])])[f"{s['of']}|first{k}"]
                    Pk = np.array([q["p"] for q in r])
                    out["prefix"].append(dict(of=s["of"], first=int(k), tail="none", bit_identical=bool(np.array_equal(Pk, P[:k])), max_abs_diff=float(np.abs(Pk - P[:k]).max())))
                k = int(s.get("swap_at", 60))
                other, _ = windows(dict(kind="real", person=s.get("tail_person", "P04"), session=s.get("tail_session", "2")))
                Xt = np.concatenate([Xs[:k], other[:len(Xs) - k]])
                sid = f"{s['of']}|tail-swapped-at-{k}"
                r = run(on, [(sid, Xt)])[sid]
                Pk = np.array([q["p"] for q in r])
                e, _ = analyse(dict(id=sid, kind="tail"), r, None, None)
                out["prefix"].append(dict(of=s["of"], first=k, tail=f"{s.get('tail_person', 'P04')} session {s.get('tail_session', '2')}", bit_identical=bool(np.array_equal(Pk[:k], P[:k])),
                                          max_abs_diff=float(np.abs(Pk[:k] - P[:k]).max()), tail_changes_later_rows=bool(not np.array_equal(Pk[k:], P[k:len(Pk)])),
                                          stream_person=e["stream_person"], latched_off=e["latched_off_more_than_one_or_none_named"], opening=e["opening"], raw_gate=e["raw_gate"], checks=e["checks"], finite=e["finite"]))
                print(json.dumps(out["prefix"][-1])[:600], flush=True)
            if s["kind"] == "sequence":     # several streams through one predict_streams call: each equal to the stream alone
                segs = [(f"seq{i}|{sid}", full[sid][0]) for i, sid in enumerate(s["of"])]
                R = run(on, segs)
                for (qid, _), sid in zip(segs, s["of"]):
                    Pq = np.array([q["p"] for q in R[qid]])
                    out["sequence"].append(dict(stream=sid, position=qid.split("|")[0], bit_identical_to_alone=bool(np.array_equal(Pq, full[sid][1])), max_abs_diff=float(np.abs(Pq - full[sid][1]).max()),
                                                stream_person=(None if R[qid][-1].get("ag_id") is None else people[R[qid][-1]["ag_id"]]), windows_opened=int(sum(q.get("s", 0.) > 0 for q in R[qid]))))
                    print(json.dumps(out["sequence"][-1]), flush=True)
    os.makedirs(STATE, exist_ok=True)
    with open(f"{STATE}/agate__{label}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return dict(label=label, streams=len(out["streams"]), checks_failed=[e["id"] for e in out["streams"] if not all(e["checks"].values())])


@app.function(image=mf.image.add_local_python_source("track2"), gpu=GPU, timeout=2 * 3600, cpu=8, memory=49152, volumes={"/vol": vol})
def v30eq_job(label, streams, new="pnpl-proteus-gated-v31", old="pnpl-proteus-gated-v30"):
    """The built `old` ZIP as it is (its own submission.py, its weights) against the built `new` ZIP (a) with the key agate
    switched off (StreamModel(weights, meta, overrides={"agate": None}) of the new ZIP's own class) and (b) as built, on the
    same streams through the organizers' predict_streams, probabilities compared bit for bit. Claimed (request R39): (a) is
    bit-identical on every stream; (b) is bit-identical on every stream recognised as an exempt person and on every
    unrecognised stream, and differs on the others from the first window on which the opening acts and not before.
    streams: [{"id", "kind": "real" | "rotated" | "noise", ...}] as in agate_job. Result: /vol/chain-v31pkg/v30eq__<label>.json."""
    import hashlib
    import importlib.util
    import os
    import sys
    import tempfile
    import zipfile

    import numpy as np
    import torch
    sys.path.insert(0, "/harness")
    from benchmark_utils.streaming import predict_streams

    d = np.load(mf.DATA_REMOTE)
    X, y = d["X"], d["y"]
    subj = np.array([s.split("/")[-1] for s in d["subject"]])
    ses = d["session"].astype(str)
    chrono = np.lexsort((d["start"], d["run"].astype(int), d["session"], d["subject"]))
    REC = []
    models, sha = {}, {}
    for tag, zname in (("old", old), ("new", new)):
        zp = f"/vol/{zname}.zip"
        sha[tag] = hashlib.sha256(open(zp, "rb").read()).hexdigest()
        tmp = Path(tempfile.mkdtemp())
        zipfile.ZipFile(zp).extractall(tmp)
        meta = dict(sfreq=120., n_classes=3, device="cuda", ch_names=[str(c) for c in d["ch_names"]], n_chans=41, n_times=480, submission_dir=tmp)
        spec = importlib.util.spec_from_file_location("pnpl_v31pkg_eq_" + tag, tmp / "submission.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        models[tag] = mod.Solver.__new__(mod.Solver).load_model(meta)
        if tag == "new":
            with np.load(tmp / "weights.npz", allow_pickle=False) as w:
                models["new, agate off"] = mod.StreamModel({k: w[k] for k in w.files}, meta, overrides={"agate": None})
            people = [str(q).split("/")[-1] for q in models[tag].cfg["people"]]
            exempt = [people[i] for i in models[tag].cfg["agate"].get("exempt") or []]

        def wrap(o_dec):
            def decision(self, Xb):
                p = o_dec(self, Xb)
                co = self.co
                acted = None
                if getattr(co, "ag", None) is not None and co.ag_s:
                    acted = bool(co.ag_s[-1] > 0 and co.Gt and co.Gt[-1] > 0)
                REC.append(dict(p=np.asarray(p, np.float64)[0].copy(), known=float(self._known), acted=acted, ins_fail=bool(self._ins_fail),
                                person=(None if getattr(co, "ag_id", None) is None else int(co.ag_id))))
                return p
            return decision
        mod.StreamModel.decision = wrap(mod.StreamModel.decision)
    assert models["old"].cfg.get("agate") is None and models["new"].agate is not None and models["new, agate off"].agate is None

    def rows_of(person, session, order="recording", seed=20261117):
        r = chrono[(subj[chrono] == person) & (ses[chrono] == str(session))]
        return r if order == "recording" else r[np.random.default_rng(seed).permutation(len(r))]

    def windows(s):
        if s["kind"] == "real":
            r = rows_of(s["person"], s["session"], s.get("order", "recording"))
            return X[r], y[r]
        if s["kind"] == "rotated":
            return np.roll(X[rows_of(s["person"], s["session"])], int(s["rotate"]), axis=1), None
        rng = np.random.default_rng(int(s.get("seed", 5)))
        z = rng.standard_normal((int(s.get("n", 189)), X.shape[1], X.shape[2] + 200))
        for t in range(1, z.shape[-1]):
            z[..., t] += 0.95 * z[..., t - 1]
        A = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))[0] * np.exp(0.5 * rng.standard_normal(X.shape[1]))
        v = np.einsum("ij,njt->nit", A, z[..., 200:])
        return (v * (float(X[:400].std()) / v.std())).astype(np.float32), None

    def run(model, sid, Xs):
        del REC[:]

        def loader():
            for j in range(len(Xs)):
                yield (torch.as_tensor(Xs[j:j + 1]).to("cuda"), np.zeros(1, np.int64), dict(stream_id=np.array([sid]), record_id=np.array([f"{sid}|w{j}"]), onset=np.array([float(j)])))
        predict_streams(model, loader())
        return list(REC)

    out = dict(label=label, old=old, new=new, sha256=sha, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), exempt=exempt, streams=[])
    with torch.inference_mode():
        for s in streams:
            Xs, yy = windows(s)
            R = {tag: run(m, s["id"], Xs) for tag, m in models.items()}
            P = {tag: np.array([r["p"] for r in v]) for tag, v in R.items()}
            acted = [i for i, r in enumerate(R["new"]) if r["acted"]]
            diff = np.flatnonzero((P["old"] != P["new"]).any(1))
            known = np.array([r["known"] for r in R["new"]])
            person = R["new"][-1]["person"]
            e = dict(id=s["id"], spec={k: v for k, v in s.items() if k != "id"}, windows=int(len(Xs)), finite=bool(all(np.isfinite(p).all() for p in P.values())),
                     ins_fail_any={tag: bool(any(r["ins_fail"] for r in v)) for tag, v in R.items()}, raw_gate_open_windows=int((known > 0).sum()),
                     stream_person=(None if person is None else people[person]),
                     key_off=dict(bit_identical=bool(np.array_equal(P["old"], P["new, agate off"])), max_abs_diff=float(np.abs(P["old"] - P["new, agate off"]).max()),
                                  decisions_equal=bool((P["old"].argmax(1) == P["new, agate off"].argmax(1)).all())),
                     as_built=dict(bit_identical=bool(len(diff) == 0), first_window_that_differs=(int(diff[0]) if len(diff) else None), first_window_opening_acted=(acted[0] if acted else None),
                                   windows_opening_acted=len(acted), windows_that_differ=int(len(diff)), max_abs_change=float(np.abs(P["old"] - P["new"]).max()),
                                   decisions_changed=int((P["old"].argmax(1) != P["new"].argmax(1)).sum()),
                                   nothing_differs_before_the_opening_acts=bool(len(diff) == 0 or (bool(acted) and diff[0] >= acted[0]))))
            if yy is not None:
                e["accuracy_in_sample"] = {tag: round(float((p.argmax(1) == yy).mean()), 4) for tag, p in P.items()}
            out["streams"].append(e)
            print(json.dumps(e)[:700], flush=True)
    os.makedirs(STATE, exist_ok=True)
    with open(f"{STATE}/v30eq__{label}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return dict(label=label, streams=len(out["streams"]), key_off_all_bit_identical=all(e["key_off"]["bit_identical"] for e in out["streams"]))


@app.function(image=modal.Image.debian_slim(python_version="3.13").add_local_python_source("track2"), timeout=8 * 3600, cpu=1, retries=2, volumes={"/vol": vol})
def orchestrate(jobs, run):
    """Fan the jobs out and wait. Returns {"done", "skipped", "no_zip", "failed"} (lists of job labels)."""
    import os
    say = lambda s: print(f"[v31pkg {time.strftime('%H:%M:%S')}] {s}", flush=True)
    vol.reload()
    path = f"{STATE}/state-{run}.json"
    state = json.load(open(path)) if os.path.exists(path) else {}
    out = dict(done=[], skipped=[], no_zip=[], failed=[])
    calls = []
    for j in jobs:
        k = j["kind"]
        label = f"{k} " + (f"{j['name']} {j['tag']}" if k == "rehearse" else j["name"] if k == "stress" else j["tag"] if k == "pair" else j["label"])
        zips = j["names"] if k == "pair" else [j["new"], j["old"]] if k == "v30eq" else [j.get("name", "pnpl-proteus-gated-v31")]
        if not all(os.path.exists(f"/vol/{z}.zip") for z in zips):
            out["no_zip"].append(label)
            say(f"NO ZIP {label}")
            continue
        if os.path.exists(_result(j)):
            out["skipped"].append(label)
            continue
        key = json.dumps(j, sort_keys=True)
        if key in state:
            c = modal.FunctionCall.from_id(state[key])
        elif k == "rehearse":
            c = rehearse_job.spawn(j["name"], j.get("reps", 1), j.get("order_mode", "chrono"), j.get("order_seed", 0), j.get("cfg"), j["tag"])
        elif k == "stress":
            c = stress_job.spawn(j["name"])
        elif k == "pair":
            c = pair_job.spawn(j["names"], j["tag"], j.get("reps", 1), j.get("order_mode", "shuffle"), j.get("order_seed", 0))
        elif k == "v30eq":
            c = v30eq_job.spawn(j["label"], j["streams"], j["new"], j["old"])
        else:
            c = agate_job.spawn(j["label"], j["streams"], j.get("name", "pnpl-proteus-gated-v31"), j.get("override"))
        state[key] = c.object_id
        calls.append((label, j, c))
    os.makedirs(STATE, exist_ok=True)
    json.dump(state, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    vol.commit()
    say(f"{len(calls)} jobs queued or re-attached, {len(out['skipped'])} already done, {len(out['no_zip'])} without a ZIP")
    for label, j, c in calls:
        try:
            say(f"{label}: {str(c.get())[:300]}")
            out["done"].append(label)
        except Exception as e:
            vol.reload()
            if os.path.exists(_result(j)):
                out["done"].append(label)
                say(f"{label}: call failed ({e!r}) but the result exists"[:400])
            else:
                out["failed"].append(label)
                say(f"FAILED {label}: {e!r}"[:600])
    say(f"finished: {len(out['done'])} done, {len(out['failed'])} failed")
    return out


@app.local_entrypoint()
def main(jobs: str, run: str = ""):
    """Detached: modal run --detach track2/chain_v31pkg_modal.py::main --jobs @<file> [--run <name of an earlier launch>]"""
    J = json.loads(Path(jobs[1:]).read_text() if jobs.startswith("@") else jobs)
    run = run or time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    call = orchestrate.spawn(J, run)
    print("orchestrator call", call.object_id, len(J), "jobs, run", run, flush=True)
