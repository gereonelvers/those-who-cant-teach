"""Bed 3: candidate data sets for a many-people test bed in the PROTEUS regime for the WHOLE chain (teacher -> in-session learner -> final answer).

Every bed is one file `bed.npz` in the teacher's input space (41 PROTEUS channels, 120 Hz, 480 samples, microvolts, the organizer preprocessing of
track2/pretrain_prep.py) plus `meta.json`:
    X float16 (n, 41, 480) | y class | subj person | sess session | order recording order inside the stream | run run id inside the stream |
    rtype run type (what "grouped by task" groups by)
One STREAM = person x session.

Beds (name: source, classes, runs):
  phLR    PhysionetMI, the six left / right fist runs (3, 7, 11 executed; 4, 8, 12 imagined): left / right / rest.  THREE classes in EVERY run, two
          run types (executed, imagined), as PROTEUS has three cues in every run and two interfaces.  Rest is the period between two cues.
  phFF    PhysionetMI, the six fists / feet runs (5, 9, 13 executed; 6, 10, 14 imagined): both fists / both feet / rest.
  ph5     PhysionetMI, all twelve task runs: left / right / fists / feet / rest (the class set depends on the run: rest + two of the four)
  phim5   PhysionetMI, the six imagined runs only (= the windows of the shipped corpus, pnpl-track2-pretrain:/corpus/physionet): five classes
  wang5   Wang 2022 (ds004148; the shipped corpus files): eyes closed / eyes open / arithmetic / memory / music; one five-minute BLOCK per class
          and session (20 windows per block), three sessions per person.  Class = block.
  stg4    Stieger 2021 (t2-anatomy's files, pnpl-track2-anatomy:/corpus2/corpus/stieger2021): right / left / both hands / rest, four sessions per
          person, at most 800 windows per person drawn evenly over session x class; three task types (LR: right / left only, UD: both / rest
          only, 2D: all four), runs = contiguous stretches of one task type.
In the PhysionetMI beds rest is thinned to the size of the other classes (it is every second trial): per run the evenly spaced `m` of its rest
windows, m = (number of cue windows of the run) / rest_div.

fetch_physionet(subject)   one person from the publisher through MOABB's loader and the functions that prepared the shipped corpus, WITH the run
                           of every window and the executed runs; the imagined windows are checked against the shipped corpus file by build().
"""
import json
import os

import numpy as np

PH_HAND = {3: 0, 7: 0, 11: 0, 4: 1, 8: 1, 12: 1}          # run -> 0 executed, 1 imagined
PH_FEET = {5: 0, 9: 0, 13: 0, 6: 1, 10: 1, 14: 1}
BEDS = {
    "phLR": dict(src="physx", classes=["left fist", "right fist", "rest"], shared={"dreyer2023": {0: 0, 1: 1}, "lee2019": {0: 0, 1: 1}}, exclude=["physionet"]),
    "phFF": dict(src="physx", classes=["both fists", "both feet", "rest"], shared={"bnci2015004": {0: 0, 4: 1}}, exclude=["physionet"]),
    "ph5": dict(src="physx", classes=["left fist", "right fist", "both fists", "both feet", "rest"], shared={"dreyer2023": {0: 0, 1: 1}, "lee2019": {0: 0, 1: 1}, "bnci2015004": {4: 3}}, exclude=["physionet"]),
    "phim5": dict(src="physx", classes=["left fist", "right fist", "both fists", "both feet", "rest"], shared={"dreyer2023": {0: 0, 1: 1}, "lee2019": {0: 0, 1: 1}, "bnci2015004": {4: 3}}, exclude=["physionet"]),
    "wang5": dict(src="wang", classes=["eyes closed", "eyes open", "arithmetic", "memory", "music"], shared={}, exclude=["wang2022"]),
    "stg4": dict(src="stieger", classes=["right hand", "left hand", "both hands", "rest"], shared={"dreyer2023": {0: 1, 1: 0}, "lee2019": {0: 1, 1: 0}, "physionet": {0: 1, 1: 0, 2: 2, 4: 3}}, exclude=[]),
}


def fetch_physionet(subject):
    """-> dict(X float16 (n, 41, 480), lab (0 rest, 1 T1, 2 T2), run (3..14), order, real, n_src) for the twelve task runs, recording order."""
    import mne
    from moabb.datasets import PhysionetMI
    from track2.pretrain_prep import cut, mapping, preprocess, starts_for
    mne.set_log_level("ERROR")
    ds = PhysionetMI(imagined=True, executed=True); X, lab, run, real, nsrc = [], [], [], None, 0
    for r in range(3, 15):
        raw = ds._load_one_run(subject, r); sf = raw.info["sfreq"]
        ev = [(float(o), str(d)) for o, d in zip(raw.annotations.onset, raw.annotations.description) if str(d) in ("T0", "T1", "T2")]
        d, ch = preprocess(raw); M, real, nsrc = mapping(ch); d = (M @ d).astype(np.float32)
        for t, name in ev:
            ws, _ = cut(d, [t + a for a in starts_for(4.0)])
            for w in ws: X.append(w); lab.append(int(name[1])); run.append(r)
    return dict(X=np.stack(X).astype(np.float16), lab=np.array(lab, np.int8), run=np.array(run, np.int8), order=np.arange(len(lab), dtype=np.int32), real=np.asarray(real), n_src=nsrc)


def _thin_rest(lab, run, div):
    """keep per run the evenly spaced m of its rest windows, m = round(cue windows of the run / div)"""
    keep = lab > 0
    for r in np.unique(run):
        rest = np.flatnonzero((run == r) & (lab == 0)); m = int(round(((run == r) & (lab > 0)).sum() / div))
        if len(rest) and m: keep[rest[np.unique(np.round(np.linspace(0, len(rest) - 1, min(m, len(rest)))).astype(int))]] = True
    return keep


def build_phys(name, src_dir, corpus_dir=None, log=print):
    X, y, subj, order, run, rtype, chk = [], [], [], [], [], [], []
    for s in range(1, 110):
        f = f"{src_dir}/{s:03d}.npz"
        if not os.path.exists(f): log(f"physionet {s}: no file"); continue
        z = np.load(f); lab, rn = z["lab"].astype(int), z["run"].astype(int); hand = np.isin(rn, list(PH_HAND)); imag = np.array([(PH_HAND | PH_FEET)[int(r)] for r in rn])
        if name == "phLR": m = hand & _thin_rest(lab, rn, 2); yy = np.where(lab == 0, 2, lab - 1)
        elif name == "phFF": m = ~hand & _thin_rest(lab, rn, 2); yy = np.where(lab == 0, 2, lab - 1)
        else:
            m = _thin_rest(lab, rn, 4) & ((imag == 1) if name == "phim5" else True); yy = np.where(lab == 0, 4, np.where(hand, lab - 1, lab + 1))
        if corpus_dir and name == "phim5" and os.path.exists(f"{corpus_dir}/{s:03d}.npz"):      # the imagined windows are those of the shipped corpus (which lists the hand runs first)
            c = np.load(f"{corpus_dir}/{s:03d}.npz"); mi = (imag == 1) & ~np.r_[True, rn[1:] != rn[:-1]]; o = np.argsort(~hand[mi], kind="stable")       # the corpus lacks the rest period that opens a run; yc = np.where(lab == 0, 4, np.where(hand, lab - 1, lab + 1))[mi][o]
            same = len(yc) == len(c["y"]) and bool((yc == c["y"]).all()); chk.append((s, same, float(np.abs(z["X"][mi][o].astype(np.float32) - c["X"].astype(np.float32)).max()) if same else -1.0))
        if m.sum() < 60 or len(np.unique(yy[m])) < len(BEDS[name]["classes"]): log(f"physionet {s}: {int(m.sum())} windows, classes {np.unique(yy[m]).tolist()}: left out"); continue
        X.append(z["X"][m]); y.append(yy[m]); subj.append(np.full(int(m.sum()), s)); order.append(z["order"][m]); run.append(rn[m]); rtype.append((imag + (2 * ~hand if name in ("ph5", "phim5") else 0))[m])
    return _pack(name, X, y, subj, [np.ones(len(a), int) for a in y], order, run, rtype, 41, dict(corpus_check=dict(people=len(chk), same_labels=int(sum(c[1] for c in chk)), max_abs_diff_uV=float(max([c[2] for c in chk], default=-1)))))


def build_wang(src_dir, log=print):
    X, y, subj, sess, order, run, nr = [], [], [], [], [], [], []
    for s in range(1, 61):
        f = f"{src_dir}/{s:03d}.npz"
        if not os.path.exists(f): continue
        z = np.load(f); n = len(z["y"]); ss = np.array([int(str(a).split("|")[1][-1]) for a in z["stream"]])
        X.append(z["X"]); y.append(z["y"].astype(int)); subj.append(np.full(n, s)); sess.append(ss); order.append(z["order"]); run.append(z["y"].astype(int)); nr.append(int(z["real"].sum()))
    return _pack("wang5", X, y, subj, sess, order, run, run, int(np.median(nr)), {})


def build_stieger(src_dir, log=print):
    X, y, subj, sess, order, run, rtype, nr = [], [], [], [], [], [], [], []
    for s in range(1, 63):
        f = f"{src_dir}/{s:03d}.npz"
        if not os.path.exists(f): continue
        z = np.load(f); n = len(z["y"]); ss, tk, od = z["session"].astype(int), z["task"].astype(int), z["order"].astype(int); rn = np.zeros(n, int)
        for q in np.unique(ss):          # runs = contiguous stretches of one task type in recording order
            i = np.flatnonzero(ss == q); i = i[np.argsort(od[i], kind="stable")]; rn[i] = np.cumsum(np.r_[0, np.diff(tk[i]) != 0])
        X.append(z["X"]); y.append(z["y"].astype(int)); subj.append(np.full(n, s)); sess.append(ss); order.append(od); run.append(rn); rtype.append(tk); nr.append(int(z["real"].sum()))
    return _pack("stg4", X, y, subj, sess, order, run, rtype, int(np.median(nr)), {})


def _pack(name, X, y, subj, sess, order, run, rtype, n_real, extra):
    y, subj, sess = np.concatenate(y), np.concatenate(subj), np.concatenate(sess); K = len(BEDS[name]["classes"]); sid = subj * 100 + sess
    per = np.array([np.sum(sid == q) for q in np.unique(sid)]); runs = np.array([len(np.unique(np.concatenate(run)[sid == q])) for q in np.unique(sid)])
    meta = dict(name=name, K=K, classes=BEDS[name]["classes"], shared=BEDS[name]["shared"], exclude=BEDS[name]["exclude"], n_real=int(n_real), people=int(len(np.unique(subj))), streams=int(len(per)), windows=int(len(y)),
                windows_per_stream=[int(per.min()), float(np.median(per)), int(per.max())], runs_per_stream=float(np.median(runs)), class_counts=np.bincount(y, minlength=K).tolist(), **extra)
    return dict(X=np.concatenate(X).astype(np.float16), y=y.astype(np.int16), subj=subj.astype(np.int16), sess=sess.astype(np.int16), order=np.concatenate(order).astype(np.int32), run=np.concatenate(run).astype(np.int16),
                rtype=np.concatenate(rtype).astype(np.int16)), meta


def build(name, roots, log=print):
    """roots: dict(physx=..., phys_corpus=..., wang=..., stieger=...) directories"""
    src = BEDS[name]["src"]
    if src == "physx": return build_phys(name, roots["physx"], roots.get("phys_corpus"), log)
    if src == "wang": return build_wang(roots["wang"], log)
    return build_stieger(roots["stieger"], log)


def save(out_dir, bed, meta):
    os.makedirs(out_dir, exist_ok=True); np.savez(f"{out_dir}/bed.npz", **bed); json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
