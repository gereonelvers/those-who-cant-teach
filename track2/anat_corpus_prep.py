"""More people for the teacher (stage 4 of the anatomy study): Stieger 2021 and Zyma 2019 in the format of the teacher's external corpus.

Both datasets are on the organizers' Track 02 data table.  They are prepared with the functions of track2/pretrain_prep.py that prepare the
eight datasets of the shipped corpus (organizer preprocessing `preprocess`: notch 50 / 60 Hz and harmonics, 0.1 to 75 Hz, 120 Hz, microvolts;
`mapping` to the 41 PROTEUS channels; `cut`: 4-second windows of 480 samples, none with |x| > 1000 uV; `starts_for`), and written as one file
per person with the same keys (X float16 (n, 41, 480), y, stream "<subject>|<session>", order, real, n_src, src_names).

stieger2021   Stieger, Engel & He 2021 (Sci Data 8:98; figshare 13123148; 62 people, 7 to 11 sessions of 450 trials, 62 channels at 1000 Hz;
              all 41 PROTEUS channels measured).  Cursor control by imagery: targets right hand / left hand / both hands / rest -> 4 classes.
              One file per person and session (about 0.63 GB), read with MOABB's own file list, hashes and container loader; the continuous
              signal is the concatenation of the trials (as MOABB builds it), channels marked noisy are interpolated (as MOABB, fix_bads).
              A trial is 2 s between trials, the target shown for 2 s, then feedback control until a hit, a miss or 6 s.  Task period
              L = 2 s + feedback.  One window per artefact-free trial with L >= 4 s, at the start `starts_for(L)[0]` after the target
              appears (1 s for L >= 5 s, as PROTEUS's cue + 1..5 s; L - 4 s for shorter trials), so that the window lies inside the trial.
              BALANCED SUBSET: four sessions per person (first, last and two evenly spaced between), then at most `cap` (800) windows per
              person, drawn evenly over session x class (fixed seed).  Reason: an external dataset is drawn in proportion to sqrt(windows),
              and one teacher training draws about 290,000 external windows in all; 50,000 Stieger windows are each seen about once.
zyma2019      Zyma et al. 2019 (Data 4:14; PhysioNet "eegmat" 1.0.0; 36 people, 19 channels of the 10-20 system at 500 Hz, already
              ICA-cleaned by the authors): 3 minutes of rest (file _1) and 1 minute of serial subtraction (file _2) per person -> 2 classes
              (0 rest, 1 subtraction).  Per file up to 20 evenly spaced 4-second windows that do not overlap (as Wang 2022 in the shipped
              corpus): 20 of rest, 12 of subtraction.  9 of the 41 PROTEUS channels are measured, the rest spherical-spline interpolated.

build(old_root, new_root, out, new=(...))   the shipped corpus's eight datasets (person files of pnpl-track2-pretrain:/corpus) plus the new ones
              through track2/pretrain_train.align_corpus (causal Euclidean alignment per person x session stream, k0 = 2) -> <out>/sup1_X.npy,
              sup1_meta.npz, sup1_info.json: the files track2/pop_net._load_corpus reads.  The new datasets come LAST, so the output slices
              and the aligned windows of the eight shipped datasets are unchanged (checked against the shipped aligned file).
Launcher: track2/anat_corpus_modal.py."""
import os
import tempfile

import numpy as np

SHIPPED = ["dreyer2023", "lee2019", "physionet", "shin2017a", "shin2017b", "bnci2015004", "wang2022", "shin2018wg"]
NEW = {"stieger2021": 4, "zyma2019": 2}
STIEGER_FIGSHARE = 13123148
ZYMA_URL = "https://physionet.org/files/eegmat/1.0.0"


def stieger_sessions(subject, n=4):
    """sessions of the person on the publisher's file list, and the n chosen (first, last, evenly spaced between)."""
    from moabb.datasets import download as dl
    names = list(dl.fs_get_file_id(dl.fs_get_file_list(STIEGER_FIGSHARE)).keys())
    ses = sorted({int(f.split("_")[-1].split(".")[0]) for f in names if f.endswith(".mat") and int(f.split("_")[0][1:]) == subject})
    pick = sorted({ses[int(round(i))] for i in np.linspace(0, len(ses) - 1, min(n, len(ses)))}) if ses else []
    return ses, pick


def _stieger_session(subject, session):
    """one session file -> (windows (n, 41, 480) float32, class (n,), task (n,), info)."""
    import mne
    from moabb.datasets import Stieger2021
    from track2.pretrain_prep import SFREQ, cut, mapping, preprocess, starts_for
    mne.set_log_level("ERROR")
    ds = Stieger2021(sessions=[session])
    paths = [p for p in ds.data_path(subject) if ds._parse_session(p) == session]
    if not paths:
        return None
    c = ds._load_container(paths[0])
    sr = int(c.SRATE)
    names = [str(ch).replace("Z", "z").replace("FP", "Fp") for ch in c.chaninfo.label.tolist()]
    montage = mne.channels.make_standard_montage("standard_1005")
    mask = np.isin(names, montage.ch_names)
    ch = [n_ for n_, m in zip(names, mask) if m]
    n_tr = c.data.shape[0]
    trials, off = [], 0
    for i in range(n_tr):
        td = c.TrialData[i]
        nt = np.asarray(c.data[i]).shape[1]
        cue_ok = nt > 2 * sr and float(c.time[i][2 * sr]) == 0.0          # the target appears 2 s into the trial (MOABB's check)
        trials.append((off, nt, int(td.artifact) == 0 and cue_ok, int(td.targetnumber), int(td.tasknumber)))
        off += nt
    X = np.concatenate([np.asarray(c.data[i])[mask] for i in range(n_tr)], axis=1).astype(np.float64) * 1e-6
    noisy = c.chaninfo.noisechan
    bad = [int(noisy)] if isinstance(noisy, (int, np.integer)) else [int(b) for b in noisy] if isinstance(noisy, np.ndarray) else []
    del c
    raw = mne.io.RawArray(X, mne.create_info(ch, sr, "eeg"), verbose=False)
    del X
    raw.set_montage(montage)
    raw.info["bads"] = [names[b - 1] for b in bad if names[b - 1] in ch]
    n_bad = len(raw.info["bads"])
    if n_bad:
        raw = raw.interpolate_bads()
    d, chn = preprocess(raw)
    del raw
    M, real, nsrc = mapping(chn)
    d = (M @ d).astype(np.float32)
    W, y, task, n_short, n_art = [], [], [], 0, 0
    for off, nt, ok, target, tk in trials:
        if not ok:
            n_art += 1
            continue
        L = (nt - 2 * sr) / sr                      # task period: target shown (2 s) + feedback control
        if L < 4.0 or target not in (1, 2, 3, 4):
            n_short += 1
            continue
        ws, _ = cut(d, [(off + 2 * sr) / sr + starts_for(L)[0]])
        if ws:
            W.append(ws[0]); y.append(target - 1); task.append(tk)
    os.remove(paths[0])
    info = dict(session=session, trials=n_tr, artefact=n_art, too_short=n_short, kept=len(W), noisy_channels=n_bad, n_src=int(nsrc), real=int(real.sum()))
    return (np.stack(W) if W else np.zeros((0, 41, 480), np.float32)), np.array(y, int), np.array(task, int), info, real, nsrc, chn


def prep_stieger(subject, n_sessions=4, cap=800, seed=0):
    ses, pick = stieger_sessions(subject, n_sessions)
    X, y, stream, order, sess, task, infos, real, nsrc, chn = [], [], [], [], [], [], [], None, 0, None
    for s in pick:
        r = _stieger_session(subject, s)
        if r is None:
            continue
        W, yy, tk, info, real, nsrc, chn = r
        infos.append(info)
        X.append(W); y.append(yy); task.append(tk); sess.append(np.full(len(yy), s)); order.append(np.arange(len(yy)))
        stream += [f"{subject}|{s}"] * len(yy)
    if not X or not sum(len(a) for a in y):
        return None, dict(subject=subject, sessions=ses, picked=pick, per_session=infos, n=0)
    X, y, task, sess, order, stream = np.concatenate(X), np.concatenate(y), np.concatenate(task), np.concatenate(sess), np.concatenate(order), np.array(stream)
    keep = np.arange(len(y))
    if cap and len(y) > cap:                      # balanced subset: evenly over session x class, the rest at random
        rng = np.random.default_rng(1000 * seed + subject)
        groups = [np.flatnonzero((sess == s) & (y == k)) for s in np.unique(sess) for k in range(4)]
        q = cap // len(groups)
        take = [rng.choice(g, min(q, len(g)), replace=False) for g in groups]
        got = np.concatenate(take)
        rest = np.setdiff1d(keep, got)
        keep = np.sort(np.concatenate([got, rng.choice(rest, cap - len(got), replace=False)])) if len(got) < cap else np.sort(got)
    out = dict(X=X[keep].astype(np.float16), y=y[keep].astype(np.int16), stream=stream[keep], order=order[keep].astype(np.int32), real=np.asarray(real), n_src=nsrc,
               src_names=np.array(chn), session=sess[keep].astype(np.int16), task=task[keep].astype(np.int16))
    return out, dict(subject=subject, sessions=ses, picked=pick, per_session=infos, n_before_cap=int(len(y)), n=int(len(keep)), classes=np.bincount(y[keep], minlength=4).tolist())


def prep_zyma(subject, per_file=20):
    """subject 0..35 -> rest (file _1) and subtraction (file _2) windows."""
    import mne
    from track2.pretrain_prep import SFREQ, _fetch, cut, mapping, preprocess
    mne.set_log_level("ERROR")
    tmp = tempfile.mkdtemp()
    X, y, order, real, nsrc, chn, info = [], [], [], None, 0, None, {}
    n_in = 0
    for k, lab in ((1, 0), (2, 1)):
        fp = os.path.join(tmp, f"Subject{subject:02d}_{k}.edf")
        _fetch(f"{ZYMA_URL}/Subject{subject:02d}_{k}.edf", fp)
        raw = mne.io.read_raw_edf(fp, preload=True, infer_types=True, verbose=False)
        d, chn = preprocess(raw)
        M, real, nsrc = mapping(chn)
        d = (M @ d).astype(np.float32)
        dur = d.shape[1] / SFREQ
        n = int(min(per_file, np.floor((dur - 14.0) / 4.0) + 1))
        ws, _ = cut(d, np.linspace(5.0, dur - 9.0, n))
        info[f"file{k}"] = dict(seconds=round(dur, 1), sfreq=float(raw.info["sfreq"]), windows=len(ws), channels=len(chn))
        for w in ws:
            X.append(w); y.append(lab); order.append(n_in); n_in += 1
        os.remove(fp)
    if not X:
        return None, dict(subject=subject, n=0)
    out = dict(X=np.stack(X).astype(np.float16), y=np.array(y, np.int16), stream=np.array([f"{subject}|0"] * len(y)), order=np.array(order, np.int32), real=np.asarray(real),
               n_src=nsrc, src_names=np.array(chn))
    return out, dict(subject=subject, n=len(y), classes=np.bincount(y, minlength=2).tolist(), real=int(np.sum(real)), n_src=int(nsrc), **info)


def build(old_root, new_root, out, new=("stieger2021", "zyma2019"), shipped_aligned=None, k0=2.0, log=print):
    """-> info dict; writes <out>/sup1_X.npy, sup1_meta.npz, sup1_info.json (and checks the shipped part against `shipped_aligned`)."""
    import hashlib
    import json
    from track2 import pretrain_prep
    from track2.pretrain_train import align_corpus
    pretrain_prep.N_CLASSES.update({k: NEW[k] for k in new})
    tmp = tempfile.mkdtemp()
    for name in SHIPPED:
        os.symlink(f"{old_root}/{name}", f"{tmp}/{name}")
    for name in new:
        os.symlink(f"{new_root}/{name}", f"{tmp}/{name}")
    logs = []
    c = align_corpus(tmp, SHIPPED + list(new), k0, log=lambda s: (log(s), logs.append(s)))
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/sup1_X.npy", c["X"])
    np.savez(f"{out}/sup1_meta.npz", y=c["y"], ds=c["ds"], subj=c["subj"])
    res = dict(info=c["info"], n_out=c["n_out"], datasets=SHIPPED + list(new), k0=k0, log=logs, n=int(len(c["y"])))
    if shipped_aligned and os.path.exists(f"{shipped_aligned}/sup1_X.npy"):
        old = np.load(f"{shipped_aligned}/sup1_X.npy", mmap_mode="r"); m = np.load(f"{shipped_aligned}/sup1_meta.npz"); n0 = len(old)
        same = bool(n0 <= len(c["X"]) and all(np.array_equal(np.asarray(old[i:i + 8192]), np.asarray(c["X"][i:i + 8192]), equal_nan=True) for i in range(0, n0, 8192)))
        res["shipped_part_identical"] = dict(windows=int(n0), X=same, y=bool(np.array_equal(m["y"], c["y"][:n0])), ds=bool(np.array_equal(m["ds"], c["ds"][:n0])), subj=bool(np.array_equal(m["subj"], c["subj"][:n0])))
    res["sha256_X"] = hashlib.sha256(np.ascontiguousarray(c["X"]).tobytes()).hexdigest()
    json.dump(res, open(f"{out}/sup1_info.json", "w"))
    return res
