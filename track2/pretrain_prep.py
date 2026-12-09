"""Build the external pretraining corpus in the PROTEUS input space (runs on Modal CPU containers).

Per recording (one MOABB run / one BIDS file), exactly the organizer EegExtractor order
(neuralset 0.4.0 `_preprocess_raw`, neuralbench defaults/eeg/config.yaml):
  1. pick EEG channels;
  2. notch at 50, 100, ... and 60, 120, ... below min(sfreq/2, 301) Hz (MNE, phase "zero");
  3. band-pass 0.1-75 Hz (MNE FIR; the low-pass is dropped if 75 >= Nyquist, as upstream);
  4. resample to 120 Hz;
  5. volts -> microvolts (no scaler, no clamp: the neuroai 0.4.0 worker contract).
Then the channels are mapped to the 41 PROTEUS names:
  * a channel present by name (case-insensitive; T3/T4/T5/T6 -> T7/T8/P7/P8) is copied;
  * every other PROTEUS channel is filled by spherical-spline interpolation
    (MNE `_make_interpolation_matrix`, the same as `interpolate_bads`) from all of the
    recording's EEG channels that have a standard_1005 position, on a sphere fitted to
    the standard_1005 head;
  * `real` (41 bool) records which channels were measured, so zero-fill can be emulated.
Windows: 4 s (480 samples) cue-locked, starting 1 s after the cue when the task period allows it
(PROTEUS uses cue + 1..5 s); see `starts_for`. Windows with |x| > 1000 uV anywhere are dropped.
Euclidean alignment is NOT applied here; it is applied causally per subject x session stream at
training time (track2/pretrain_train.py), with the same k0 = 2 running mean as for PROTEUS.

Output per (dataset, subject): npz with X float16 (n, 41, 480) uV, y int16 (dataset label),
stream (subject|session), order (time order within the stream), real (41,), n_src, src_names.
"""

import os
import re
import tempfile

import numpy as np

TARGET = ['C2', 'CP2', 'P2', 'Pz', 'CPz', 'Cz', 'C1', 'CP1', 'P1', 'P3', 'PO7', 'P5', 'TP7', 'CP5',
          'CP3', 'C3', 'PO8', 'P6', 'P4', 'TP8', 'CP6', 'CP4', 'C6', 'C4', 'FC6', 'FC4', 'FC2', 'F6',
          'F4', 'F2', 'AF4', 'AF3', 'F5', 'F3', 'F1', 'Fz', 'FC5', 'FC3', 'FC1', 'FCz', 'C5']
SFREQ = 120.
WIN = 480
MAX_UV = 1000.
OLD = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8", "aff5": "aff5h", "aff6": "aff6h"}

# label maps: dataset annotation -> head index. BNCI2015004 MOABB names are wrong; per the BNCI PDF
# codes 1..5 = WORD, SUB, NAV, HAND, FEET, i.e. MOABB math=WORD, letter=SUB, rotation=NAV,
# count=HAND, baseline=FEET (see track2/proxy_scherer_prepare.py). Head order puts the PROTEUS
# classes first: 0 HAND-MI, 1 SUB, 2 WORD.
SPECS = {
    "dreyer2023": dict(moabb="Dreyer2023", labels={"left_hand": 0, "right_hand": 1}, shift=0., L=5.),
    "lee2019": dict(moabb="Lee2019_MI", labels={"left_hand": 0, "right_hand": 1}, shift=0., L=4.),
    "cho2017": dict(moabb="Cho2017", labels={"left_hand": 0, "right_hand": 1}, shift=0., L=3.),
    "physionet": dict(moabb="PhysionetMI", labels={"left_hand": 0, "right_hand": 1, "hands": 2,
                                                   "feet": 3, "rest": 4}, shift=0., L=4.),
    "shin2017a": dict(moabb="Shin2017A", kw=dict(accept=True),
                      labels={"left_hand": 0, "right_hand": 1}, shift=0., L=10.),
    "shin2017b": dict(moabb="Shin2017B", kw=dict(accept=True),
                      labels={"subtraction": 0, "rest": 1}, shift=0., L=10.),
    "bnci2015004": dict(moabb="BNCI2015_004", labels={"count": 0, "letter": 1, "math": 2,
                                                      "rotation": 3, "baseline": 4}, shift=3., L=7.),
    "wang2022": dict(openneuro="ds004148", labels={"eyesclosed": 0, "eyesopen": 1, "mathematic": 2,
                                                   "memory": 3, "music": 4}, per_run=20),
    # Shin et al. 2018 (Sci Data 5:180003), dataset C: word generation vs baseline, 26 people,
    # 3 runs, BrainVision at 1000 Hz from TU Berlin. S 16 = word generation, S 32 = baseline
    # (BrainVision description PDF, table 4). A trial is a 2 s instruction then a 10 s task period;
    # windows are taken 2-10 s after the marker so they sit in the task period whether the marker
    # is at the instruction or at the task onset.
    "shin2018wg": dict(tuberlin="simultaneous_EEG_NIRS", labels={"Stimulus/S 16": 0, "Stimulus/S 32": 1},
                       shift=1., L=9.),
}
N_CLASSES = {k: len(v["labels"]) for k, v in SPECS.items()}


def subjects(name):
    s = SPECS[name]
    if "moabb" in s:
        return list(_moabb(name).subject_list)
    if "tuberlin" in s:
        return list(range(1, 27))
    return list(range(1, 61))


def _moabb(name):
    import moabb.datasets as md
    s = SPECS[name]
    return getattr(md, s["moabb"])(**s.get("kw", {}))


def starts_for(L):
    """Window starts (s after the cue) for a task period of L seconds."""
    if L >= 5:
        return [s for s in (1., 3., 5.) if s + 4 <= L + 1e-6]
    return [max(0., L - 4.)]


# ------------------------------------------------------------------ channels
_SPHERE = {}


def _positions():
    import mne
    if not _SPHERE:
        m = mne.channels.make_standard_montage("standard_1005")
        pos = m.get_positions()["ch_pos"]
        names = list(pos)
        P = np.array([pos[n] for n in names])
        # least-squares sphere fit: |p|^2 = 2 p.c + (r^2 - |c|^2)
        A = np.c_[2 * P, np.ones(len(P))]
        sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
        c = sol[:3]
        _SPHERE.update(pos={n.lower(): pos[n] for n in names}, center=c)
    return _SPHERE


def _norm(name):
    n = re.sub(r"^(eeg\s*)", "", name.strip(), flags=re.I).strip(". ").lower()
    return OLD.get(n, n)


def mapping(src_names):
    """(41, n_src) matrix taking a recording's EEG channels to the PROTEUS layout, and `real`."""
    from mne.channels.interpolation import _make_interpolation_matrix
    sp = _positions()
    src = [_norm(n) for n in src_names]
    tgt = [t.lower() for t in TARGET]
    M = np.zeros((len(TARGET), len(src_names)))
    real = np.array([t in src for t in tgt])
    for i, t in enumerate(tgt):
        if real[i]:
            M[i, src.index(t)] = 1.
    have = [j for j, n in enumerate(src) if n in sp["pos"]]
    miss = [i for i in range(len(tgt)) if not real[i]]
    if miss:
        def unit(names):
            p = np.array([sp["pos"][n] for n in names]) - sp["center"]
            return p / np.linalg.norm(p, axis=1, keepdims=True)
        W = _make_interpolation_matrix(unit([src[j] for j in have]), unit([tgt[i] for i in miss]))
        for a, i in enumerate(miss):
            M[i, have] = W[a]
    return M, real, len(have)


# ------------------------------------------------------------------ preprocessing
def preprocess(raw):
    """Organizer EegExtractor steps 1-5; returns (data uV (n_ch, n_t) at 120 Hz, ch_names)."""
    raw = raw.copy().pick("eeg").load_data()
    sf = raw.info["sfreq"]
    notch = []
    for f in (50., 60.):
        notch.extend(np.arange(f, min(sf / 2, 301), f).tolist())
    if notch:
        raw.notch_filter(notch, picks="all", phase="zero", filter_length="auto", verbose=False)
    h = 75. if 75. < sf / 2 else None
    raw.filter(0.1, h, picks="all", skip_by_annotation=("edge", "bad_acq_skip"), verbose=False)
    if sf != SFREQ:
        raw.resample(SFREQ, verbose=False)
    return raw.get_data() * 1e6, raw.ch_names


def cut(data, starts_s):
    out, keep = [], []
    for t in starts_s:
        i = int(round(t * SFREQ))
        if i < 0 or i + WIN > data.shape[1]:
            keep.append(False)
            continue
        w = data[:, i:i + WIN]
        ok = np.isfinite(w).all() and np.abs(w).max() <= MAX_UV
        keep.append(ok)
        if ok:
            out.append(w)
    return out, keep


def _events(raw, labels):
    import mne
    present = {d for d in set(raw.annotations.description) if d in labels}
    if not present:
        return []
    ev, eid = mne.events_from_annotations(raw, event_id={d: i + 1 for i, d in enumerate(sorted(present))},
                                          verbose=False)
    inv = {v: k for k, v in eid.items()}
    sf = raw.info["sfreq"]
    return [((s - raw.first_samp) / sf, inv[c]) for s, _, c in ev]


def prep_moabb(name, subject):
    import mne
    mne.set_log_level("ERROR")
    s = SPECS[name]
    ds = _moabb(name)
    data = ds.get_data(subjects=[subject])[subject]
    X, y, stream, order, real_all, nsrc, names_all = [], [], [], [], None, 0, None
    for ses in sorted(data):
        n_in = 0
        for run in sorted(data[ses]):
            raw = data[ses][run]
            ev = _events(raw, s["labels"])
            if not ev:
                continue
            d, ch = preprocess(raw)
            M, real, nsrc = mapping(ch)
            d = (M @ d).astype(np.float32)
            for t, lab in ev:
                ws, _ = cut(d, [t + s["shift"] + a for a in starts_for(s["L"])])
                for w in ws:
                    X.append(w)
                    y.append(s["labels"][lab])
                    stream.append(f"{subject}|{ses}")
                    order.append(n_in)
                    n_in += 1
            real_all, names_all = real, ch
    return _pack(X, y, stream, order, real_all, nsrc, names_all)


def _fetch(url, dst, tries=4):
    """Download with retries. A file that does not exist on the server (HTTP 403 / 404) raises FileNotFoundError at
    once; any other failure is retried and then raised, so a transient network error can no longer drop data silently
    (audit rehearsal 2: one person lost a block of 20 windows that way)."""
    import time
    import urllib.error
    import urllib.request
    err = None
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, dst)
            return
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise FileNotFoundError(url) from e
            err = e
        except Exception as e:  # noqa: BLE001  (timeouts, resets, short reads)
            err = e
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"download failed after {tries} tries: {url}: {err!r}")


def prep_openneuro(name, subject):
    """Wang2022 (ds004148): 5-min state blocks, `per_run` evenly spaced 4 s windows per block."""
    import mne
    import urllib.request
    mne.set_log_level("ERROR")
    s = SPECS[name]
    base = f"https://s3.amazonaws.com/openneuro.org/{s['openneuro']}"
    X, y, stream, order, real_all, nsrc, names_all = [], [], [], [], None, 0, None
    tmp = tempfile.mkdtemp()
    for ses in ("session1", "session2", "session3"):
        n_in = 0
        for task in sorted(s["labels"]):
            stem = f"sub-{subject:02d}/ses-{ses}/eeg/sub-{subject:02d}_ses-{ses}_task-{task}_eeg"
            try:
                for ext in (".vhdr", ".vmrk", ".eeg"):
                    _fetch(f"{base}/{stem}{ext}", os.path.join(tmp, os.path.basename(stem) + ext))
            except FileNotFoundError:      # this block is not part of the dataset; every other failure raises
                continue
            raw = mne.io.read_raw_brainvision(os.path.join(tmp, os.path.basename(stem) + ".vhdr"),
                                              preload=True, verbose=False)
            d, ch = preprocess(raw)
            M, real, nsrc = mapping(ch)
            d = (M @ d).astype(np.float32)
            dur = d.shape[1] / SFREQ
            ws, _ = cut(d, np.linspace(5., dur - 9., s["per_run"]))
            for w in ws:
                X.append(w)
                y.append(s["labels"][task])
                stream.append(f"{subject}|{ses}")
                order.append(n_in)
                n_in += 1
            real_all, names_all = real, ch
            for f in os.listdir(tmp):
                os.remove(os.path.join(tmp, f))
    return _pack(X, y, stream, order, real_all, nsrc, names_all)


def prep_shin2018(name, subject):
    """Shin 2018 dataset C (word generation): VPxxx.zip -> word1..3 BrainVision runs, one stream."""
    import mne
    import urllib.request
    import zipfile
    mne.set_log_level("ERROR")
    s = SPECS[name]
    tmp = tempfile.mkdtemp()
    z = os.path.join(tmp, "vp.zip")
    _fetch(f"http://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/EEG/VP{subject:03d}.zip", z)
    X, y, stream, order, real_all, nsrc, names_all = [], [], [], [], None, 0, None
    n_in = 0
    with zipfile.ZipFile(z) as zf:
        for run in ("word1", "word2", "word3"):
            members = [m for m in zf.namelist() if os.path.basename(m).startswith(run + ".")]
            if not members:
                continue
            for m in members:
                with open(os.path.join(tmp, os.path.basename(m)), "wb") as f:
                    f.write(zf.read(m))
            raw = mne.io.read_raw_brainvision(os.path.join(tmp, run + ".vhdr"), preload=True, verbose=False)
            raw.set_channel_types({c: "eog" for c in raw.ch_names if "EOG" in c.upper()})
            ev = _events(raw, s["labels"])
            d, ch = preprocess(raw)
            M, real, nsrc = mapping(ch)
            d = (M @ d).astype(np.float32)
            for t, lab in ev:
                ws, _ = cut(d, [t + s["shift"] + a for a in starts_for(s["L"])])
                for w in ws:
                    X.append(w)
                    y.append(s["labels"][lab])
                    stream.append(f"{subject}|0")
                    order.append(n_in)
                    n_in += 1
            real_all, names_all = real, ch
    return _pack(X, y, stream, order, real_all, nsrc, names_all)


def _pack(X, y, stream, order, real, nsrc, names):
    if not X:
        return None
    return dict(X=np.stack(X).astype(np.float16), y=np.array(y, np.int16), stream=np.array(stream),
                order=np.array(order, np.int32), real=np.asarray(real), n_src=nsrc,
                src_names=np.array(names))


def prep(name, subject):
    s = SPECS[name]
    if "moabb" in s:
        return prep_moabb(name, subject)
    if "tuberlin" in s:
        return prep_shin2018(name, subject)
    return prep_openneuro(name, subject)
