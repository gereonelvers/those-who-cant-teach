"""Fresh-eyes 3 (lead 4): corpora for the recognised-people proxy. Every corpus is returned as 4-s windows at 120 Hz,
microvolts, with person, session (1 = the "released" one) and a recording-order key.
  proteus : the release itself (10 people; P04 / P10 have sessions 2, 3)              41 ch, 3 classes
  scherer : Scherer 2015 (BNCI 2015-004), nine people, two days, as prepared by the team  41 ch (interpolated from 30), 3 classes
  bnci    : BNCI 2014-001 (BCI IV 2a), nine people, two days                          22 ch, 4 classes
  lee     : Lee 2019 MI, up to 54 people, two days (track2/fresh3_proxy_lee.py)       32 ch shared with PROTEUS, 2 classes
bnci and lee are stored as cue -> +4 s and used as cue + 1 s -> + 4 s (3-s windows, sub-window views 0-1.5 and 1.5-3 s): with the
first second included the arrow cue's evoked response makes other people's heads as good as the person's own (lee: 82 against 82),
which PROTEUS' 1-s offset excludes."""
VIEWS3 = ["le", "tsg", "erp", "le_car", "tsg_car", "erp_car", "le@0-1.5", "le@1.5-3", "le_car@0-1.5", "le_car@1.5-3"]
import glob, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C3 = ROOT + "/.cache/track2/fresh3"


def proteus():
    d = np.load(ROOT + "/data/track2/official/proteus_windows_uv.npz")
    run = d["run"].astype(int)
    order = run * 1e5 + d["start"]
    return dict(name="proteus", X=d["X"], y=d["y"].astype(int), subj=np.array([s.split("/")[-1] for s in d["subject"]]),
                sess=d["session"].astype(int), order=order, K=3, rank=20)


def scherer():
    d = np.load(ROOT + "/data/track2/seen/proteus_scherer_uv.npz")
    m = np.char.startswith(d["subject"], "Scherer")
    return dict(name="scherer", X=d["X"][m], y=d["y"][m].astype(int), subj=np.array([s.split("/")[-1] for s in d["subject"][m]]),
                sess=d["session"][m].astype(int), order=d["run"][m].astype(int) * 1e5 + d["start"][m], K=3, rank=15)


def bnci():
    fp = C3 + "/bnci2014001.npz"
    if not os.path.exists(fp):
        # read the BCI IV 2a files directly (MOABB's path handling is tied to a missing MNE_DATA directory on this machine)
        from scipy.io import loadmat
        from scipy.signal import butter, sosfiltfilt, resample_poly
        src = os.path.expanduser("~/mne_data/MNE-bnci-data/~bci/database/001-2014")
        X, y, subj, sess, order = [], [], [], [], []
        for p in range(1, 10):
            for si, tag in enumerate("TE"):
                m = loadmat(f"{src}/A{p:02d}{tag}.mat", squeeze_me=True, struct_as_record=False)
                t0 = 0.0
                for run in np.atleast_1d(m["data"]):
                    trial = np.atleast_1d(run.trial)
                    if trial.size == 0:
                        continue
                    fs = int(run.fs)
                    x = np.asarray(run.X, np.float64)[:, :22].T
                    x = sosfiltfilt(butter(4, (0.1, 55), btype="band", fs=fs, output="sos"), x, axis=-1)
                    x = resample_poly(x, 120, fs, axis=-1)
                    for tr, c in zip(trial, np.atleast_1d(run.y)):
                        s0 = int(round((tr + 2 * fs) * 120 / fs))   # cue onset is 2 s into the trial
                        if s0 + 480 <= x.shape[1]:
                            X.append(x[:, s0:s0 + 480].astype(np.float32)); y.append(int(c) - 1); subj.append(f"B{p:02d}"); sess.append(si + 1); order.append(t0 + s0 / 120.0)
                    t0 += x.shape[1] / 120.0 + 100
        os.makedirs(C3, exist_ok=True)
        np.savez(fp, X=np.stack(X), y=np.array(y), subj=np.array(subj), sess=np.array(sess), order=np.array(order))
    d = np.load(fp)
    return dict(name="bnci3s", X=d["X"][:, :, 120:], y=d["y"], subj=d["subj"], sess=d["sess"], order=d["order"], K=4, rank=11, views=VIEWS3)


def lee(max_people=None):
    X, y, subj, sess, order = [], [], [], [], []
    people = sorted({os.path.basename(f)[:3] for f in glob.glob(C3 + "/lee/s*_sess1.npz")} & {os.path.basename(f)[:3] for f in glob.glob(C3 + "/lee/s*_sess2.npz")})
    fixed = f"{C3}/lee/people{max_people}.txt"   # the set used by the first run of this size, so that later runs use the same people
    if max_people and os.path.exists(fixed):
        people = open(fixed).read().split()
    elif max_people:
        people = people[:max_people]
        open(fixed, "w").write(" ".join(people))
    for p in people:
        for s in (1, 2):
            d = np.load(f"{C3}/lee/{p}_sess{s}.npz")
            n = len(d["y"])
            X.append(d["X"]); y.append(d["y"]); subj += [f"L{p[1:]}"] * n; sess += [s] * n; order.append(np.arange(n, dtype=float))
    return dict(name="lee3s", X=np.concatenate(X)[:, :, 120:], views=VIEWS3, y=np.concatenate(y).astype(int), subj=np.array(subj), sess=np.array(sess), order=np.concatenate(order), K=2, rank=16)


if __name__ == "__main__":
    for f in (scherer, bnci):
        c = f()
        print(c["name"], c["X"].shape, np.unique(c["subj"]).size, "people", np.bincount(c["y"]), {int(s): int((c["sess"] == s).sum()) for s in np.unique(c["sess"])}, float(np.abs(c["X"]).mean()))
