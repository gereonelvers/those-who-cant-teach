"""End-to-end rebuild of the Track 2 sealed-phase packages from the public PROTEUS release.

This is the training pipeline the reproducibility audit re-runs (competition Terms, rule 7).
It is also the only supported way to build the shipped packages: `package --inplace` writes
them from the committed weight blobs with the configurations in PACKAGES below.

    .venv/bin/python -m track2.reproduce all                 # every stage, rebuilt under repro names
    .venv/bin/python -m track2.reproduce data|corpus|deep|personal|v15|pop|runid|night|package|compare|loso
    .venv/bin/python -m track2.reproduce all --prefix audit- --gpu   # what the audit rehearsal ran
    .venv/bin/python -m track2.reproduce all --prefix audit3- --only pnpl-proteus-gated-v25 --gpu   # the scored package
    .venv/bin/python -m track2.reproduce package --inplace   # (re)build the shipped packages

Stages (each prints and runs its commands; finished outputs are skipped unless --force):

  data      check the harness checkouts and .venv-official2 (scripts/bootstrap.sh), fetch the pinned
            REVE snapshots (with the hf of this environment), download nm000290 v1.0.0 (checksummed), link it
            where the organizer loader looks, and use data/track2/official/proteus_windows_uv.npz if it is there
            and its sha256 is the pinned one; else (or with --rebuild-data) extract all 2,655 cue windows through
            the organizer pipeline (neuroai 0.4.0). A file with another sha256 passes only within the tolerance
            of track2/proteus_windows_fingerprint.json (metadata identical, window sums within 1e-6; last-bit
            differences of a Linux extraction) and is reported as a NOTE. Opt-in --data-from-release: a missing file
            is downloaded from the GitHub release track2-data-windows and used only with the pinned sha256 (else
            refused); without such an asset the stage extracts as above
  corpus    Modal CPU: the eight external datasets the teacher is co-trained on, downloaded from their publishers
            and prepared like PROTEUS (track2/modal_pretrain_data.py, one container per person, retries, any other
            failure stops the stage), then aligned (track2/modal_pretrain.py --mode build; the window count per
            dataset is checked) -> volume pnpl-track2-pretrain /<prefix>corpus, /<prefix>aligned. A prefixed `pop`
            stage trains on that corpus. Skipped if no selected package has a teacher.
  deep      Modal GPU (A10G): ShallowNet (8 seeds), FBCNet (8 seeds), REVE-LoRA rank 16 (2 x 3 seeds),
            InceptionMI (6 seeds, v12) -> artifacts/track2/deep-pilot/<prefix>final-*.pt; FBCNet and
            InceptionMI exported to plain torch, REVE blob gets its channel positions. Jobs run
            detached and in parallel; every fold is kept on the Modal volume pnpl-track2-deep, so a
            re-run after a dropped client or a crash fetches finished work instead of retraining.
            --only <packages> trains only what those packages need (REVE-Large only for v10-revel).
  personal  Modal GPU (L4): per-person fine-tunes of ShallowNet and FBCNet (gated-personal), fetched
            from the Modal volume -> artifacts/track2/personal/<prefix>final/
  pdeep     Modal GPU (A10G): v13 per-person ShallowNet/FBCNet/InceptionMI/REVE-LoRA fine-tunes (60 epochs,
            track2/pdeep_final.py) from the deep stage's general blobs, fetched from the Modal volume
            pnpl-track2-pdeep and exported -> artifacts/track2/pdeep/<prefix>final60/ (gated-personal-v13-mix)
  pcond     Modal GPU (A10G): person-conditioned ShallowNet + FBCNet, 16 seeds each, on all released windows
            (track2/pcond_modal.py::final), exported -> artifacts/track2/pcond/<prefix>final/pcond.pt (gated-pcond-cal)
  v15       Modal GPU (A10G): v15 person-conditioned ShallowNet / FBCNet / InceptionMI / REVE-LoRA on all released
            windows, seed sets A (200+) and B (300+) (track2/v15_modal.py::final), exported with the variants of
            V15_SPEC -> artifacts/track2/v15/<prefix>final/pcond.pt (gated-v15-cal)
  pop       Modal GPU (A10G): three-stream population model (teacher of the in-session head, gated-v17 / v18),
            deterministic fit on the released windows + the external corpus (track2/pop_modal.py), exported
            -> artifacts/track2/pop/<prefix>pop-tri3-det-plain.pt
            gated-v29 onward: the teacher with the re-coloured trunk and the acquisition read-out
            (track2/runtype_modal.py, then track2/runtype_final.py) -> artifacts/track2/pop/<prefix>pop-recol.pt
  runid     Modal GPU (A10G): run-identity encoder of the in-session heads (gated-v29), trained on run labels of the
            released windows (track2/runid_modal.py) -> artifacts/track2/runid/<prefix>q-spd1-t05.pt; the launcher's
            corpus cache is built from pnpl-track2-pretrain:/<prefix>corpus if stage corpus built it, else /corpus
            (--corpus-dir sets it; the recipe uses no external data, so the folder only has to exist)
  night     gated-v34 onward (v34b, v34c, v34t4): the night pipeline's file night.pt on all ten released people, all 2,655
            windows, nobody held out. CPU: the two linear read-outs (track2/night_feats.py, track2/v34_night_static.py). Modal
            GPU (pool A10G): the four encoders, seeds 0-3, recipe Y1 (track2/v34_night_modal.py -> track2/v34_night_train.py),
            about 13 GPU-minutes ($0.3). Assembled by track2/v34_night_blob.py -> artifacts/track2/night/<prefix>v34/night-v34-all.pt
            and compared with the shipped file (track2/v34_night_check.py). The shipped encoders were trained on NVIDIA A10
            cards; the stage trains a seed again if the pool hands it another model. Without a prefix: nothing (the shipped file).
  package   classical part (10 views, LR heads, person router) fitted locally (deterministic,
            CPU) and packaged with the deep blobs -> artifacts/track2/repro/<prefix><name>.zip
  compare   rebuilt vs shipped package: per-window probabilities on every released session stream
            (worker order, one window at a time); --gpu streams them on a Modal A10G (InceptionMI
            takes about 2 s per window on a CPU) -> reports/track2/reproduce-compare.json. A shipped ZIP that is
            not here is fetched from its GitHub release (RELEASES: v34b, v34c, v34t4) and checked against the
            committed artifacts/track2/<name>.sha256; if it cannot be had, that comparison is skipped with a message
  loso      (not in `all`) the 8 leave-one-person-out jobs behind the v12 LOSO score plus the
            classical LOSO, under the prefix -> reports/track2/reproduce-loso-<prefix>.json

Rebuilt artifacts use the prefix "repro-" (blobs) and "repro/" (packages), so the shipped files
are never overwritten. Training recipe: the shipped ShallowNet, FBCNet and REVE weights were trained
with the pre-15-Oct training stream order (TASK below); with it FBCNet rebuilds bit for bit and
ShallowNet to 2e-5. Every job repeats bit for bit on the same GPU model and differs on another (audit rehearsal 2,
reports/track2/audit-rehearsal-2.md; each blob records its GPU). Audit
rehearsal (25 Oct, reports/track2/audit-rehearsal.md): `deep` 2.1 A10G-hours ($2.3), `personal`
0.24 L4-hours, `package` 8 CPU-minutes, `compare --gpu` 0.53 A10G-hours, `loso` 11.3 A10G-hours ($12.4).
External inputs: the public release (CC-BY-4.0), the pretrained `brain-bzh/reve-base` / `reve-positions` weights from
the Hugging Face hub and, for packages with a teacher (gated-v17 onward), eight public EEG datasets (stage `corpus`;
docs/track2/METHOD.md).
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
PY_OFFICIAL = str(ROOT / ".venv-official2/bin/python")
RELEASE = ROOT / "data/track2/nm000290-v1.0.0"
WINDOWS = ROOT / "data/track2/official/proteus_windows_uv.npz"
# sha256 of the windows every shipped model was trained on (extracted on the Mac); official_extract.py reproduces it byte for
# byte there. On Linux x86-64 the extraction differs in the last float bit of a few samples (request R86; below).
WINDOWS_SHA256 = "6030e45a05f6f67a64b962756d6d04beef8afa6eb1c8ae8a60fdb3c5a6eaed5e"
# A window file with another sha256 is accepted if it matches this fingerprint of the pinned file (window_fingerprint): the 11
# metadata arrays byte for byte, and per window five float64 sums of X within WINDOWS_RTOL of the reference's absolute sums.
# The Linux extraction of the from-scratch rehearsal (sha256 93fb1a58..., reports/track2/chain-v34-rebuild.md, finding 4) differs
# from the pinned file in 1,111 of 52,250,400 samples (823 of 2,655 windows) by at most 7.6e-6 uV, one float32 step.
WINDOWS_FINGERPRINT = ROOT / "track2/proteus_windows_fingerprint.json"
WINDOWS_RTOL = 1e-6
DEEP = ROOT / "artifacts/track2/deep-pilot"
PERSONAL = ROOT / "artifacts/track2/personal"
PDEEP = ROOT / "artifacts/track2/pdeep"
# Modal client: the one on PATH, else ~/.local/bin (uv tool install), else .venv-modal (scripts/bootstrap.sh installs 1.6.4 there)
MODAL = (shutil.which("modal") or next((p for p in (os.path.expanduser("~/.local/bin/modal"), str(ROOT / ".venv-modal/bin/modal"))
                                        if os.path.exists(p)), os.path.expanduser("~/.local/bin/modal")))
# Backend of the cloud stages (--backend, or PNPL_TRACK2_BACKEND): "modal" (the default, and how every shipped file was made) or
# "local": the same launchers, unchanged, run on this machine through the stand-in of track2/local_backend, which takes the
# place of the `modal` command and of the `modal` Python package (no Modal account, client or credentials;
# docs/track2/audit/LOCAL_REPRODUCTION.md). use_backend("local") only swaps MODAL; a few stages ask BACKEND where waiting for
# or re-rolling cloud hardware has no local meaning.
BACKEND = "modal"
LOCAL_MODAL = str(ROOT / "track2/local_backend/bin/modal")


def use_backend(name):
    global MODAL, BACKEND
    BACKEND = name
    if name == "local":
        MODAL = LOCAL_MODAL
        os.environ["PNPL_TRACK2_BACKEND"] = "local"
        os.environ.setdefault("PNPL_LOCAL_PYTHON", sys.executable)      # the stand-in's client needs the standard library only
        os.environ["PATH"] = os.pathsep.join([str(Path(LOCAL_MODAL).parent)] + os.environ.get("PATH", "").split(os.pathsep))


# Shipped ZIPs are not in Git (.gitignore: artifacts/*/*.zip). Stage `compare` fetches a missing one from the repository's GitHub
# release of that package into SHIPPED_CACHE and checks it against the committed artifacts/track2/<name>.sha256.
# Audit export: the releases are in the export repository; PNPL_RELEASE_REPO names another one (a fork or a mirror).
RELEASE_REPO = os.environ.get("PNPL_RELEASE_REPO", "gereonelvers/eeg-challenge-2026-track2-audit")
RELEASES = {"pnpl-proteus-gated-v34b": "track2-v34b", "pnpl-proteus-gated-v34c": "track2-v34c",
            "pnpl-proteus-gated-v34t4": "track2-v34t4"}
SHIPPED_CACHE = "artifacts/track2/release"       # under ROOT; ignored by Git (artifacts/*/*/); never a shipped file's own path
# Opt-in (--data-from-release, request R87; off by default): stage `data` may download the pinned window file (WINDOWS_SHA256)
# from this release of RELEASE_REPO instead of extracting it. The owner publishes it with scripts/track2_publish_windows.sh.
WINDOWS_RELEASE_TAG = "track2-data-windows"
WINDOWS_ASSET = "proteus_windows_uv.npz"         # = WINDOWS.name
DEEP_VOL = "pnpl-track2-deep"  # track2/modal_deep.py writes /runs/<job>/<fold>.json (+ .pt) here
PRICE = {"A10G": 1.10, "L4": 0.80, "A100": 2.10}  # USD per GPU-hour, as in track2/modal_deep.py
# Pretrained weights the deep stage and the packages read from the Hugging Face cache (pinned snapshots)
HF_PINS = {"brain-bzh/reve-base": "dc2a075c287bb2f6c04ee5875bd79535a0f7dba6",
           "brain-bzh/reve-positions": "befa5b57a455b77cf302daf610c2e9ed8140bace"}

VIEWS = ["le", "tsg", "erp", "le_car", "tsg_car", "erp_car", "le@0-2", "le@2-4", "le_car@0-2", "le_car@2-4"]
# A: experts only, v4 stream settings (reports/track2/PROTEUS_STATUS.md, "v4 tuning")
A = dict(views=VIEWS, k0=2, min_step=0.01, bal_step=0.02, w_max=0, C_head=0.03, C_router=0.01)
# B: evidence-gated personal head, v3 settings + common-average-referenced person router
B = dict(views=VIEWS, router_view="le_car", k0=5, min_step=0.03, bal_step=0.05, w_max=0.5, g0=0.95,
         g_pow=3, C_head=0.01, C_router=0.001)

# Deep training jobs (track2/modal_deep.py); names get the prefix, blobs land in DEEP/<name>.pt.
# TASK: the shipped ShallowNet, FBCNet and REVE weights (14-15 Oct) were trained before the 15 Oct
# stream-order fix, i.e. with the causal training-time EA running over each session's runs grouped by
# task name (deep_common.order_key(order="task")). Inference is unaffected (the worker order). With
# TASK the rebuild reproduces the shipped FBCNet bit for bit and ShallowNet to 2e-5 in probability
# (reports/track2/audit-rehearsal.md); without it, ShallowNet's LOSO argmax agrees on only 89%.
# InceptionMI (18 Oct) was trained after the fix and keeps the run order.
TASK = {"ea_order": "task"}
DEEP_JOBS = [
    dict(kind="cnn", name="final-shallow-ea", cfg={"model": "shallow", "lr": 0.0006, **TASK}, seeds=list(range(8))),
    dict(kind="cnn", name="final-fbcnet-ea", cfg={"model": "fbcnet", **TASK}, seeds=list(range(8))),
    dict(kind="reve", name="final-reve-lora16",
         cfg={"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30], **TASK}, seeds=[0, 1, 2]),
    dict(kind="reve", name="final-reve-lora16-s345",
         cfg={"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30], **TASK}, seeds=[3, 4, 5]),
    # v12: EEGInceptionMI, 6 seeds, 120 epochs (deep_cnn defaults; the recipe of the LOSO runs
    # deep-probs-inceptionmi-ea{,-s345}.json, which trained seeds 0-2 and 3-5 as two jobs)
    dict(kind="cnn", name="final-inceptionmi-ea", cfg={"model": "inceptionmi"}, seeds=list(range(6))),
]
# v11: REVE-Base with seeds 0-5 in one blob (merged from the two 3-seed jobs), three crops (LOSO +0.63 over v7)
REVE6 = ("final-reve-lora16", "final-reve-lora16-s345", "final-reve-lora16-s6")
# Leave-one-person-out runs behind the v12 LOSO score (track2/v7_reference.py: v12_probs); the
# names are those of the committed reports/track2/deep-probs-<name>.json, and `loso --prefix p`
# writes deep-probs-<p><name>.json next to them. The released recipe trained each model as two jobs.
# All eight committed runs date from 14-15 Oct, before the stream-order fix, hence TASK (the
# rebuilt shallow-ea matches the committed probabilities to 1.4e-4). `loso --order run` drops it.
LOSO_JOBS = [
    dict(kind="cnn", name="shallow-ea", cfg={"model": "shallow", "lr": 0.0006, **TASK}, seeds=[0, 1, 2]),
    dict(kind="cnn", name="shallow-ea-s5", cfg={"model": "shallow", "lr": 0.0006, **TASK}, seeds=[3, 4, 5, 6, 7]),
    dict(kind="cnn", name="fbcnet-ea", cfg={"model": "fbcnet", **TASK}, seeds=[0, 1, 2]),
    dict(kind="cnn", name="fbcnet-ea-s5", cfg={"model": "fbcnet", **TASK}, seeds=[3, 4, 5, 6, 7]),
    dict(kind="reve", name="reve-lora16-e30-crops",
         cfg={"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30], "crop1": True, **TASK}, seeds=[0, 1, 2]),
    dict(kind="reve", name="reve-lora16-s345",
         cfg={"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30], "crop1": True, **TASK}, seeds=[3, 4, 5]),
    dict(kind="cnn", name="inceptionmi-ea", cfg={"model": "inceptionmi", **TASK}, seeds=[0, 1, 2]),
    dict(kind="cnn", name="inceptionmi-ea-s345", cfg={"model": "inceptionmi", **TASK}, seeds=[3, 4, 5]),
]
# Classical LOSO probabilities (10 views, v4 settings, experts), the first term of v7/v11/v12_probs
CLASSICAL_LOSO = ROOT / "data/track2/official/loso/classical_v10_v4.npz"
CLASSICAL_GRID = dict(regime=["session"], recenter=[True], train_seg=["session"], k0=[2.0], min_step=[0.01],
                      head=["experts"], clf=["lr"], C=[0.03])
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]
# REVE-Large branch (xsub-v10-revel only; LOSO +0.3 over v7, not adopted): trained on A100, sealed fit only
REVEL_JOB = dict(kind="reve", name="final-reve-large-lora16", gpu="A100",
                 cfg={"mode": "lora", "rank": 16, "alpha": 32, "epochs": 30, "ckpts": [30], "base": "brain-bzh/reve-large"},
                 seeds=[0, 1, 2])
REVEL_REPO, REVEL_REV = "brain-bzh/reve-large", "317531c7b8e6d9777191598de8a8b816764dca07"


# The honest warm-up build leaves out the warm-up test people; its deep blobs are trained without them.
WARMUP_EXCLUDE = ["P04", "P09"]
WARMUP_TAG = "-noP04P09"


def deep_cfg(prefix, fbc_reve=True, tag="", reve6=False, inc=False):
    d = dict(deep=f"artifacts/track2/deep-pilot/{prefix}final-shallow-ea{tag}.pt", deep_w=0.25)
    if fbc_reve:
        reve = REVE6[2] if reve6 else "final-reve-lora16"
        d.update(fbc=f"artifacts/track2/deep-pilot/{prefix}final-fbcnet-ea{tag}-plain.pt", fbc_w=0.25, fbc_crops=3,
                 reve=f"artifacts/track2/deep-pilot/{prefix}{reve}{tag}.pt", reve_w=0.25, reve_crops=3 if reve6 else 1)
    if inc:  # v12: + 0.25 x InceptionMI (6 seeds, 3 crops)
        d.update(inc=f"artifacts/track2/deep-pilot/{prefix}final-inceptionmi-ea{tag}-plain.pt", inc_w=0.25, inc_crops=3)
    return d


V19_INS = {"view": "tsg", "gamma": 4.0, "beta": 3.0, "min_n": 12, "t_full": 90.0, "sinkhorn": 8, "teacher": "pop",
           "co": True, "known_shrink": 0.75, "gate_lo": 0.3, "gate_width": 0.4,
           "heads": [{"part": "offdiag", "lam": 0.1, "alpha": 0.75}, {"part": "diag", "lam": 0.3, "alpha": 0.3},
                     {"view": "aug", "part": "offdiag", "lam": 0.3, "alpha": 0.3, "known": "off"},
                     {"view": "erp", "part": "all", "lam": 1.0, "alpha": 0.15, "known": "off"}]}
# round 10 additions to the robust heads (RobustHeadsX)
V24_X = {"xheads": [{"view": "osc", "lam": 0.3, "alpha": 0.3, "norm": "cz"}, {"view": "sh", "lam": 0.3, "alpha": 0.15},
                    {"view": "slow", "lam": 0.3, "alpha": 0.15, "norm": "cz"}],
         "retro": "gated", "state_unscaled": True}
# round 11 additions
V26_X = {"xpart": 4, "back": 0.5, "back_iters": 6, "gate_lo": 0.6, "gate_width": 0.3}
V27_X = {"ocw": 0.25}      # round 11b; extended as v27 ingredients are adopted
# round 15: two-view covariance heads (full-rank and rank-20 tangent view at half exponents each)
V27R_HEADS = [{"part": "offdiag", "lam": 0.1, "alpha": 0.375}, {"part": "diag", "lam": 0.3, "alpha": 0.15},
              {"view": "aug", "part": "offdiag", "lam": 0.3, "alpha": 0.3, "known": "off"},
              {"view": "erp", "part": "all", "lam": 1.0, "alpha": 0.15, "known": "off"},
              {"view": "tsgk", "part": "offdiag", "lam": 0.1, "alpha": 0.375},
              {"view": "tsgk", "part": "diag", "lam": 0.3, "alpha": 0.15}]


# v29 (14 Nov; reports/track2/stack-v29.md, runtype-teacher.md, known4.md). Each ingredient has its own configuration
# key; absent or null it leaves the v28 arithmetic untouched:
#   rid    run-identity vector next to the state vector of the in-session heads (encoder blob of track2/runid_modal.py,
#          recipe RUNID_CFG, trained on run labels of the package's training sessions; stage `runid`)
#   sched  product schedule b of the heads: 21 constants (the mean of round 16's ten leave-one-person-out fits;
#          track2/insession_stream23.SCHED_B), nothing fitted in a build
#   pop    teacher file with the re-coloured trunk and the read-out refitted on acquisition windows (stage `pop`,
#          track2/runtype_modal.py + track2/runtype_final.py) in place of the tri3 file
#   rec    either-or recogniser of released people (track2/known4_fit.CFG; weights fitted by proteus_package.fit)
RUNID = "q-spd1-t05"
RUNID_CFG = {"kind": "spd", "head": "eye", "ext": [], "p_frac": 1.0, "n_sess": 12, "per_run": 8, "lr": 0.003, "front_lr": 0.3,
             "in_drop": 0.0, "steps": 2000, "evals": [500, 1000], "tau": 0.05, "bands": [[38, 58]]}
V29_SCHED = {"head": [-0.027, 0.192, 0.437, 0.698, 0.906, 1.010, 1.059], "pkg": [1.126, 1.104, 1.055, 1.012, 1.000, 0.994, 0.986],
             "teach": [0.050, 0.137, 0.174, 0.156, 0.128, 0.082, 0.022]}
V29_REC = {"view": "le_car", "tau": [0.4, 0.5], "route": "or", "known": "or", "keep_sf": False, "deep_gate": False}
V30_WM = {"w": 0.15, "gate": True}      # v30 piece 1: window-mean multiplier of the blend (reports/track2/v30-slow.md); fitted by proteus_package.fit
V30_RVH = {"lam": 0.3, "alpha": 0.15, "known": 1.0}      # v30 piece 2: REVE-feature head for unrecognised streams (reports/track2/stack-v30.md); nothing to fit
# v31 (16 Nov; ported, in no package definition yet): adaptive opening of the heads on recognised streams, form A75 of
# reports/track2/returning-bed.md (follow-up 2), configuration key "agate"; the sharpened open-set statistic of
# reports/track2/v31-recgap.md, merged into the key "rec" ({**V29_REC, **V31_REC_SHARP}). Nothing is fitted for either.
V31_AGATE = dict(lo=0.15, hi=0.272, gmin=0.75, t_min=30, c=0.0)
V31_REC_SHARP = dict(sharp=1.0, tau=[0.251, 0.314])
# gated-v31 (requests R39 / R40): the opening for every recognised person except P04. The list is explicit and is a stated
# judgment, not the outcome of a rule (the threshold of the other data set would also half-close P10's first session and
# P05, and P10 gains from the opening in every order: reports/track2/v31-returning-real.md, mac-requests.md R38 / R40).
V31_EXEMPT = {"people": ["P04"],
              "reason": "A judgment, not a rule. P04 is the single outlier of the ten released people: its teacher reaches 59.6 / 44.7 % on "
                        "acquisition / online windows against 72.9 / 72.2 % for the other nine; the agreement between the teacher's three "
                        "streams is below 0.20 in each of its sessions as a stranger and nobody else is below 0.22; and its own held-out "
                        "sessions lose with the opening. Every other recognised person gets the opening."}
# v32s (request R53): constants of the three pieces (reports/track2/spread-package.md, "Port into the package")
V32_EA_K0 = 5.0
V32_GATE_FIXED = {"lo": -1000.0, "hi": -999.0, "gmin": 0.5, "t_min": 30, "c": 0.0}       # s = 1 from the 31st window: g x 0.5
V32_GATE_A50 = {"lo": 0.15, "hi": 0.277, "gmin": 0.5, "t_min": 30, "c": 0.0}            # form A50 (returning-bed.md, follow-up 2)
V32_PEXP = {"g": 1.0, "T": 5.0, "k": 3}
# v33 (request R64): the teacher term of the product schedule x 1.5 (reports/track2/maxstack.md, piece a) and what the pair was
# selected on (the model card says it in these words)
V33_TEACH = [0.075, 0.2055, 0.261, 0.234, 0.192, 0.123, 0.033]
V33_SELECTION = dict(
    pieces="the schedule's teacher term x 1.5 (piece a) and the teacher's crop-mean posterior (piece k), on top of gated-v32sa",
    selected_on="the ten released people (reports/track2/maxstack.md): five pieces measured together and each left out on real fold "
                "packages, then the pruned pair P* = v32sa + a + k measured on its own",
    result_against_gated_v32sa="ten strangers: -0.21 / -0.02 / +0.10 (s.e. 0.065, 7 up / 3 down) / +0.14 local points (recording order / "
                               "grouped by task / random permutation / runs shuffled); sixteen recognised sessions of P04 and P10: "
                               "+0.10 / +0.03 / -0.04 / -0.03; the nested estimate (arm chosen on nine people, scored on the tenth) "
                               "+0.11 (0.06)",
    bar="the study's declared bar (+0.25 under the permutation) was NOT met; the pair was built as a candidate by the coordinator's "
        "decision (requests R60, R63)",
    fitted="nothing new: every array and network file is gated-v32sa's (all 2,655 released windows of the ten people; teacher "
           "alignment prior 5)")
# v34 (requests R67, R68): the night pipeline's port form M1 multiplied into gated-v32sa's output at the fixed weight 0.05
# (reports/track2/standalone-night.md, "Port spec"; reports/track2/chain-v34.md). night.pt = track2/v34_night_blob.py from
# the four encoders trained on all ten people (track2/v34_night_modal.py, fold ALL, seeds 0-3) and the two read-outs fitted
# on all ten (track2/v34_night_static.py); its sha256 is checked at packaging (config fit.night_sha256).
V34_NIGHT = {"w": 0.05, "file": "night.pt", "src": "artifacts/track2/night-v34-all.pt"}
V34_SELECTION = dict(
    pieces="the night pipeline M1 (an independent causal pipeline: own whitening, four small encoders trained with random "
           "rotations of the whitened sensor space, two cross-person read-outs, its own in-stream learner with run-group balance) "
           "multiplied into gated-v32sa's final output at weight 0.05",
    selected_on="the ten released people (reports/track2/standalone-night.md): the pipeline's design and the form M1 (the smallest "
                "of five forms within 0.1 of the best, a rule declared before the stage-2 numbers) were chosen on these people's "
                "leave-one-person-out scores; the weight 0.05 is the value every leave-one-person-out fold chose in stage 1, fixed "
                "before the stage-2 runs",
    result_against_gated_v32sa="stage 2 (fold encoders y1, stored gated-v32sa streams, fixed weight 0.05): ten strangers +0.28 / "
                               "+0.41 / +0.49 (s.e. 0.27) / +0.67 local person points (recording order / grouped by task / random "
                               "permutation, ten draws / runs shuffled, ten draws); sixteen recognised sessions of P04 and P10: "
                               "-0.08 / -0.12 / +0.23 / +0.58; with the streaming reference night_ref.py in place of the stored-stream "
                               "simulation (reports/track2/night-check-mac.md) +0.26 / +0.48 / +0.49 / +0.68 and -0.15 / -0.09 / +0.28 / "
                               "+0.57; the gain sits in the people the package finds hardest (P05, P04, P03), and the weight is close "
                               "to where the combination turns negative on the recognised sessions (w = 0.1: -0.4 to -1.0)",
    bar="the stage's declared go bar (+0.5 nested under the permutation on the strangers) was met only by other weightings; the "
        "fixed-weight form was ported by the coordinator's decision (requests R67, R68)",
    fitted="new: night.pt (four encoders and two linear read-outs, all 2,655 released windows of the ten people); every other "
           "array and network file is gated-v32sa's")
# v34b: gated-v34 with w = 0.04 (the review's post-hoc look, REVIEW-v34.md sections 4.2-4.3 and 5).
V34B_SELECTION = dict(
    V34_SELECTION,
    pieces="the night pipeline M1 (as in gated-v34: same code, same night.pt) multiplied into gated-v32sa's final output at weight "
           "0.04 instead of gated-v34's 0.05; nothing else differs from gated-v34",
    weight="0.04 instead of 0.05, chosen after the stage-2 numbers were known (post hoc, reports/track2/adversarial-review/"
           "REVIEW-v34.md sections 4.2, 4.3 and 5): a leave-one-person-out choice over a grid in steps of 0.01 picks 0.04 in "
           "seven of the ten folds and on all ten people; at 0.04 all eight side x order cells of stage 2 are better than at 0.05 "
           "(strangers +0.53 / +0.52 / +0.51 / +0.70, recognised +0.22 / +0.07 / +0.36 / +0.75 local person points); and 0.04 "
           "is further from the calibration cliff (if the night outputs are 1.5 times sharper on new data, the recognised gain "
           "vanishes at 0.05)",
    evidence="reports/track2/chain-v34b.md (equivalence on 15 folds x 4 orders and the checks of this ZIP), reports/track2/chain-v34.md")
# v34c: gated-v34b with w = 0.02, the second ticket of the 21 Nov upload (reports/track2/cpol-21nov-policy.md, request R76).
V34C_SELECTION = dict(
    V34B_SELECTION,
    pieces="the night pipeline M1 (as in gated-v34 and gated-v34b: same code, same night.pt) multiplied into gated-v32sa's final "
           "output at weight 0.02 instead of gated-v34b's 0.04; nothing else differs from gated-v34b",
    weight="0.02 instead of gated-v34b's 0.04, for a second upload next to gated-v34b (reports/track2/cpol-21nov-policy.md, "
           "requests R74 and R76): 0.02 is the robust end of the weight range. On the stored streams it stays above gated-v32sa on "
           "both sides under every perturbation tried (night outputs up to 3 times sharper, up to 15% of the night answers "
           "confidently wrong), while at 0.04 the recognised gain falls to about zero (+0.01) if the night is 2 times sharper; "
           "measured, 0.02 is below 0.04 on the strangers (permutation +0.40 against +0.51) and above it on the recognised "
           "sessions in recording order (+0.30 against +0.15). The value was on stage 2's grid (0.02 / 0.05 / 0.1), so it was seen before it was chosen. "
           "Chosen as the pair partner of gated-v34b in the policy model of cpol-21nov-policy.md (P(first) of the pair 0.322 "
           "against 0.296 with gated-v32sa as the second package), not as a better single package",
    evidence="reports/track2/chain-v34c.md (equivalence on 15 folds x 4 orders and the checks of this ZIP), reports/track2/chain-v34b.md, "
             "reports/track2/cpol-21nov-policy.md")
# v34t6 / v34t4 (20 Nov): gated-v34b with the product schedule's teacher exponents (sched.teach) x 6 / x 4, exactly as arms T6 / T4
# of track2/sbig_lib.py scale them; night weight 0.04, code, night.pt and every array unchanged (reports/track2/chain-v34t.md).
V34T_FACTORS = {"pnpl-proteus-gated-v34t6": 6.0, "pnpl-proteus-gated-v34t4": 4.0}


def v34t_sched(k):
    return dict(V29_SCHED, teach=[float(v) * k for v in V29_SCHED["teach"]])       # sbig_lib.make_arm's expression


_V34T_WHY = ("a larger weight of the population teacher against the in-session heads. It is an upside bet for the last sealed "
             "upload (21 Nov), taken by the coordinator when gated-v34b stood at "
             "0.860; it is not a setting that scores better on the released people, where it scores lower (see "
             "result_against_gated_v34b). The case for it is external: on other data sets a larger teacher term gains "
             "({bed}; reports/track2/spread-big.md), and the bet is that the sealed new people respond more like those than our "
             "ten released people do, which the released data cannot settle. {choice}")
V34T6_SELECTION = dict(
    V34B_SELECTION,
    pieces="gated-v34b (the night pipeline M1 multiplied into gated-v32sa's final output at weight 0.04: same code, same night.pt) "
           "with the seven teacher exponents of the product schedule (config sched.teach) multiplied by 6; nothing else differs "
           "from gated-v34b",
    teacher_term="sched.teach x 6 (arm T6 of reports/track2/spread-big.md): " + _V34T_WHY.format(
        bed="x 6 against x 1 on a PhysionetMI-type bed of 109 people: +1.41 (s.e. 0.12) points",
        choice="The factor is one of five arms measured on the ten released people (x 3, x 4, x 6, x 4 with the heads x 0.7, x 10), "
               "so it was seen before it was chosen; x 6 had the highest chance of first place in that report's pricing model, "
               "which rests on a declared assumption (the sealed newcomers respond as the external beds do with probability 0.2), "
               "and the report's own rule did not recommend it (+0.019 / +0.022 against +0.02 required)"),
    result_against_gated_v34b="measured on stored per-window outputs, nothing re-run (reports/track2/tarm-night.md: arm T6 x night "
                              "M1^0.04 against gated-v32sa x M1^0.04): ten strangers -0.62 / -0.28 / -0.36 (s.e. 0.09; 1 person up, "
                              "8 down) / -0.56 local person points (recording order / grouped by task / random permutation, ten "
                              "draws / runs shuffled, ten draws); sixteen recognised sessions of P04 and P10: -0.00 / -0.09 / -0.01 / "
                              "-0.15; 4.4% of the strangers' decisions and 0.6% of the recognised ones differ from gated-v34b's "
                              "under the permutation; the teacher term and the night term add in the mean (interaction +0.19, s.e. 0.20)",
    evidence="reports/track2/chain-v34t.md (equivalence on 15 folds x 4 orders and the checks of this ZIP), reports/track2/tarm-night.md, "
             "reports/track2/spread-big.md, reports/track2/chain-v34b.md")
V34T4_SELECTION = dict(
    V34B_SELECTION,
    pieces="gated-v34b (the night pipeline M1 multiplied into gated-v32sa's final output at weight 0.04: same code, same night.pt) "
           "with the seven teacher exponents of the product schedule (config sched.teach) multiplied by 4; nothing else differs "
           "from gated-v34b",
    teacher_term="sched.teach x 4 (arm T4 of reports/track2/spread-big.md): " + _V34T_WHY.format(
        bed="x 4 against x 1 on a PhysionetMI-type bed of 109 people: +1.24 (s.e. 0.09) points",
        choice="The factor is one of five arms measured on the ten released people (x 3, x 4, x 6, x 4 with the heads x 0.7, x 10), "
               "so it was seen before it was chosen; x 4 is the smaller dose of the same bet as gated-v34t6 (x 6), with about a "
               "third of its measured cost on the ten strangers under the permutation; that report's own rule recommended neither"),
    result_against_gated_v34b="measured on stored per-window outputs, nothing re-run (reports/track2/tarm-night.md: arm T4 x night "
                              "M1^0.04 against gated-v32sa x M1^0.04): ten strangers -0.28 / -0.08 / -0.11 (s.e. 0.11; 4 people up, "
                              "6 down) / -0.17 local person points (recording order / grouped by task / random permutation, ten "
                              "draws / runs shuffled, ten draws); sixteen recognised sessions of P04 and P10: +0.07 / +0.04 / +0.02 / "
                              "-0.07; 3.0% of the strangers' decisions and 0.4% of the recognised ones differ from gated-v34b's "
                              "under the permutation; the teacher term and the night term add in the mean (interaction +0.12, s.e. 0.19)",
    evidence="reports/track2/chain-v34t.md (equivalence on 15 folds x 4 orders and the checks of this ZIP), reports/track2/tarm-night.md, "
             "reports/track2/spread-big.md, reports/track2/chain-v34b.md")
RECOL_RUNS = ("rt-recol-s0", "rt-recol-s3", "rt-recol-s6", "rt-recol-s9")      # seeds 0-2, 3-5, 6-8, 9-11
HOLD = "-noP04P09"


def runid_path(prefix, hold=False):
    """Encoder blob of a package: the shipped ones are committed next to the packages, rebuilt ones go to runid/."""
    tag = HOLD if hold else ""
    return f"artifacts/track2/runid/{prefix}{RUNID}{tag}.pt" if prefix else f"artifacts/track2/runid-{RUNID}{tag}.pt"


def recol_path(prefix, hold=False):
    tag = HOLD if hold else ""
    return f"artifacts/track2/pop/{prefix}pop-recol{tag}.pt" if prefix else f"artifacts/track2/pop-recol{tag}.pt"


# night.pt (stage `night`; request R85). The training recipe is pinned where the shipped encoders were trained from:
# track2/v34_night_modal.Y1 (= train_cfg of track2/night_port_cfg.json) and track2/v34_night_train.train_seed
# (torch.manual_seed(seed), numpy generator 1000 + seed). Pinned here: the fold, the seeds and the card.
NIGHT_FOLD = "ALL"            # night_core.test_mask holds out nobody: all ten released people, all 2,655 windows
NIGHT_SEEDS = [0, 1, 2, 3]
NIGHT_GPU = "NVIDIA A10"      # card of the shipped encoders (pnpl-track2-v34:/done/mine_ALL_s*.json). Modal's pool "A10G" hands out
#                               NVIDIA A10 and NVIDIA A10G cards; a training repeats bit for bit on the same model only
NIGHT_TRIES = 3               # launches: a seed that ran on another model is trained again, in its own folder of the volume
NIGHT_VOL = "pnpl-track2-v34"
NIGHT_SHA256 = "3189dab22a30e9ea57cba761458561690b589767c36076e2cde28407187b94fd"     # artifacts/track2/night-v34-all.pt


def night_path(prefix):
    """night.pt source of a package: the shipped file is committed next to the packages; a rebuilt one goes to its own folder
    under the same file name (torch.save writes the file name into the archive, so only then can the bytes be equal)."""
    return f"artifacts/track2/night/{prefix}v34/night-v34-all.pt" if prefix else V34_NIGHT["src"]


def night_jobs(tag, seeds=NIGHT_SEEDS):
    """Jobs of track2/v34_night_modal.py::main: [kind, fold, seed, folder prefix on the volume]. Kind "mine" is the job that
    trained the shipped encoders (one container per seed)."""
    return [["mine", NIGHT_FOLD, int(s), tag] for s in seeds]


def _packages(prefix):
    """Packages: name -> fit configuration (proteus_package.fit). The first four are the sealed
    candidates; the warm-up build (key "exclude") is fitted without the warm-up test people, so its
    live warm-up score is an honest external check of this pipeline."""
    return {
        "pnpl-proteus-gated-v8": {**B, **deep_cfg(prefix)},
        "pnpl-proteus-xsub-v7": {**A, **deep_cfg(prefix)},
        "pnpl-proteus-gated-personal-v9": {**B, **deep_cfg(prefix), "personal_min_post": 0.1,
                                           "personal": f"artifacts/track2/personal/{prefix}final"},
        "pnpl-proteus-xsub-v5": {**A, **deep_cfg(prefix, fbc_reve=False)},
        "pnpl-proteus-warmup-v7": {**A, **deep_cfg(prefix, tag=WARMUP_TAG), "exclude": WARMUP_EXCLUDE},
        # v7 + 0.25 x REVE-Large (one crop); ships the fp16 REVE-Large encoder (~780 MB), which the worker
        # does not stage. Not adopted (LOSO 66.51 vs 66.19, 4/10 people up); built to test the upload limit.
        "pnpl-proteus-xsub-v10-revel": {**A, **deep_cfg(prefix), "revel_w": 0.25, "revel_crops": 1,
                                        "revel": f"artifacts/track2/deep-pilot/{prefix}final-reve-large-lora16.pt",
                                        "revel_base": "artifacts/track2/deep-pilot/reve-large-base-fp16.safetensors"},
        # v11 = v7 / v8 / v9 with REVE-Base at 6 seeds x 3 crops (the worker runs about 2x the A100 speed)
        "pnpl-proteus-xsub-v11": {**A, **deep_cfg(prefix, reve6=True)},
        "pnpl-proteus-gated-v11": {**B, **deep_cfg(prefix, reve6=True)},
        "pnpl-proteus-gated-personal-v11": {**B, **deep_cfg(prefix, reve6=True), "personal_min_post": 0.1,
                                            "personal": f"artifacts/track2/personal/{prefix}final"},
        "pnpl-proteus-warmup-v11": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True), "exclude": WARMUP_EXCLUDE},
        # v12 = v11 + 0.25 x InceptionMI (6 seeds x 3 crops): LOSO +0.54 over xsub-v11, 6/10 people up
        "pnpl-proteus-xsub-v12": {**A, **deep_cfg(prefix, reve6=True, inc=True)},
        # gated-v11 + InceptionMI; gate proxy (track2/v12_gate.py) S1k2 +2.1, S1k3 +0.8, S3 +0.45 over gated-v11.
        # Shipped B settings; a personal-head weight override is one key here, e.g. {**B, "w_max": 0.3, ...}.
        "pnpl-proteus-gated-v12": {**B, **deep_cfg(prefix, reve6=True, inc=True)},
        # bracketing variants for the visible-score plan (docs/track2/SUBMISSION.md). Towards unseen people:
        # less weight on the per-person classical heads (gate proxy at w_max 0.3: S1k2 -0.8, S1k3 0, S3 +1.3;
        # higher w_max gains nothing on represented people). Towards represented people: + per-person deep models.
        "pnpl-proteus-gated-v12-w03": {**B, "w_max": 0.3, **deep_cfg(prefix, reve6=True, inc=True)},
        "pnpl-proteus-gated-personal-v12": {**B, **deep_cfg(prefix, reve6=True, inc=True), "personal_min_post": 0.1,
                                            "personal": f"artifacts/track2/personal/{prefix}final"},
        "pnpl-proteus-warmup-v12": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True),
                                    "exclude": WARMUP_EXCLUDE},
        # v17 = v16 with a gated teacher for the in-session head (reports/track2/insession-teacher-gated2.json): the
        # three-stream population model (tri3, deterministic final fit) teaches the head for strangers, the package
        # itself for people it recognises (max of router gate and deep person gate, times their agreement); the
        # head's exponents (1.0 / 0.3) shrink by half for recognised people. v15 simulator folds vs gated-v15-cal:
        # all-LOSO +5.31, easy +5.35, Scherer day 2 +0.58, P04/P10 later sessions +1.20.
        "pnpl-proteus-gated-v17": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {"view": "tsg", "gamma": 4.0, "beta": 3.0, "min_n": 12,
                                                 "t_full": 90.0, "sinkhorn": 8, "teacher": "pop", "known_shrink": 0.5,
                                                 "heads": [{"part": "offdiag", "lam": 0.1, "alpha": 1.0},
                                                           {"part": "diag", "lam": 0.3, "alpha": 0.3}]}},
        # v18 = v17 with co-taught heads (reports/track2/insession-search-r3.json, insession-stream3-eval.json): each
        # head is fitted a second time on the teacher times the other head's first-round output (the package is
        # left out of what the heads teach each other); the teacher gate is the running mean of the recognition
        # gate, clip((mean - 0.3) / 0.4, 0, 1); exponents shrink by 0.75 x gate. v15 simulator folds vs
        # gated-v15-cal: all-LOSO +7.10, easy +6.42, Scherer day 2 +0.30, P04/P10 later sessions +0.94.
        "pnpl-proteus-gated-v18": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {"view": "tsg", "gamma": 4.0, "beta": 3.0, "min_n": 12,
                                                 "t_full": 90.0, "sinkhorn": 8, "teacher": "pop", "co": True,
                                                 "known_shrink": 0.75, "gate_lo": 0.3, "gate_width": 0.4,
                                                 "heads": [{"part": "offdiag", "lam": 0.1, "alpha": 1.0},
                                                           {"part": "diag", "lam": 0.3, "alpha": 0.3}]}},
        # v19 = v18 with two more co-taught heads that act for strangers only: delay-embedded covariances ("aug")
        # and the slow-potential view ("erp") (reports/track2/insession-stream5-var.json; four heads are +0.4 to
        # +1.0 over two on each of four teacher seed sets). v15 simulator folds vs gated-v15-cal: all-LOSO +7.95,
        # easy +6.78, Scherer day 2 -0.25, P04/P10 later sessions +1.00.
        "pnpl-proteus-gated-v19": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": V19_INS},
        "pnpl-proteus-warmup-v19h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True),
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": V19_INS},
        # v20 = v19 made robust to the delivery order (the organizers no longer guarantee chronological delivery; under a
        # shuffled order v19 loses most of its gain): un-centred student views and state-local balancing
        # (submission.RobustHeads; reports/track2/insession-search-r4.json)
        "pnpl-proteus-gated-v20": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10}},
        "pnpl-proteus-warmup-v20h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True),
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": {**V19_INS, "robust": True, "state_k": 10}},
        # v21 = v20 + order detector and soft switch between time-local and state-local balancing (RobustHeads "auto";
        # reports/track2/insession-search-r5.json): unseen people +8.10 chronological, +4.44 random permutation,
        # +6.21 runs shuffled, +7.19 grouped by task on the harness
        "pnpl-proteus-gated-v21": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05}},
        "pnpl-proteus-warmup-v21h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True),
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.02}},
        # v22 = v21 with the classical heads fitted under permuted re-centring (head_perm 2): for recognised people the
        # base loses about 4 points under a random permutation of a session's windows, from the views' running
        # re-centring and the running balance; permuted-fit heads + the robust heads lift the worst case over the four
        # delivery orders by about +1 for known people and leave strangers unchanged (insession-search-r7.json)
        "pnpl-proteus-gated-v22": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05}},
        # v23 = v22 with the person-conditioned networks retrained on every window aligned twice, in recording order
        # and under a random permutation of its session (track2/pop_known_permea.py, split ALL). Honest recognised-
        # people test S1k2 (known-order.json): +0.7 under a random permutation, +0.3 runs shuffled, +0.4 grouped by
        # task, -0.4 chronological against the v22 design
        "pnpl-proteus-gated-v23": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05}},
        # v24 = v23 + round 10 (insession-search-r10.json, RobustHeadsX): heads on the teacher network's features for
        # unrecognised streams, the un-scaled state vector, detector-gated retrospective re-balancing of the targets
        "pnpl-proteus-gated-v24": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05, **V24_X}},
        # v25 = v24 + amplitude guard (a window more than 8x away from the stream's median amplitude is kept out of
        # the teacher's alignment and of the heads; no released window reaches 8x, so measured results are unchanged)
        # + the heads' stores as arrays (same outputs, less time per window)
        "pnpl-proteus-gated-v25": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0}},
        # v26 = v25 + round 11 (insession-search-r11.json; RobustHeadsX xpart / back): the teacher-feature views have
        # their regression on the top four state components removed, the covariance heads and the teacher-feature
        # heads re-teach each other (six passes, weight 0.5), and the heads' recognition gate opens at 0.6 (width 0.3)
        "pnpl-proteus-gated-v26": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X}},
        # v27 (in progress) = v26 + a quarter of the cumulative mean in the final output's balance (round 11b)
        # + sf_recognise: a stream the deep person classifier recognises (running mean of its gate above 0.97 after
        # 20 windows) is routed and gated as that person even when the classical router names someone else
        # (known-failure-analysis.md); further additions are listed in reports/track2/STATE.md as they are adopted
        "pnpl-proteus-gated-v27": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                   "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X}},
        # v27 candidates with further ingredients of the joint test (reports/track2/stack-v27.md):
        #   v27m = v27 + population metric of the covariance heads (rank 32, c 10)
        #   v27s = v27m + recognised-stream stack (product teacher, known_shrink 0.6, teacher-feature heads half open)
        "pnpl-proteus-gated-v27m": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}}},
        "pnpl-proteus-gated-v27s": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "known_teacher": "prod",
                                                  "known_shrink": 0.6, "xknown": 0.5}},
        #   v27r = v27m + two-view covariance heads (round 15: rank-20 tangent view next to the full-rank one)
        "pnpl-proteus-gated-v27r": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20}},
        #   v27rs = v27r + recognised-stream stack (as v27s)
        "pnpl-proteus-gated-v27rs": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                     "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                     "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                     "pcond2_bf16": True, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                   "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                   "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v28 (14 Nov) = the v27rs composition under its upload name: v26 + ocw 0.25 + sf_recognise + population metric
        # + two-view covariance heads (rank-20 tangent view) + recognised-stream stack (product teacher, known_shrink
        # 0.6, teacher-feature heads half open). Evidence: loso-order-v27r.json (strangers), known-splits2.md (16
        # recognised test sessions), stack-v27.md, insession-search-r15.json
        "pnpl-proteus-gated-v28": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                   "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                 "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                 "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v29 (14 Nov) = v28 + run-identity vector (every stream, not gated by the order detector) + product schedule b
        # + the re-coloured teacher with the acquisition read-out; v28's recognition. Evidence: stack-v29.md (ten
        # strangers +1.19 / +1.32 / +1.52 / +1.04 on the replay of the fold packages), runtype-teacher.md
        "pnpl-proteus-gated-v29": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                   "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                   "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "pop": recol_path(prefix), "rid": runid_path(prefix), "sched": V29_SCHED,
                                   "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                 "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                 "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                 "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v29k = v29 + the either-or recogniser of released people (known4.md: 16 returning sessions +0.03 / +0.19 /
        # +0.78 / +0.63 against the v28 composition, strangers within 0.05). sf_recognise stays in the configuration
        # and is skipped while the recogniser is on, so {"rec": null} is exactly v29.
        "pnpl-proteus-gated-v29k": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": recol_path(prefix), "rid": runid_path(prefix), "sched": V29_SCHED, "rec": V29_REC,
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                  "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v29t = v29 with the v28 teacher file (attribution of the new teacher in the fold tests; not an upload candidate)
        "pnpl-proteus-gated-v29t": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt", "rid": runid_path(prefix),
                                    "sched": V29_SCHED,
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                  "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v29kt (14 Nov, request R14) = v29k with the teacher file of gated-v28 (the deterministic tri3 fit), everything else
        # identical: the hedge if the sealed score cannot tell "the stack did not transfer" from "the new teacher cost".
        # Fold evidence: variant o-v29kt (reports/track2/chain-v29.json). Its rebuild question is v28's (stage pop).
        "pnpl-proteus-gated-v29kt": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                     "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                     "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                     "pcond2_bf16": True, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt", "rid": runid_path(prefix),
                                     "sched": V29_SCHED, "rec": V29_REC,
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                   "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                   "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # its hold-out build: warmup-v29h with the teacher file of warmup-v28h (no recogniser in a hold-out build, see v29h)
        "pnpl-proteus-warmup-v29kth": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True), "head_perm": 2,
                                       "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                       "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                       "rid": runid_path(prefix, hold=True), "sched": V29_SCHED,
                                       "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                     "auto_bal_step": 0.02, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                     "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                     "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v30 (15 Nov; request R30, evidence reports/track2/chain-v30-real.md, stack-v30.md, v30-slow.md) = v29k + two pieces, each
        # behind its own key (absent or null = v29k arithmetic): "wm" the window-mean multiplier of the blend for unrecognised
        # streams (five arrays fitted by proteus_package.fit on the package's training windows) and "rvh" the REVE-feature head
        # for unrecognised streams (nothing fitted). Teacher, encoder, recogniser, networks and classical fit are v29k's.
        #   gated-v30   = v29k + wm + rvh   (fold variant o-v30b)
        #   gated-v30a  = v29k + wm         (fold variant o-v30a; the nested twin)
        #   warmup-v30h = warmup-v29h + wm  (hold-out build of both: the hold-out design has no person-conditioned networks,
        #                 so the REVE head has no path there; it supersedes the afternoon build warmup-v30ah, which has the
        #                 same arrays and the piece-1 inference file)
        "pnpl-proteus-gated-v30a": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": recol_path(prefix), "rid": runid_path(prefix), "sched": V29_SCHED, "rec": V29_REC, "wm": V30_WM,
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                  "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        "pnpl-proteus-gated-v30": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": recol_path(prefix), "rid": runid_path(prefix), "sched": V29_SCHED, "rec": V29_REC, "wm": V30_WM, "rvh": V30_RVH,
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                  "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v31 (16 Nov; requests R36, R38, R39, R40; evidence reports/track2/returning-bed.md follow-up 2, v31-returning-real.md)
        # = gated-v30 + the adaptive opening of the heads on recognised streams (key "agate", form A75) for every recognised
        # person except P04 (agate.exempt, an explicit list: V31_EXEMPT). Nothing is fitted; every array and network file is
        # gated-v30's. The sharpened recogniser rule (rec.sharp) is NOT in it. No hold-out build is defined: the hold-out design
        # has no recognised stream (w_max 0, no recogniser, no person-conditioned networks), so the key could not act there and
        # "warmup-v31h" would be warmup-v30h with another inference file.
        "pnpl-proteus-gated-v31": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "sf_recognise": {"thr": 0.97, "nmin": 20, "route": True, "known": True},
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": recol_path(prefix), "rid": runid_path(prefix), "sched": V29_SCHED, "rec": V29_REC, "wm": V30_WM, "rvh": V30_RVH,
                                    "agate": {**V31_AGATE, "exempt": V31_EXEMPT},
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                  "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        "pnpl-proteus-warmup-v30h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True), "head_perm": 2,
                                      "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                      "pop": recol_path(prefix, hold=True), "rid": runid_path(prefix, hold=True), "sched": V29_SCHED, "wm": V30_WM,
                                      "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                    "auto_bal_step": 0.02, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                    "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                    "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # hold-out build of v29 (fitted without P04 / P09: encoder, teacher trunk and read-out, classical part, networks).
        # It is the stranger-only design (w_max 0, no person-conditioned networks): the recogniser has no path into an
        # answer there, so a "v29kh" would be this package answer for answer and is not defined.
        "pnpl-proteus-warmup-v29h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True), "head_perm": 2,
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": recol_path(prefix, hold=True), "rid": runid_path(prefix, hold=True), "sched": V29_SCHED,
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.02, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                   "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                   "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        # v28n = the stranger-only twin of v28 (review of v28: a nested second upload measures the recognised-side
        # ingredients exactly): v28 without sf_recognise and without the recognised-stream stack
        "pnpl-proteus-gated-v28n": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True, "head_perm": 2,
                                    "pcond2": f"artifacts/track2/v15/{prefix}final-pe/pcond.pt", "pcond2_agree": True,
                                    "pcond2_bf16": True, "budget_off": True,
                                    "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-plain.pt",
                                    "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                  "auto_bal_step": 0.05, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                  "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20}},
        "pnpl-proteus-warmup-v28h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True), "head_perm": 2,
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.02, **V24_X, "amp_guard": 8.0, **V26_X, **V27_X,
                                                   "wmap": {"rank": 32, "c": 10.0}, "heads": V27R_HEADS, "rank_k": 20,
                                                   "known_teacher": "prod", "known_shrink": 0.6, "xknown": 0.5}},
        "pnpl-proteus-warmup-v26h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True), "head_perm": 2,
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.02, **V24_X, "amp_guard": 8.0, **V26_X}},
        "pnpl-proteus-warmup-v24h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True), "head_perm": 2,
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.02, **V24_X}},
        "pnpl-proteus-warmup-v22h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True), "head_perm": 2,
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": {**V19_INS, "robust": True, "state_k": 10, "auto": True, "z0": 2.0, "z1": 4.0,
                                                   "auto_bal_step": 0.02}},
        # honest end-to-end check of the v18 design: warmup-v12 (fitted without P04/P09) + the population model
        # trained without P04/P09 as teacher + co-taught heads (no personal heads here, so the gate stays at 0)
        "pnpl-proteus-warmup-v18h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True),
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "pop": f"artifacts/track2/pop/{prefix}pop-tri3-det-noP04P09-plain.pt",
                                     "insession": {"view": "tsg", "gamma": 4.0, "beta": 3.0, "min_n": 12,
                                                   "t_full": 90.0, "sinkhorn": 8, "teacher": "pop", "co": True,
                                                   "known_shrink": 0.75, "gate_lo": 0.3, "gate_width": 0.4,
                                                   "heads": [{"part": "offdiag", "lam": 0.1, "alpha": 1.0},
                                                             {"part": "diag", "lam": 0.3, "alpha": 0.3}]}},
        # honest end-to-end check of the in-session head inside a package: warmup-v12 (fitted without P04/P09)
        # + the v16 head and budget_off; compare with warmup-v12 on the P04/P09 streams
        "pnpl-proteus-warmup-v16h": {**A, **deep_cfg(prefix, tag=WARMUP_TAG, reve6=True, inc=True),
                                     "exclude": WARMUP_EXCLUDE, "budget_off": True,
                                     "insession": {"view": "tsg", "gamma": 4.0, "beta": 3.0, "min_n": 12,
                                                   "t_full": 90.0, "sinkhorn": 8,
                                                   "heads": [{"part": "offdiag", "lam": 0.1, "alpha": 0.75},
                                                             {"part": "diag", "lam": 0.3, "alpha": 0.15}]}},
        # + per-person router log-prior fitted by leave-one-person-out (P04 hub, reports/track2/rep-agree.md):
        # gate proxy vs gated-v12 S1k2 0.00, S1k3 -0.27, S3 +1.16; vs gated-personal-v12 -0.79 / -0.28 / +2.38
        "pnpl-proteus-gated-v12-cal": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True},
        "pnpl-proteus-gated-personal-v12-cal": {**B, **deep_cfg(prefix, reve6=True, inc=True), "personal_min_post": 0.1,
                                                "personal": f"artifacts/track2/personal/{prefix}final",
                                                "router_calibrate": True},
        # v13: gated-personal-v12-cal with per-person InceptionMI and REVE added, every personal deep branch
        # (S, F, I, R) = 0.5 general + 0.5 routed personal, personal fine-tunes at 60 epochs on all of each
        # person's released sessions (reports/track2/personal-deep-v13.md, row "+IR@60 mix 0.5"): vs
        # gated-personal-v12-cal S1k2 +0.66, S1k3 +1.09, half-session -0.08, S3 +0.65 (under the +1.0 rule; built
        # on request as a sealed-slot candidate). The REVE mix pass runs in bfloat16 on CUDA (as the REVE models
        # were evaluated), which keeps it at about 116 ms per window on an A100 (fp32: 157-160 ms)
        "pnpl-proteus-gated-personal-v13-mix": {**B, **deep_cfg(prefix, reve6=True, inc=True), "personal_min_post": 0.1,
                                                "personal": f"artifacts/track2/pdeep/{prefix}final60",
                                                "personal_inc": f"artifacts/track2/pdeep/{prefix}final60",
                                                "personal_reve": f"artifacts/track2/pdeep/{prefix}final60",
                                                "personal_mix": 0.5, "personal_mix_bf16": True,
                                                "router_calibrate": True},
        # gated-v12-cal with the ShallowNet/FBCNet terms from one jointly trained person-conditioned network each
        # (shared trunk + shrunk per-person FiLM/head deltas, session augmentation; 16 seeds 0-7 and 100-107),
        # routed by the network's own person classifier with the shipped gate (reports/track2/pcond.md): vs
        # gated-v12-cal pooled seeds S1k2 +0.78, S1k3 +1.54, S3 -0.15 (confirmation rule passed)
        "pnpl-proteus-gated-pcond-cal": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                         "pcond": f"artifacts/track2/pcond/{prefix}final/pcond.pt"},
        # v15 (reports/track2/v15.md, row K7): all four deep branches person-conditioned (ShallowNet / FBCNet routed by
        # their own person classifier, InceptionMI / REVE by the summed S + F evidence; seed sets A + B: S32 F32 I12
        # R12), and the classical routed term only where the CAR router and the S + F evidence agree. Pooled seeds vs
        # gated-v12-cal: S1k2 +0.68, S1k3 +1.29, Scherer day 2 +1.92, S3 -0.04. Short of the +1.5 / +2.0 bars.
        "pnpl-proteus-gated-v15-cal": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                       "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                       "pcond2_bf16": True},
        # v16 = gated-v15-cal + the label-free in-session head (reports/track2/insession-search-r2.json: two
        # soft-label kernel-ridge heads on the off-diagonal and diagonal entries of the tsg view; on the v15
        # simulator folds all-LOSO +3.85 in hindsight / +3.27 to +3.85 nested, easy +5.00, Scherer day 2 +1.04,
        # P04/P10 later sessions +0.36; single-head round 1: +3.37 / +2.89 nested) and budget_off (a sealed run that overruns is
        # Failed and costs no slot; a transient stall must not drop branches, reports/track2/fullscale-rehearsal.json).
        # Same weights as gated-v15-cal; identical output for the first 12 windows of every stream.
        "pnpl-proteus-gated-v16": {**B, **deep_cfg(prefix, reve6=True, inc=True), "router_calibrate": True,
                                   "pcond2": f"artifacts/track2/v15/{prefix}final/pcond.pt", "pcond2_agree": True,
                                   "pcond2_bf16": True, "budget_off": True,
                                   "insession": {"view": "tsg", "gamma": 4.0, "beta": 3.0, "min_n": 12,
                                                 "t_full": 90.0, "sinkhorn": 8,
                                                 "heads": [{"part": "offdiag", "lam": 0.1, "alpha": 0.75},
                                                           {"part": "diag", "lam": 0.3, "alpha": 0.15}]}},
    }




def packages(prefix):
    """_packages + the v32s pair, derived from gated-v31's definition.
    v32s (17 Nov; request R53, evidence reports/track2/spread-package.md arm S-a, spread-package-mac.md) = gated-v31 +
    three constants-only pieces, nothing fitted: the teacher's alignment prior ea_k0 2 -> 5 (pop.pt rewritten at packaging,
    "pop_ea_k0"), the opening of recognised streams other than P04 fixed at 0.5 from the 31st window ("agate" with thresholds
    below any agreement; gated-v32sa: the adaptive form A50 instead), and the person-expert mix X6 for streams the
    recogniser does not accept ("pexp"). Not in it: the schedule's teacher term x 1.5."""
    P = _packages(prefix)
    v31 = P["pnpl-proteus-gated-v31"]
    for name, ag in (("pnpl-proteus-gated-v32s", V32_GATE_FIXED), ("pnpl-proteus-gated-v32sa", V32_GATE_A50)):
        P[name] = {**v31, "agate": {**ag, "exempt": V31_EXEMPT}, "pop_ea_k0": V32_EA_K0, "pexp": dict(V32_PEXP)}
    # v33 (17 Nov; requests R60, R63, R64; reports/track2/maxstack.md, arm P*) = gated-v32sa + the schedule's teacher term x 1.5
    # (config sched.teach) + the teacher's crop-mean posterior (key "k3p", PopBranch.step; inference file from commit 7339c7e).
    # Nothing fitted. "selection" goes into the model card only (proteus_package.declarations).
    P["pnpl-proteus-gated-v33"] = {**P["pnpl-proteus-gated-v32sa"], "k3p": True, "sched": dict(V29_SCHED, teach=list(V33_TEACH)),
                                   "selection": V33_SELECTION}
    # v34 (18 Nov; requests R67, R68) = gated-v32sa + the night pipeline M1 at weight 0.05 (key "night", NightBranch; file
    # night.pt, the only new fitted part). "selection" goes into the model card only.
    # A prefixed rebuild takes the night.pt of stage `night` (night_path); without a prefix it is the committed file, as before.
    P["pnpl-proteus-gated-v34"] = {**P["pnpl-proteus-gated-v32sa"], "night": dict(V34_NIGHT, src=night_path(prefix)), "selection": V34_SELECTION}
    # v34b (18 Nov) = gated-v34 with the night weight 0.04 instead of 0.05 and nothing else changed (same code, same night.pt;
    # reports/track2/chain-v34b.md, reports/track2/adversarial-review/REVIEW-v34.md section 4.3).
    P["pnpl-proteus-gated-v34b"] = {**P["pnpl-proteus-gated-v34"], "night": dict(V34_NIGHT, w=0.04, src=night_path(prefix)), "selection": V34B_SELECTION}
    # v34c (18 Nov; requests R74, R76) = gated-v34b with the night weight 0.02 instead of 0.04 and nothing else changed (same
    # code, same night.pt; reports/track2/chain-v34c.md, reports/track2/cpol-21nov-policy.md).
    P["pnpl-proteus-gated-v34c"] = {**P["pnpl-proteus-gated-v34b"], "night": dict(V34_NIGHT, w=0.02, src=night_path(prefix)), "selection": V34C_SELECTION}
    # v34t6 / v34t4 (20 Nov) = gated-v34b with sched.teach x 6 / x 4 and nothing else changed (same code, same night.pt, night
    # weight 0.04; reports/track2/chain-v34t.md, reports/track2/tarm-night.md, reports/track2/spread-big.md).
    for name, sel in (("pnpl-proteus-gated-v34t6", V34T6_SELECTION), ("pnpl-proteus-gated-v34t4", V34T4_SELECTION)):
        P[name] = {**P["pnpl-proteus-gated-v34b"], "sched": v34t_sched(V34T_FACTORS[name]), "selection": sel}
    return P

def run(cmd, env=None, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, env={**os.environ, **(env or {})}, **kw)


def fold_key(fold):
    return fold.replace(":", "_").replace("+", "_")


def ledger_add(name, gpu, seconds, note):
    import fcntl
    import time
    p = ROOT / "reports/track2/deep-modal-ledger.json"
    with open(ROOT / "reports/track2/.deep-modal-ledger.lock", "w") as lock:  # shared with modal_deep.py
        fcntl.flock(lock, fcntl.LOCK_EX)
        L = json.load(open(p)) if p.exists() else []
        L.append(dict(name=name, gpu=gpu, gpu_seconds=seconds, est_usd=seconds / 3600 * PRICE[gpu],
                      when=time.strftime("%Y-%m-%d %H:%M"), note=note))
        json.dump(L, open(p, "w"), indent=1)


def deep_apps_alive():
    out = subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True, cwd=ROOT)
    try:
        return [a for a in json.loads(out.stdout) if a["description"] == "pnpl-track2-deep" and not a["stopped_at"]]
    except (json.JSONDecodeError, KeyError):
        return [None]  # unknown: assume alive


def fetch_run(name, cfg, seeds, folds, gpu):
    """Rebuild the local outputs of a modal_deep.py job from the volume (/runs/<name>/): the blob
    (final folds) or /tmp/deep_raw_<name>.json (LOSO folds), plus a ledger entry. False if incomplete."""
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="pnpl-fetch-"))
    r = subprocess.run([MODAL, "volume", "get", "--force", DEEP_VOL, f"/runs/{name}/", str(tmp)],
                       capture_output=True, cwd=ROOT)
    d = tmp / name if (tmp / name).is_dir() else tmp
    keys = [fold_key(f) for f in folds]
    if r.returncode or not all((d / f"{k}.json").exists() for k in keys):
        shutil.rmtree(tmp)
        return False
    results = [json.load(open(d / f"{k}.json")) for k in keys]
    secs = sum(x["seconds"] for x in results)
    if len(folds) == 1 and (d / f"{keys[0]}.pt").exists():
        DEEP.mkdir(parents=True, exist_ok=True)      # a run repeated after an interruption before any job had written here
        shutil.copy(d / f"{keys[0]}.pt", DEEP / f"{name}.pt")
        print("[deep] fetched", DEEP / f"{name}.pt", flush=True)
    json.dump(dict(name=name, cfg={**cfg, "seeds": seeds, "gpu": gpu}, results=results, gpu_seconds=secs),
              open(f"/tmp/deep_raw_{name}.json", "w"))
    L = json.load(open(ROOT / "reports/track2/deep-modal-ledger.json"))
    if not any(x["name"] == name for x in L):  # the client may have logged it before dropping
        ledger_add(name, gpu, secs, "recovered from the Modal volume after a dropped client")
    shutil.rmtree(tmp)
    return True


def modal_job(j, name, folds, logdir, wait_s=5 * 3600):
    """One modal_deep.py job, detached. If the client drops, poll the volume until the remote run
    finishes (finished folds are kept there), and relaunch once if no run is left alive."""
    import time
    gpu = j.get("gpu", "A10G")
    fold_list = folds.split(",") if folds else PEOPLE
    job = [dict(name=name, cfg=j["cfg"], seeds=j["seeds"])]
    cmd = [MODAL, "run", "--detach", "track2/modal_deep.py", "--kind", j["kind"], "--gpu", gpu,
           "--jobs", json.dumps(job)] + (["--folds", folds] if folds else [])
    log = Path(logdir) / f"{name}.log"
    if fetch_run(name, j["cfg"], j["seeds"], fold_list, gpu):  # finished earlier (e.g. before a crash)
        return
    for attempt in range(2):
        print("+", " ".join(cmd), ">", log, flush=True)
        with open(log, "a") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0 and "ERROR" not in log.read_text():
            return
        print(f"[deep] {name}: client exited {rc}; polling the volume", flush=True)
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if fetch_run(name, j["cfg"], j["seeds"], fold_list, gpu):
                return
            if not deep_apps_alive():
                break
            time.sleep(120)
        if fetch_run(name, j["cfg"], j["seeds"], fold_list, gpu):
            return
    raise RuntimeError(f"{name}: incomplete after relaunch, see {log}")


def run_jobs(specs, logdir, parallel):
    """specs: (job, name, folds) triples, run concurrently (each is one Modal app)."""
    from concurrent.futures import ThreadPoolExecutor
    Path(logdir).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max(1, parallel)) as ex:
        for f in [ex.submit(modal_job, j, n, fo, logdir) for j, n, fo in specs]:
            f.result()


def selected(args):
    pk = packages(args.prefix)
    return {k: v for k, v in pk.items() if not args.only or k in args.only.split(",")}


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def hf_download(repo, rev):
    """`hf download <repo> --revision <rev>` (the whole snapshot into the Hugging Face cache) with the `hf` of the running
    interpreter's environment: the documented commands run .venv/bin/python without activating .venv, so `hf` need not be on
    PATH (request R86). Without that executable, the same download through huggingface_hub's Python API."""
    for d in (Path(sys.executable).parent, Path(PY).parent):
        if (d / "hf").exists():
            return run([d / "hf", "download", repo, "--revision", rev])
    print(f"+ huggingface_hub.snapshot_download({repo!r}, revision={rev!r})", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download(repo, revision=rev)


def _window_weights(n_ch, n_t):
    """Fixed weights of the fifth fingerprint sum (a closed form, so no random generator is involved): a reordered channel or
    a shifted window moves the weighted sum even when the plain sums stay."""
    import numpy as np
    c, t = np.meshgrid(np.arange(n_ch, dtype=np.float64), np.arange(n_t, dtype=np.float64), indexing="ij")
    return np.sin(1.0 + 0.7 * c + 0.013 * t * (c + 1.0))


def windows_sha256():
    """sha256 of the window file this machine's rebuild uses (the encoders of stage night must have read the same file)."""
    return file_sha256(WINDOWS)


def window_fingerprint(path):
    """What WINDOWS_FINGERPRINT records of a window file: the sha256 of every array except X (with dtype and shape), and per
    window of X the float64 sums  s1 = sum x, a1 = sum |x|, s2 = sum x^2, s3 = sum w x, a3 = sum |w x|  (w: _window_weights)."""
    import hashlib
    import numpy as np
    d = np.load(path, allow_pickle=False)
    meta = {k: dict(dtype=str(d[k].dtype), shape=list(d[k].shape), sha256=hashlib.sha256(np.ascontiguousarray(d[k]).tobytes()).hexdigest())
            for k in sorted(d.files) if k != "X"}
    X = d["X"]
    w = _window_weights(*X.shape[1:])
    sums = {k: [] for k in ("s1", "a1", "s2", "s3", "a3")}
    for i in range(0, len(X), 256):
        x = X[i:i + 256].astype(np.float64)
        wx = x * w
        for k, v in (("s1", x.sum((1, 2))), ("a1", np.abs(x).sum((1, 2))), ("s2", (x * x).sum((1, 2))),
                     ("s3", wx.sum((1, 2))), ("a3", np.abs(wx).sum((1, 2)))):
            sums[k] += [float(e) for e in v]
    return dict(meta=meta, X=dict(dtype=str(X.dtype), shape=list(X.shape), **sums))


def windows_within_tolerance(fp, ref, rtol=WINDOWS_RTOL):
    """(ok, message): fingerprint fp of a window file against the pinned file's ref. Metadata must be identical; per window,
    |s1 - s1_ref| <= rtol a1_ref, |s2 - s2_ref| <= rtol s2_ref and |s3 - s3_ref| <= rtol a3_ref. One float32 step in every
    sample of a window moves these sums by at most 2.4e-7 of the absolute sum, so rtol 1e-6 passes last-bit differences and
    refuses another filter, window, channel order or scale."""
    if fp["meta"] != ref["meta"]:
        bad = sorted(k for k in set(fp["meta"]) | set(ref["meta"]) if fp["meta"].get(k) != ref["meta"].get(k))
        return False, f"metadata arrays differ: {bad}"
    if (fp["X"]["dtype"], fp["X"]["shape"]) != (ref["X"]["dtype"], ref["X"]["shape"]):
        return False, f"X is {fp['X']['dtype']} {fp['X']['shape']}, the pinned file's {ref['X']['dtype']} {ref['X']['shape']}"
    worst = 0.0
    for s, a in (("s1", "a1"), ("s2", "s2"), ("s3", "a3")):
        for v, r, scale in zip(fp["X"][s], ref["X"][s], ref["X"][a]):
            worst = max(worst, abs(v - r) / max(abs(scale), 1e-30))
    if worst > rtol:
        return False, f"X differs beyond the tolerance: largest relative change of a window sum {worst:.2e} > {rtol:.0e}"
    return True, f"metadata identical, X within the tolerance (largest relative change of a window sum {worst:.2e} <= {rtol:.0e})"


def check_windows(path=None):
    """Check the window file against the pin: True if its sha256 is WINDOWS_SHA256 (bit for bit), False if it is another
    extraction within the tolerance of WINDOWS_FINGERPRINT (printed as a NOTE); stops otherwise."""
    path = Path(path or WINDOWS)
    h = file_sha256(path)
    if h == WINDOWS_SHA256:
        return True
    ok, msg = windows_within_tolerance(window_fingerprint(path), json.loads(Path(WINDOWS_FINGERPRINT).read_text()))
    if not ok:
        raise SystemExit(f"[data] {path.name}: sha256 {h}, not the pinned {WINDOWS_SHA256}, and {msg}. "
                         "Extract it again with `reproduce data --rebuild-data`.")
    print(f"[data] NOTE: {path.name} has sha256 {h}, not the pinned {WINDOWS_SHA256} (the Mac extraction every shipped model "
          f"was trained on); {msg}. This is the last-bit difference of an extraction on another platform (Linux x86-64: "
          "reports/track2/chain-v34-rebuild.md, finding 4). Every network trained on it is another draw of its recipe, so "
          "night.pt and the other trained files will not come back bit for bit; docs/track2/METHOD.md, 'Reproducibility'.", flush=True)
    return False


def windows_from_release():
    """--data-from-release, when the window file is missing: the asset WINDOWS_ASSET of the GitHub release WINDOWS_RELEASE_TAG
    (release_download) -> WINDOWS, accepted only with the pinned sha256 (bit for bit; no fingerprint tolerance). True if it is
    in place; False (with a message) if it cannot be had, and the stage extracts it; stops on a file with another sha256."""
    part = WINDOWS.with_name(WINDOWS.name + ".release")
    print(f"[data] --data-from-release: fetching {WINDOWS_ASSET} from the GitHub release {WINDOWS_RELEASE_TAG} of {RELEASE_REPO}",
          flush=True)
    try:
        how = release_download(WINDOWS_RELEASE_TAG, WINDOWS_ASSET, part)
    except Exception as e:      # noqa: BLE001 - no release, no asset, offline or no access: extract instead
        part.unlink(missing_ok=True)
        print(f"[data] could not fetch {WINDOWS_ASSET} from the release {WINDOWS_RELEASE_TAG} ({e}); extracting it from the "
              "PROTEUS release instead", flush=True)
        return False
    got = file_sha256(part)
    if got != WINDOWS_SHA256:
        part.unlink()
        raise SystemExit(f"[data] the {WINDOWS_ASSET} of the release {WINDOWS_RELEASE_TAG} has sha256 {got}, not the pinned "
                         f"{WINDOWS_SHA256}: refused and removed. Run without --data-from-release to extract it.")
    part.replace(WINDOWS)
    print(f"[data] {WINDOWS_ASSET} fetched with {how} from the release {WINDOWS_RELEASE_TAG}: sha256 {WINDOWS_SHA256} equals "
          "the pinned value (the file every shipped model was trained on); extraction skipped", flush=True)
    return True


def stage_data(args):
    for d in ("vendor/competition-main", "vendor/competition"):  # pinned harness checkouts (scripts/bootstrap.sh)
        assert (ROOT / d / "benchmark_utils").is_dir(), f"{d} missing: run scripts/bootstrap.sh"
    assert Path(PY_OFFICIAL).exists(), ".venv-official2 missing: run scripts/bootstrap.sh"
    from track2.deep_reve import HF_REVISIONS      # the training code loads the model at exactly this revision
    assert HF_REVISIONS["brain-bzh/reve-base"] == HF_PINS["brain-bzh/reve-base"] and HF_REVISIONS["brain-bzh/reve-large"] == REVEL_REV
    for repo, rev in HF_PINS.items():  # into ~/.cache/huggingface; modal_deep.py uploads these snapshots
        hf_download(repo, rev)
    run([PY, "-m", "track2.download_proteus"])  # resumes; verifies every checksum
    dl = ROOT / "data/track2/official/Dreyer2026Proteus/download"
    dl.mkdir(parents=True, exist_ok=True)
    link = dl / "nm000290"
    if not link.exists():
        link.symlink_to(os.path.relpath(RELEASE, dl))
    (dl / "nemar_nm000290_1.0.0_success_download.txt").write_text("success")
    rebuild = args.force or getattr(args, "rebuild_data", False)
    if WINDOWS.exists() and not rebuild:
        if file_sha256(WINDOWS) == WINDOWS_SHA256:
            print(f"[data] using the existing {WINDOWS}: sha256 "
                  f"{WINDOWS_SHA256} equals the pinned value (the file every shipped model was trained on); extraction skipped "
                  "(--rebuild-data extracts it again)", flush=True)
            return
        print(f"[data] {WINDOWS.name} exists with another sha256 than the pinned one; extraction skipped (--rebuild-data "
              "extracts it again), checking it against the pinned file's fingerprint", flush=True)
        check_windows(WINDOWS)
        return
    if getattr(args, "data_from_release", False) and not rebuild and windows_from_release():
        return
    run([PY_OFFICIAL, "track2/official_extract.py", "--harness", "vendor/competition-main",
         "--task", "_motor_imagery_stream", "--out", WINDOWS])
    if check_windows(WINDOWS):
        print(f"[data] {WINDOWS.name} extracted: sha256 {WINDOWS_SHA256} equals the pinned value, bit for bit")


def stage_deep(args):
    p = args.prefix
    sel = selected(args)
    tags = [("", "ALL")] if any("exclude" not in c for c in sel.values()) else []
    if any("exclude" in c for c in sel.values()):  # the honest warm-up build
        tags.append((WARMUP_TAG, "EXCL:" + "+".join(WARMUP_EXCLUDE)))
    specs = []
    for tag, folds in tags:
        for j in DEEP_JOBS:
            out = DEEP / f"{p}{j['name']}{tag}.pt"
            if out.exists() and not args.force:
                print(f"[deep] {out.name} exists, skipped")
                continue
            specs.append((j, f"{p}{j['name']}{tag}", folds))
    need_revel = any("revel" in c for c in sel.values())
    if need_revel and (not (DEEP / f"{p}{REVEL_JOB['name']}.pt").exists() or args.force):
        specs.append((REVEL_JOB, f"{p}{REVEL_JOB['name']}", "ALL"))
    run_jobs(specs, args.logdir, args.parallel)
    for tag, _ in tags:
        fb = DEEP / f"{p}final-fbcnet-ea{tag}"
        run([PY, "-m", "track2.deep_fbcnet_branch", "export", f"{fb}.pt", f"{fb}-plain.pt"])
        run([PY, "-m", "track2.deep_fbcnet_branch", "verify", f"{fb}.pt", f"{fb}-plain.pt"])
        inc = DEEP / f"{p}final-inceptionmi-ea{tag}"
        run([PY, "-m", "track2.deep_inception_branch", "export", f"{inc}.pt", f"{inc}-plain.pt"])
        run([PY, "-m", "track2.deep_inception_branch", "verify", f"{inc}.pt", f"{inc}-plain.pt"])
        for name in REVE6[:2]:
            run([PY, "-m", "track2.reve_branch", "embed", DEEP / f"{p}{name}{tag}.pt"])
        merge_reve([DEEP / f"{p}{n}{tag}.pt" for n in REVE6[:2]], DEEP / f"{p}{REVE6[2]}{tag}.pt")
    if not need_revel:
        return
    run([PY, "-m", "track2.reve_branch", "embed", DEEP / f"{p}{REVEL_JOB['name']}.pt"])
    fp16 = DEEP / "reve-large-base-fp16.safetensors"
    if not fp16.exists():  # shipped encoder: the published weights in float16 (upcast to float32 at load)
        hf_download(REVEL_REPO, REVEL_REV)
        run([PY, "-c", "import glob, os; from safetensors.torch import load_file, save_file; "
             f"src = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--brain-bzh--reve-large/snapshots/{REVEL_REV}/model.safetensors'))[0]; "
             f"save_file({{k: v.half().contiguous() for k, v in load_file(src).items()}}, '{fp16}')"])


def stage_loso(args):
    """Leave-one-person-out probabilities behind the v12 LOSO score, retrained under the prefix,
    then the v12 LOSO score of the rebuilt runs next to the committed ones."""
    p = args.prefix
    specs = []
    jobs = [j for j in LOSO_JOBS if not args.only or j["name"] in args.only.split(",")]
    if args.order == "run":  # today's worker order in training too (the 25 Oct audit-/audit2- runs)
        jobs = [dict(j, cfg={k: v for k, v in j["cfg"].items() if k != "ea_order"}) for j in jobs]
    elif args.order == "deploy":  # shipped training order, held-out person aligned in the worker's run order
        jobs = [dict(j, cfg={**j["cfg"], "ea_order_test": "run"}) for j in jobs]
    for j in jobs:
        out = ROOT / f"reports/track2/deep-probs-{p}{j['name']}.json"
        if out.exists() and not args.force:
            print(f"[loso] {out.name} exists, skipped")
            continue
        specs.append((j, f"{p}{j['name']}", ""))
    run_jobs(specs, args.logdir, args.parallel)
    for j, name, _ in specs:
        run([PY, "-m", "track2.deep_run", "--collect", name])
    if len(jobs) < len(LOSO_JOBS):  # a subset (e.g. a second replicate for the run-to-run spread)
        return
    cl = ROOT / f"data/track2/official/loso/{p}classical_v10_v4.npz"
    if not cl.exists() or args.force:  # deterministic CPU; own feature cache so nothing stale is reused
        run([PY, "track2/proteus_xsub.py", "--blocks", "+".join(VIEWS), "--grid", json.dumps(CLASSICAL_GRID),
             "--bal-steps", "0.02", "--out", ROOT / f"data/track2/official/loso/{p}classical_v10_v4.json",
             "--save-probs", cl],
            env={"PNPL_PROTEUS_UV": "1", "PNPL_FEATS_DIR": str(ROOT / f"data/track2/official/{p}feats_uv")})
    run([PY, "-c", "import json, numpy as np; from track2 import v7_reference as v; "
         f"a = np.load('{CLASSICAL_LOSO}'); b = np.load('{cl}'); "
         "print('[loso] classical max |dP|', float(np.abs(a['P'] - b['P']).max())); "
         f"r = dict(shipped=v.evaluate(v.v12_probs(), ref='v11'), rebuilt=v.evaluate(v.v12_probs('{p}', classical_npz='{cl}'), ref='v11')); "
         "print(json.dumps(r, indent=1)); "
         f"json.dump(r, open('{ROOT}/reports/track2/reproduce-loso-{p.rstrip('-')}.json', 'w'), indent=1)"])


def merge_reve(srcs, out):
    """One REVE-LoRA blob holding the seeds of several blobs trained on the same people and recipe."""
    import numpy as np
    import torch
    blobs = [torch.load(s, map_location="cpu", weights_only=False) for s in srcs]
    for b in blobs[1:]:
        assert b["cfg"] == blobs[0]["cfg"] and b["people"] == blobs[0]["people"], "blobs differ in recipe"
        assert b["ch_names"] == blobs[0]["ch_names"] and np.allclose(b["prior"], blobs[0]["prior"])
    merged = dict(blobs[0], seeds=[s for b in blobs for s in b["seeds"]], states=[st for b in blobs for st in b["states"]])
    if any("gpu" in b for b in blobs):
        merged["gpu"] = [b.get("gpu") for b in blobs]
    torch.save(merged, out)
    print(f"[deep] {out.name}: seeds {merged['seeds']}")


def stage_personal(args):
    p = args.prefix
    if not any("/personal/" in str(c.get("personal", "")) for c in selected(args).values()):
        print("[personal] no selected package needs it, skipped")
        return
    dest = PERSONAL / f"{p}final"
    if (dest / "fbcnet-P10.pt").exists() and not args.force:
        print(f"[personal] {dest} complete, skipped")
        return
    import time
    # detached; the 20 fine-tunes write to the volume pnpl-track2-personal as they finish
    rc = subprocess.run([MODAL, "run", "--detach", "track2/modal_personal.py::final", "--prefix", p,
                         "--dest", f"{p}final"], cwd=ROOT).returncode
    raw = dest / "train"
    raw.mkdir(parents=True, exist_ok=True)
    for _ in range(90):  # up to 3 h if the client dropped
        run([MODAL, "volume", "get", "--force", "pnpl-track2-personal", f"/{p}final/", raw])
        got = raw / f"{p}final" if (raw / f"{p}final").is_dir() else raw
        if len(list(got.glob("*-P??.json"))) == 20:
            break
        print(f"[personal] client exited {rc}; {len(list(got.glob('*-P??.json')))}/20 on the volume, waiting")
        time.sleep(120)
    secs = sum(json.load(open(f))["seconds"] for f in got.glob("*-P??.json"))
    print(f"[personal] {secs / 3600:.2f} L4-hours (${secs / 3600 * PRICE['L4']:.2f})")
    if (raw / f"{p}final").is_dir():  # some CLI versions keep the remote directory name
        raw = raw / f"{p}final"
    for person in [f"P{i:02d}" for i in range(1, 11)]:
        shutil.copy(raw / f"shallow-{person}.pt", dest / f"shallow-{person}.pt")
        run([PY, "-m", "track2.deep_fbcnet_branch", "export", raw / f"fbcnet-{person}.pt", dest / f"fbcnet-{person}.pt"])


def stage_pdeep(args):
    """v13 per-person fine-tunes of all four deep branches (gated-personal-v13-mix)."""
    p = args.prefix
    sel = selected(args)
    if not any(c.get("personal_inc") or c.get("personal_reve") for c in sel.values()):
        print("[pdeep] no selected package needs it, skipped")
        return
    dest = PDEEP / f"{p}final60"
    if (dest / "reve-P10.pt").exists() and not args.force:
        print(f"[pdeep] {dest} complete, skipped")
        return
    import time
    rc = subprocess.run([MODAL, "run", "--detach", "track2/modal_pdeep.py::final", "--prefix", p,
                         "--dest", f"{p}final60"], cwd=ROOT).returncode
    raw = dest / "train"
    raw.mkdir(parents=True, exist_ok=True)
    for _ in range(120):  # up to 4 h if the client dropped
        run([MODAL, "volume", "get", "--force", "pnpl-track2-pdeep", f"/{p}final60/", raw])
        got = raw / f"{p}final60" if (raw / f"{p}final60").is_dir() else raw
        if len(list(got.glob("*-P??.json"))) == 40:
            break
        print(f"[pdeep] client exited {rc}; {len(list(got.glob('*-P??.json')))}/40 on the volume, waiting")
        time.sleep(120)
    secs = sum(json.load(open(f))["seconds"] for f in got.glob("*-P??.json"))
    print(f"[pdeep] {secs / 3600:.2f} A10G-hours (${secs / 3600 * PRICE['A10G']:.2f})")
    run([PY, "-m", "track2.pdeep_final", "export", got, dest])


def stage_pcond(args):
    """Person-conditioned ShallowNet + FBCNet on all released windows (gated-pcond-cal): Modal A10G jobs
    (track2/pcond_modal.py::final, volume pnpl-track2-pcond), fetched and exported to plain torch."""
    p = args.prefix
    if not any(c.get("pcond") for c in selected(args).values()):
        print("[pcond] no selected package needs it, skipped")
        return
    dest = ROOT / f"artifacts/track2/pcond/{p}final"
    if (dest / "pcond.pt").exists() and not args.force:
        print(f"[pcond] {dest / 'pcond.pt'} exists, skipped")
        return
    import time
    rc = subprocess.run([MODAL, "run", "--detach", "track2/pcond_modal.py::final", "--dest", f"{p}final"],
                        cwd=ROOT).returncode
    raw = dest / "train"
    raw.mkdir(parents=True, exist_ok=True)
    for _ in range(120):  # up to 4 h if the client dropped
        run([MODAL, "volume", "get", "--force", "pnpl-track2-pcond", f"/{p}final/", raw])
        got = raw / f"{p}final" if (raw / f"{p}final").is_dir() else raw
        if len(list(got.glob("shallow-s*.pt"))) == 2 and len(list(got.glob("fbcnet-s*.pt"))) == 4:
            break
        print(f"[pcond] client exited {rc}; waiting for the volume")
        time.sleep(120)
    run([PY, "-m", "track2.pcond_final", "export", got, dest / "pcond.pt"])
    run([PY, "-m", "track2.pcond_final", "verify", got, dest / "pcond.pt"])


V15_SPEC = "S=plain,F=plain,I=plain,R=plain"   # test-time variant per branch (reports/track2/v15.md), set below
V15_SEEDS = {"shallow": 4, "fbcnet": 8, "inceptionmi": 6, "reve": 6}  # blobs per network for sets A + B


def stage_v15(args):
    """v15 person-conditioned networks on all released windows (gated-v15-cal): Modal A10G jobs
    (track2/v15_modal.py::final, volume pnpl-track2-v15), fetched, exported to plain torch and verified."""
    p = args.prefix
    if not any(c.get("pcond2") for c in selected(args).values()):
        print("[v15] no selected package needs it, skipped")
        return
    if any("final-pe/" in str(c.get("pcond2", "")) for c in selected(args).values()):
        stage_v15_pe(args)
    if not any("final/" in str(c.get("pcond2", "")) for c in selected(args).values()):
        return
    dest = ROOT / f"artifacts/track2/v15/{p}final"
    if (dest / "pcond.pt").exists() and not args.force:
        print(f"[v15] {dest / 'pcond.pt'} exists, skipped")
        return
    import time
    keys = [kv.split("=")[0] for kv in V15_SPEC.split(",")]
    models = ",".join({"S": "shallow", "F": "fbcnet", "I": "inceptionmi", "R": "reve"}[k] for k in keys)
    rc = subprocess.run([MODAL, "run", "--detach", "track2/v15_modal.py::final", "--dest", f"{p}final",
                         "--models", models], cwd=ROOT).returncode
    if rc and BACKEND == "local":      # nothing trains on after a local launch has ended: do not wait for the volume
        raise RuntimeError(f"v15: the local training ended with exit code {rc}")
    raw = dest / "train"
    raw.mkdir(parents=True, exist_ok=True)
    for _ in range(150):  # up to 5 h if the client dropped
        run([MODAL, "volume", "get", "--force", "pnpl-track2-v15", f"/{p}final/", raw])
        got = raw / f"{p}final" if (raw / f"{p}final").is_dir() else raw
        if all(len(list(got.glob(f"{m}-s*.pt"))) == V15_SEEDS[m] for m in models.split(",")):
            break
        print(f"[v15] client exited {rc}; waiting for the volume")
        time.sleep(120)
    run([PY, "-m", "track2.v15_final", "export", got, dest / "pcond.pt", V15_SPEC])
    run([PY, "-m", "track2.v15_final", "verify", got, dest / "pcond.pt"], env={"HF_HUB_OFFLINE": "1"})


def stage_v15_pe(args):
    """v23: the same networks trained with every window aligned in recording order and under a random permutation
    (track2/pop_known_permea.py::train_pe --split ALL, volume pnpl-track2-known /<prefix>ALL/v15pe)."""
    import time
    import zipfile
    dest = ROOT / f"artifacts/track2/v15/{args.prefix}final-pe"
    if (dest / "pcond.pt").exists() and not args.force:
        print(f"[v15-pe] {dest / 'pcond.pt'} exists, skipped")
        return
    # a prefixed rebuild trains into its own folder of the volume (/<prefix>ALL/v15pe); /ALL/v15pe holds the shipped networks
    vdir = f"/{args.prefix}ALL/v15pe"
    rc = subprocess.run([MODAL, "run", "--detach", "track2/pop_known_permea.py::train_pe", "--split", "ALL"]
                        + (["--dest", f"{args.prefix}ALL"] if args.prefix else []), cwd=ROOT).returncode
    if rc and BACKEND == "local":      # nothing trains on after a local launch has ended: do not wait for the volume
        raise RuntimeError(f"v15-pe: the local training ended with exit code {rc}")
    raw = dest / "train"
    raw.mkdir(parents=True, exist_ok=True)

    def intact(f):
        try:
            return f.exists() and zipfile.ZipFile(f).testzip() is None
        except zipfile.BadZipFile:
            return False
    for _ in range(150):
        ls = subprocess.run([MODAL, "volume", "ls", "pnpl-track2-known", vdir], capture_output=True, text=True)
        names = [x.split("/")[-1] for x in ls.stdout.split() if x.endswith(".pt")]
        if len(names) == sum(V15_SEEDS.values()):
            break
        time.sleep(120)
    for n in names:                               # volume downloads are occasionally truncated: check each archive
        for _ in range(5):
            if intact(raw / n):
                break
            subprocess.run([MODAL, "volume", "get", "--force", "pnpl-track2-known", f"{vdir}/{n}", raw / n])
        assert intact(raw / n), n
    run([PY, "-m", "track2.v15_final", "export", raw, dest / "pcond.pt", V15_SPEC])
    run([PY, "-m", "track2.v15_final", "verify", raw, dest / "pcond.pt"], env={"HF_HUB_OFFLINE": "1"})


def stage_package(args):
    prefix = "" if args.inplace else args.prefix
    for name, cfg in packages(prefix).items():
        if args.only and name not in args.only.split(","):
            continue
        cfg = dict(cfg)
        exclude = cfg.pop("exclude", [])
        out = name if args.inplace else f"repro/{prefix}{name}"
        run([PY, "track2/proteus_package.py", "package", "--name", out, "--config", json.dumps(cfg),
             "--exclude", ",".join(exclude)], env={"PNPL_PROTEUS_UV": "1"})


def release_download(tag, fname, dst):
    """One asset of the GitHub release `tag` of RELEASE_REPO -> dst. With the GitHub tool (`gh release download`, its own
    login) if it is installed, else over HTTPS through the GitHub API (token from GH_TOKEN or GITHUB_TOKEN if set; the
    repository is private until the organizers publish it). Raises if neither works."""
    import tempfile
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    gh, err = shutil.which("gh"), "the GitHub tool `gh` is not installed"
    if gh:
        tmp = Path(tempfile.mkdtemp(prefix="pnpl-release-", dir=dst.parent))
        try:
            r = subprocess.run([gh, "release", "download", tag, "--repo", RELEASE_REPO, "--pattern", fname, "--dir", str(tmp)],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode == 0 and (tmp / fname).exists():
                (tmp / fname).replace(dst)
                return "gh"
            err = f"gh release download exited {r.returncode}: {(r.stderr or r.stdout).strip()[:300]}"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    import urllib.request
    hdr = {"Accept": "application/vnd.github+json", "User-Agent": "pnpl-track2-reproduce"}
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")

    def get(url, accept=None):
        req = urllib.request.Request(url, headers=dict(hdr, **({"Accept": accept} if accept else {})))
        if tok:      # not sent on to the storage host the asset URL redirects to
            req.add_unredirected_header("Authorization", f"Bearer {tok}")
        return urllib.request.urlopen(req, timeout=120)
    try:
        with get(f"https://api.github.com/repos/{RELEASE_REPO}/releases/tags/{tag}") as r:
            assets = [a for a in json.load(r)["assets"] if a["name"] == fname]
        if not assets:
            raise FileNotFoundError(f"release {tag} has no asset {fname}")
        part = dst.with_name(dst.name + ".part")
        with get(assets[0]["url"], "application/octet-stream") as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        part.replace(dst)
        return "https"
    except Exception as e:      # noqa: BLE001 - the caller reports and skips
        dst.with_name(dst.name + ".part").unlink(missing_ok=True)
        raise RuntimeError(f"{err}; HTTPS: {e!r}"[:600]) from e


def shipped_zip(name):
    """The shipped ZIP of a package for stage `compare`: artifacts/track2/<name>.zip if it is here (as before; never written),
    else a copy from the package's GitHub release (RELEASES) in SHIPPED_CACHE, checked against the committed
    artifacts/track2/<name>.sha256. None (with a message saying why) if it cannot be had: the comparison is then skipped."""
    local = ROOT / f"artifacts/track2/{name}.zip"
    if local.exists():
        return local
    pin = ROOT / f"artifacts/track2/{name}.sha256"
    tag = RELEASES.get(name)
    if not pin.exists() or not tag:
        why = f"no committed {pin.name}" if not pin.exists() else f"no GitHub release is listed for it (RELEASES: {', '.join(RELEASES)})"
        print(f"[compare] {name}: the shipped ZIP is not in this checkout ({local.relative_to(ROOT)}) and {why}: "
              "comparison skipped", flush=True)
        return None
    want = pin.read_text().split()[0]
    cached = ROOT / SHIPPED_CACHE / f"{name}.zip"
    if cached.exists() and file_sha256(cached) == want:
        print(f"[compare] {name}: shipped ZIP from {cached.relative_to(ROOT)} (sha256 {want[:8]}... as committed)", flush=True)
        return cached
    print(f"[compare] {name}: the shipped ZIP is not in Git; fetching it from the GitHub release {tag} of {RELEASE_REPO}", flush=True)
    try:
        how = release_download(tag, f"{name}.zip", cached)
    except Exception as e:      # noqa: BLE001
        print(f"[compare] {name}: could not fetch the shipped ZIP ({e}): comparison skipped", flush=True)
        return None
    got = file_sha256(cached)
    if got != want:
        cached.unlink()
        print(f"[compare] {name}: the downloaded ZIP has sha256 {got}, not the committed {want} ({pin.name}); removed, "
              "comparison skipped", flush=True)
        return None
    print(f"[compare] {name}: fetched with {how} to {cached.relative_to(ROOT)}, sha256 {want} as committed", flush=True)
    return cached


def stage_compare(args):
    """Rebuilt (artifacts/track2/repro/<prefix><name>.zip) against shipped (artifacts/track2/<name>.zip)."""
    import copy
    import tempfile
    import zipfile
    import importlib.util
    import numpy as np
    import torch
    sys.path[:0] = [str(ROOT), str(ROOT / "vendor/competition-main")]
    os.environ["PNPL_BUDGET_OFF"] = "1"
    from track2.deep_common import load, order_key, seg_session, cell_score
    X, meta, ch, sf = load()
    order, seg = order_key(meta), seg_session(meta)

    def predict(zpath):
        tmp = Path(tempfile.mkdtemp(prefix="pnpl-repro-"))
        zipfile.ZipFile(zpath).extractall(tmp)
        spec = importlib.util.spec_from_file_location(f"pnpl_repro_{abs(hash(str(zpath)))}", tmp / "submission.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.Solver.__new__(mod.Solver).load_model(dict(sfreq=sf, ch_names=ch, n_chans=len(ch), n_times=480,
                                                               n_classes=3, device="cpu", submission_dir=tmp))
        proba, last = np.empty((len(X), 3)), None
        for i in order:
            if seg[i] != last:
                c = copy.deepcopy(model)
                c.reset_state()
                last = seg[i]
            proba[i] = c.decision(X[i:i + 1])[0]  # what predict() takes the argmax of
        shutil.rmtree(tmp)
        return proba, model.classes[proba.argmax(1)]

    pairs = {}
    for name in packages(""):
        if args.only and name not in args.only.split(","):
            continue
        b = ROOT / f"artifacts/track2/repro/{args.prefix}{name}.zip"
        if not b.exists():
            print(f"[compare] {b} missing, skipped")
            continue
        a = shipped_zip(name)
        if a is None:
            continue
        pairs[name] = (a, b)
    gpu = {}
    if args.gpu and pairs:  # Modal A10G, budget off (track2/modal_compare.py); same streaming protocol
        raw = Path(args.logdir) / "compare-raw.json"
        Path(args.logdir).mkdir(parents=True, exist_ok=True)
        zips = [str(z) for ab in pairs.values() for z in ab]
        run([MODAL, "run", "track2/modal_compare.py", "--zips", ",".join(zips), "--out", raw])
        d = json.load(open(raw))
        for z, k in zip(d["zips"], d["keys"]):
            r = d["results"][k]
            q = np.array(r["proba"])
            gpu[z] = (q, np.array(r["classes"])[q.argmax(1)])
        ledger_add("compare " + ",".join(pairs), "A10G", d["gpu_seconds"], "reproduce compare --gpu")
    res = {}
    for name, (a, b) in pairs.items():
        (qa, pa), (qb, pb) = (gpu[str(a)], gpu[str(b)]) if gpu else (predict(a), predict(b))
        allm = np.ones(len(X), bool)
        res[name] = dict(agreement=float((pa == pb).mean()), max_abs_dp=float(np.abs(qa - qb).max()),
                         mean_abs_dp=float(np.abs(qa - qb).mean()),
                         in_sample_shipped=100 * cell_score(meta, allm, pa)[0],
                         in_sample_rebuilt=100 * cell_score(meta, allm, pb)[0])
        np.savez(ROOT / f"artifacts/track2/repro/{args.prefix}{name}-compare.npz", shipped=qa, rebuilt=qb)
        print(name, json.dumps(res[name]), flush=True)
    out = ROOT / "reports/track2/reproduce-compare.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **res}, indent=1))
    print("wrote", out)


CORPUS_SETS = ["dreyer2023", "lee2019", "physionet", "shin2017a", "shin2017b", "bnci2015004", "wang2022", "shin2018wg"]


def corpus_dirs(prefix):
    """Folders of the external corpus on the volume pnpl-track2-pretrain: per-person files, aligned files."""
    return f"{prefix}corpus", f"{prefix}aligned"


def corpus_report(prefix):
    return ROOT / f"artifacts/track2/pop/{prefix}corpus.json"


def stage_corpus(args):
    """External corpus of the teacher from the publishers' servers (see the module docstring). The shipped corpus
    (/corpus, /aligned: what the shipped teacher was trained on) is never rebuilt in place: without a prefix the stage
    does nothing and `pop` uses the shipped files."""
    p = args.prefix
    if not any(c.get("pop") for c in selected(args).values()):
        print("[corpus] no selected package has a teacher, skipped")
        return
    if not p:
        print("[corpus] no prefix: the shipped corpus on the volume is used as it is")
        return
    rep_ = corpus_report(p)
    if rep_.exists() and not args.force:
        print(f"[corpus] {rep_} exists, skipped")
        return
    root, out = corpus_dirs(p)
    rep_.parent.mkdir(parents=True, exist_ok=True)
    run([MODAL, "run", "track2/modal_pretrain_data.py", "--datasets", ",".join(CORPUS_SETS), "--root", root])   # resumes
    run([MODAL, "run", "track2/modal_pretrain.py", "--mode", "build", "--tag", "sup1", "--datasets", ",".join(CORPUS_SETS),
         "--root", root, "--out", out, "--report", rep_])


def stage_pop(args):
    """Three-stream population model (track2/pop_net.py), the teacher of the in-session head (gated-v17 / v18):
    deterministic fit, seeds 0-11, on the released windows plus the external corpus (Modal volume
    pnpl-track2-pretrain /aligned/sup1_*; built by track2/modal_pretrain_data.py and modal_pretrain.py --mode build,
    see docs/track2/METHOD.md), Modal A10G (track2/pop_modal.py), exported to plain torch (track2/pop_plain.py).
    The honest warm-up variant (path containing noP04P09) is fitted without P04 / P09."""
    p = args.prefix
    need = sorted({c["pop"] for c in selected(args).values() if c.get("pop")})
    if not need:
        print("[pop] no selected package needs it, skipped")
        return
    for dst in need:
        dst = ROOT / dst
        hold = "noP04P09" in dst.name
        if dst.exists() and not args.force:
            print(f"[pop] {dst} exists, skipped")
            continue
        if "pop-recol" in dst.name:     # v29 teacher: re-coloured trunk + read-out refitted on acquisition windows
            pop_recol(args, dst, hold)
            continue
        wdir = ROOT / f"artifacts/track2/pop/{p}final-det{'-noP04P09' if hold else ''}"
        wdir.mkdir(parents=True, exist_ok=True)
        jobs = wdir / "jobs.json"
        out = subprocess.run([str(PY), "-m", "track2.pop_jobs", "holdout-noP04P09" if hold else "final-fit-det"],
                             cwd=ROOT, check=True, capture_output=True, text=True).stdout
        if p:  # prefixed run names: a rebuild never touches the shipped runs on the volume, and a dropped client resumes
            out = json.dumps([dict(j, name=p + j["name"]) for j in json.loads(out)])
        jobs.write_text(out)
        corpus = corpus_dirs(p)[1] if corpus_report(p).exists() else "aligned"   # rebuilt by `corpus`, else the shipped files
        print(f"[pop] external corpus: pnpl-track2-pretrain:/{corpus}")
        run([MODAL, "run", "track2/pop_modal.py::main", "--jobs", f"@{jobs}", "--raw-dir", wdir / "raw",
             "--weights-dir", wdir, "--corpus", corpus] + ([] if p else ["--force"]))
        run([PY, "-m", "track2.pop_plain", "export", wdir, dst])


def volume_get(volume, src, dst):
    """One file from a Modal volume; False if it is not there (yet)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    r = subprocess.run([MODAL, "volume", "get", "--force", volume, src, str(tmp)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dst)
    return True


def wait_volume(volume, pairs, what, minutes=240):
    """Fetch every (src, dst); the trainings run detached under a cloud-side orchestrator, so a dropped client only
    has to call the stage again."""
    import time
    left = list(pairs)
    for _ in range(minutes):
        left = [(s, d) for s, d in left if not volume_get(volume, s, d)]
        if not left:
            return
        print(f"[{what}] waiting for {len(left)} file(s) on {volume}, e.g. {left[0][0]}", flush=True)
        time.sleep(60)
    raise RuntimeError(f"{what}: not on the volume after {minutes} min: {[s for s, _ in left]}")


def pop_recol(args, dst, hold):
    """Teacher of gated-v29 (docs/track2/METHOD.md item 27): four training jobs of three seeds (track2/runtype_modal.py;
    trunk recipe track2.pop_jobs.TRI3 with the deterministic setting, rt = {recol: 0.5}; released windows + the
    external corpus) on fold ALL, or without P04 / P09 for the hold-out build; then track2/runtype_final.py fetches the
    four fits, refits the three read-outs on the acquisition windows of the training rows, folds them into the head
    layers and writes the plain export with its checks. Run names carry the prefix. Without a prefix the stage only
    runs if the committed file is missing; the committed all-people file was trained before the deterministic switch
    existed in track2/runtype_net.py (its JSON names its sources), so a rebuild differs from it as two trainings do."""
    from track2.pop_jobs import SEED_SETS, TRI3
    p = args.prefix
    fold = "EXCL:" + "+".join(WARMUP_EXCLUDE) if hold else "ALL"
    runs = [p + r for r in RECOL_RUNS]
    corpus = corpus_dirs(p)[1] if corpus_report(p).exists() else "aligned"   # rebuilt by `corpus`, else the shipped files
    jobs = [dict(name=r, cfg=dict(net={**TRI3, "deterministic": True}, rt={"recol": 0.5}, corpus=corpus), seeds=sd)
            for r, sd in zip(RECOL_RUNS, SEED_SETS)]
    print(f"[pop] re-coloured teacher, fold {fold}, runs {runs}, external corpus pnpl-track2-pretrain:/{corpus}")
    run([MODAL, "run", "--detach", "track2/runtype_modal.py::main", "--jobs", json.dumps(jobs), "--folds", fold]
        + (["--prefix", p] if p else []))               # finished folds are skipped on the volume
    work = ROOT / f"artifacts/track2/pop/{p}recol{HOLD if hold else ''}"
    wait_volume("pnpl-track2-pop", [(f"/runs/{r}/{fold_key(fold)}.pt", work / "raw" / f"{r}.pt") for r in runs], "pop")
    run([PY, "-m", "track2.runtype_final", "rows=acq", "runs=" + ",".join(runs), f"fold={fold}", f"out={dst}", f"work={work}"])


RUNID_CORPUS = "corpus"     # the launcher's default folder (track2/runid_modal.py::main --corpus): the shipped corpus


def runid_corpus(args):
    """Folder of pnpl-track2-pretrain that the run-identity launcher builds its corpus cache from: --corpus-dir if given, else
    the corpus that stage `corpus` built under this prefix (as stage `pop` decides), else the shipped folder."""
    if getattr(args, "corpus_dir", ""):
        return args.corpus_dir.strip("/")
    return corpus_dirs(args.prefix)[0] if corpus_report(args.prefix).exists() else RUNID_CORPUS


def stage_runid(args):
    """Run-identity encoder of the in-session heads (gated-v29; docs/track2/METHOD.md item 25): recipe RUNID_CFG on the
    released windows (run labels only; fold ALL, or without P04 / P09 for the hold-out build), Modal A10G
    (track2/runid_modal.py; the training repeats bit for bit on an A10G, with or without the deterministic switch: the
    committed blob equals the first all-people run of 14 November tensor for tensor), fetched from the volume pnpl-track2-pop
    /runs/runid-<prefix>q-spd1-t05/. The package builder exports it to plain arrays (track2/runid_plain.py).
    The launcher's job `prep` first builds a cache of the external corpus from a folder of the volume pnpl-track2-pretrain
    (runid_corpus: --corpus-dir, else <prefix>corpus when stage `corpus` built it here, else the shipped folder /corpus). The
    recipe has "ext": [], so the encoder never reads that cache: the folder only has to exist (request R86, finding 5)."""
    p = args.prefix
    need = sorted({c["rid"] for c in selected(args).values() if c.get("rid")})
    if not need:
        print("[runid] no selected package needs it, skipped")
        return
    corpus = runid_corpus(args)
    print(f"[runid] external corpus folder for the launcher's cache: pnpl-track2-pretrain:/{corpus}")
    for dst in need:
        dst = ROOT / dst
        hold = HOLD in dst.name
        if dst.exists() and not args.force:
            print(f"[runid] {dst} exists, skipped")
            continue
        fold = "EXCL:" + "+".join(WARMUP_EXCLUDE) if hold else "ALL"
        src = f"/runs/runid-{p}{RUNID}/{fold_key(fold)}.pt"
        if args.force or not volume_get("pnpl-track2-pop", src, dst):
            run([MODAL, "run", "--detach", "track2/runid_modal.py::main", "--jobs", json.dumps([dict(name=RUNID, cfg={**RUNID_CFG, "deterministic": True})]),
                 "--folds", fold] + (["--prefix", p] if p else []) + (["--corpus", corpus] if corpus != RUNID_CORPUS else []))
            wait_volume("pnpl-track2-pop", [(src, dst)], "runid", minutes=120)
        print(f"[runid] {dst}")


def stage_night(args):
    """night.pt of gated-v34 onward (docs/track2/METHOD.md item 34; the shipped file: reports/track2/chain-v34.md), on all ten
    released people: fold NIGHT_FOLD holds out nobody (night_core.test_mask), 2,655 windows.
      1. the two cross-person read-outs dc / bpt_1 on the CPU, deterministic: track2/night_feats.py (the views of every window,
         -> .cache/track2/night/views.npz), track2/v34_night_static.py;
      2. the four encoders, seeds NIGHT_SEEDS, recipe Y1 of track2/v34_night_modal.py (training loop track2/v34_night_train.py),
         one detached Modal job per seed in the pool "A10G"; every job writes to the volume NIGHT_VOL under /<prefix>enc/ and
         records its card and the sha256 of the window file it read in /<prefix>done/. Finished seeds are fetched, not
         trained again. A seed whose record names another card than NIGHT_GPU is trained again (folders /<prefix>r<k>-enc/),
         at most NIGHT_TRIES launches in all; if that does not help the stage says so and goes on with what it has;
      3. track2/v34_night_blob.py assembles the file; track2/v34_night_check.py compares it with the shipped one (record for
         record; if a tensor differs, also the night branch's answers on the 14 released sessions in four delivery orders).
    Without a prefix the stage does nothing: the committed file is what the shipped packages hold."""
    p = args.prefix
    if not any(c.get("night") for c in selected(args).values()):
        print("[night] no selected package needs it, skipped")
        return
    if not p:
        print(f"[night] no prefix: the shipped file {V34_NIGHT['src']} is used as it is")
        return
    dst = ROOT / night_path(p)
    if dst.exists() and not args.force:
        print(f"[night] {dst} exists, skipped")
        return
    want = windows_sha256()
    if want != WINDOWS_SHA256:
        print(f"[night] NOTE: the window file here has sha256 {want}, not the pinned {WINDOWS_SHA256} (stage data accepted it "
              "within its tolerance): night.pt cannot come back bit for bit", flush=True)
    work = dst.parent
    (work / "enc").mkdir(parents=True, exist_ok=True)
    run([PY, "-m", "track2.night_feats"])
    run([PY, "-m", "track2.v34_night_static", "--folds", NIGHT_FOLD, "--out", work / "static.npz"])
    ls = subprocess.run([MODAL, "volume", "ls", NIGHT_VOL, "/data"], cwd=ROOT, capture_output=True, text=True)
    if WINDOWS.name not in ls.stdout:      # a new workspace: the launcher reads the windows from its volume
        subprocess.run([MODAL, "volume", "create", NIGHT_VOL], cwd=ROOT, capture_output=True)
        run([MODAL, "volume", "put", NIGHT_VOL, WINDOWS, f"/data/{WINDOWS.name}"])
    rec, todo = {}, list(NIGHT_SEEDS)
    tries = 1 if BACKEND == "local" else NIGHT_TRIES      # one machine has one card model: training again cannot change it
    for k in range(tries):
        tag = p if k == 0 else f"{p}r{k}-"
        pairs = {s: [(f"/{tag}{d}/{n}{NIGHT_FOLD}_s{s}.{e}", work / "enc" / f"{NIGHT_FOLD}_s{s}.{e}")
                     for d, n, e in (("enc", "", "pt"), ("enc", "", "npz"), ("done", "mine_", "json"))] for s in todo}
        if args.force:                     # nothing of an earlier run of this prefix may be fetched in place of the new one
            for d in ("enc", "done"):
                subprocess.run([MODAL, "volume", "rm", "-r", NIGHT_VOL, f"/{tag}{d}"], cwd=ROOT, capture_output=True)
        miss = [s for s in todo if args.force or not all([volume_get(NIGHT_VOL, a, b) for a, b in pairs[s]])]
        if miss:
            run([MODAL, "run", "--detach", "track2/v34_night_modal.py::main", "--jobs", json.dumps(night_jobs(tag, miss))])
            wait_volume(NIGHT_VOL, [ab for s in miss for ab in pairs[s]], "night", minutes=90)
        rec.update({s: json.load(open(work / "enc" / f"{NIGHT_FOLD}_s{s}.json")) for s in todo})
        for s in todo:      # the window file of this rebuild (stage data: the pinned file, or an extraction within its tolerance)
            assert rec[s]["data_sha256"] == want, f"night seed {s}: trained on another window file ({rec[s]['data_sha256']}, here {want})"
            print(f"[night] seed {s}: {rec[s]['gpu']}, torch {rec[s]['torch']}, {rec[s]['seconds']} s (volume folder /{tag}enc)", flush=True)
        todo = [s for s in NIGHT_SEEDS if rec[s]["gpu"] != NIGHT_GPU]
        if not todo:
            break
        print(f"[night] seeds {todo} did not run on {NIGHT_GPU}" + (": training them again" if k + 1 < tries else ""), flush=True)
    if todo and BACKEND == "local":
        print(f"[night] NOTE: local backend, card {sorted({rec[s]['gpu'] for s in todo})}: the shipped encoders were trained on "
              f"{NIGHT_GPU} cards and a training repeats bit for bit on the same GPU model only. The weights of seeds {todo} will "
              "differ from the shipped ones in the last bits or more; the decisions are expected to agree as in the rehearsals "
              "(the check below measures it; docs/track2/audit/LOCAL_REPRODUCTION.md, 'Known non-determinism')", flush=True)
    elif todo:
        print(f"[night] NOTE: seeds {todo} ran on another card than the shipped encoders' ({NIGHT_GPU}) in {NIGHT_TRIES} launches; "
              "their weights will differ from the shipped ones in the last bits or more (see the check below)", flush=True)
    secs = sum(r["seconds"] for r in rec.values())
    if BACKEND == "local":
        print(f"[night] {secs / 3600:.2f} GPU-hours on this machine for the fetched encoders")
    else:
        print(f"[night] {secs / 3600:.2f} A10G-hours (${secs / 3600 * PRICE['A10G']:.2f}) for the fetched encoders")
    (work / "train.json").write_text(json.dumps({str(s): rec[s] for s in NIGHT_SEEDS}, indent=1))
    run([PY, "-m", "track2.v34_night_blob", "--enc", work / "enc", "--fold", NIGHT_FOLD, "--seeds", ",".join(str(s) for s in NIGHT_SEEDS),
         "--static", work / "static.npz", "--out", dst])
    run([PY, "-m", "track2.v34_night_check", "auto", dst, "--report", work / "check.json"])


STAGES = dict(data=stage_data, corpus=stage_corpus, deep=stage_deep, personal=stage_personal, pdeep=stage_pdeep,
              pcond=stage_pcond, v15=stage_v15, pop=stage_pop, runid=stage_runid, night=stage_night, package=stage_package,
              compare=stage_compare)
EXTRA = dict(loso=stage_loso)  # not part of `all`: the evidence behind the LOSO numbers, about $12 on Modal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["all", *STAGES, *EXTRA])
    ap.add_argument("--prefix", default="repro-", help="name prefix of rebuilt blobs")
    ap.add_argument("--inplace", action="store_true", help="package: build the shipped packages from the shipped blobs")
    ap.add_argument("--only", default="", help="comma-separated package names (deep, package, compare) "
                    "or LOSO job names (loso)")
    ap.add_argument("--force", action="store_true", help="redo finished outputs")
    ap.add_argument("--rebuild-data", action="store_true", help="data: extract the window file again even if a checked one "
                    "is there (--force does too)")
    ap.add_argument("--data-from-release", action="store_true", help="data: if the window file is missing, download the "
                    f"pinned one from the GitHub release {WINDOWS_RELEASE_TAG} (sha256 checked) instead of extracting it; "
                    "extracts if the release has no such asset (off by default; ignored with --rebuild-data / --force)")
    ap.add_argument("--corpus-dir", default="", help="runid: folder of the Modal volume pnpl-track2-pretrain the launcher "
                    "builds its external-corpus cache from (default: <prefix>corpus if stage corpus built it here, else corpus, "
                    "the shipped folder)")
    ap.add_argument("--order", choices=["recipe", "run", "deploy"], default="recipe",
                    help="loso: EA order as committed (recipe: train and held-out person in task order), "
                    "run (both in run order), deploy (train in task order, held-out person in run order)")
    ap.add_argument("--gpu", action="store_true", help="compare: stream the packages on a Modal A10G (--backend local: on the local GPU)")
    ap.add_argument("--backend", choices=["modal", "local"], default=os.environ.get("PNPL_TRACK2_BACKEND") or "modal",
                    help="where the training stages run: modal (default: Modal apps, as every shipped file was made) or local "
                    "(the same launchers on this machine through track2/local_backend; no Modal account or client; "
                    "docs/track2/audit/LOCAL_REPRODUCTION.md)")
    ap.add_argument("--parallel", type=int, default=4, help="Modal jobs in flight at once (deep, loso)")
    ap.add_argument("--logdir", default=str(ROOT / "artifacts/track2/repro/logs"), help="per-job Modal logs")
    args = ap.parse_args()
    if args.backend != "modal":
        use_backend(args.backend)
    # braindecode's REVE keeps its electrode table in MNE's data folder; if MNE is configured with a folder that does
    # not exist (yet), every local export of a REVE network stops with FileNotFoundError
    try:
        import mne
        if (d := os.environ.get("MNE_DATA") or mne.get_config("MNE_DATA")):
            Path(d).mkdir(parents=True, exist_ok=True)
    except (ImportError, OSError):      # no MNE here, or a configured folder that cannot be created: the exports say so themselves
        pass
    for s in (STAGES if args.stage == "all" else [args.stage]):
        {**STAGES, **EXTRA}[s](args)


if __name__ == "__main__":
    main()
