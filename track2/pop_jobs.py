"""Every run of the population decoder search (track2/pop_net.py), by name: the search log as code.

  .venv/bin/python -m track2.pop_jobs final > jobs.json            # the final 12-seed model
  .venv/bin/python -m track2.pop_jobs tri2-s0 tri2-aug-s0 > jobs.json
  modal run track2/pop_modal.py::main --jobs @jobs.json --raw-dir <dir>
  .venv/bin/python -m track2.pop_collect --raw-dir <dir> --blend tri3 --errcorr tri3 --fusion tri3 --comparisons
Groups (see GROUPS at the end): final, known-S1k2, known-S1k3, known-SCH, final-fit, final-fit-det, feats,
determinism, determinism-strict, ...; licence-clean teachers: <tag>-loso, <tag>-known-S1k2, <tag>-known-S1k3,
<tag>-final-fit, <tag>-holdout-noP04P09 with <tag> = noscherer | noext.

A run is <variant>-s<first seed>; runs of one variant are pooled by track2/pop_collect.py.
Runs marked where="local-mps" were trained on the Mac (python -m track2.pop_net --loso <name>
--device mps --cfg '<json>' --raw-dir <dir>); the others on Modal A10G (tri2-aug-s0, tri2-aug-s3,
tri2-aug-bal-s0, tri2-s3, tri2-full-s0: one H100 container per run, --packed --par 12 --gpu H100;
tri2-s0: --packed --par 6). cfg holds only the keys that differ from track2.pop_net.DEFAULTS. The
six runs with band_design "sharp" were made before the MNE-style band edges became the default.

Stages: (1) osc / slow / dual / dualcat / dual-aux0 / tri: first architectures, sharp bands, no DC.
(2) slowdc-*, slowbal-*, slowlin-*: slow stream alone (DC level, time-locking, balance, linear).
(3) tri2-*: three independent streams; augmentation, person balance, external co-training.
(4) p2-*: single levers on the two power streams (osc + sh) on top of augmentation + balance.
(5) tri3-*: the final recipe (tri3), the external re-colouring test (tri3-rx) and the
    frequency-warp test (tri3f).
"""

import json
import sys

FINAL = ["tri3-s0", "tri3-s3", "tri3-s6", "tri3-s9"]

JOBS = {
    "dual-aux0-s0": dict(seeds=[0, 1, 2],
        cfg={"aux": 0.0, "band_design": "sharp"}),
    "dual-s0": dict(seeds=[0, 1, 2],
        cfg={"band_design": "sharp"}),
    "dualcat-s0": dict(seeds=[0, 1, 2],
        cfg={"fusion": "concat", "band_design": "sharp"}),
    "osc-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc", "band_design": "sharp"}),
    "p2-e200-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "epochs": 200, "ema": 0.999}),
    "p2-ext-bnci-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3, "datasets": ["bnci2015004"]}}),
    "p2-ext-cog-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3, "datasets": ["bnci2015004", "shin2017b", "shin2018wg", "wang2022"]}}),
    "p2-ext-noshared-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.0}}),
    "p2-ext-sh1-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 1.0}}),
    "p2-freq-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "aug_freq": 0.5}),
    "p2-freq-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "aug_freq": 0.5}),
    "p2-mixclass-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "mix_mode": "class"}),
    "p2-nomix-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "mixup": 0.0}),
    "p2-smooth2-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "smooth": 0.2}),
    "p2-wide-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh", "joint": 0.0, "fusion": "mean", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "m": 48, "sh_filt": 64}),
    "slow-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "band_design": "sharp"}),
    "slowbal-aug-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5}),
    "slowbal-base-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "balance": "person"}),
    "slowbal-base-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person"}),
    "slowbal-drop25-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_drop": 0.25}),
    "slowbal-e200-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "epochs": 200}),
    "slowbal-gain1-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_gain": 1.0}),
    "slowbal-hi4-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_hi": 4.0}),
    "slowbal-k32-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_k": 32}),
    "slowbal-lin-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_lin": True}),
    "slowbal-mixclass-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "mix_mode": "class"}),
    "slowbal-nomix-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "mixup": 0.0}),
    "slowbal-smooth2-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "smooth": 0.2}),
    "slowbal-wd1-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "wd": 0.1}),
    "slowdc-aug-s0": dict(seeds=[0, 1, 2], where="local-mps",
        cfg={"streams": "slow", "dc": True, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5}),
    "slowdc-bal-s0": dict(seeds=[0, 1, 2], where="local-mps",
        cfg={"streams": "slow", "dc": True, "balance": "person"}),
    "slowdc-centre-s0": dict(seeds=[0, 1, 2], where="local-mps",
        cfg={"streams": "slow", "dc": True, "centre": 2.0}),
    "slowdc-drop75-s0": dict(seeds=[0, 1, 2], where="local-mps",
        cfg={"streams": "slow", "dc": True, "slow_drop": 0.75}),
    "slowdc-hi12-jit0-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_hi": 12.0, "slow_step": 4, "slow_kt": 13, "slow_pool": 3, "slow_jit": 0}),
    "slowdc-hi6-jit0-pool2-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_hi": 6.0, "slow_jit": 0, "slow_pool": 2}),
    "slowdc-jit0-pool2-lin-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_jit": 0, "slow_pool": 2, "slow_lin": True}),
    "slowdc-jit0-pool2-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_jit": 0, "slow_pool": 2}),
    "slowdc-jit0-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_jit": 0}),
    "slowdc-jit3-pool2-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_jit": 3, "slow_pool": 2}),
    "slowdc-lin-s0": dict(seeds=[0, 1, 2], where="local-mps",
        cfg={"streams": "slow", "dc": True, "slow_lin": True}),
    "slowdc-linonly-k32p1-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_jit": 0, "slow_pool": 1, "slow_d": 0, "slow_k": 32}),
    "slowdc-linonly-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "slow_jit": 0, "slow_pool": 2, "slow_d": 0}),
    "slowdc-s0": dict(seeds=[0, 1, 2], where="local-mps",
        cfg={"streams": "slow", "dc": True}),
    "slowlin-bal-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 0, "slow_pool": 2}),
    "slowlin-bal-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 0, "slow_pool": 2}),
    "slowlin-j12p4-bal-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 12, "slow_pool": 4}),
    "slowlin-j12p4-bal-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 12, "slow_pool": 4}),
    "slowlin-k32-bal-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "slow_k": 32}),
    "slowlin-k32-bal-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "slow_k": 32}),
    "slowlin-p1-bal-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 0, "slow_pool": 1}),
    "slowlin-p1-bal-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "slow", "dc": True, "balance": "person", "slow_d": 0, "slow_jit": 0, "slow_pool": 1}),
    "tri-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+slow+sh", "band_design": "sharp"}),
    "tri2-aug-bal-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person"}),
    "tri2-aug-bal-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person"}),
    "tri2-aug-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5}),
    "tri2-aug-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5}),
    "tri2-full-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}}),
    "tri2-full-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}}),
    "tri2-joint-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 1.0, "stream_w": {"slow": 0.5}}),
    "tri2-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}}),
    "tri2-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "stream_w": {"slow": 0.5}}),
    "tri3-rx-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}, "recol_ext": 0.5}),
    "tri3-rx-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}, "recol_ext": 0.5}),
    "tri3-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}}),
    "tri3-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}}),
    "tri3-s6": dict(seeds=[6, 7, 8],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}}),
    "tri3-s9": dict(seeds=[9, 10, 11],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}}),
    "tri3f-s0": dict(seeds=[0, 1, 2],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}, "aug_freq": 0.5}),
    "tri3f-s3": dict(seeds=[3, 4, 5],
        cfg={"streams": "osc+sh+slow", "dc": True, "joint": 0.0, "fusion": "mean", "stream_w": {"slow": 0.5}, "slow_d": 0, "slow_jit": 0, "slow_pool": 2, "aug_recol": 0.5, "aug_spat": 0.5, "aug_spec": 0.5, "balance": "person", "ext": {"shared": 0.3}, "aug_freq": 0.5}),
}

# ---------------------------------------------------------------- follow-up (10 November): tri3 as a teacher
TRI3 = JOBS["tri3-s0"]["cfg"]
SEED_SETS = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
# Scherer split (train: PROTEUS + Scherer day 1, test: Scherer day 2): Scherer day 1 is in-domain
# 3-class training data there, so the Scherer dataset leaves the external co-training stream.
TRI3_SCH = {**TRI3, "ext": {"shared": 0.3, "datasets": ["dreyer2023", "lee2019", "physionet", "shin2017a", "shin2017b",
                                                        "wang2022", "shin2018wg"]}}
GROUPS = {
    "final": [dict(name=n, cfg=JOBS[n]["cfg"], seeds=JOBS[n]["seeds"]) for n in FINAL],          # LOSO, 12 seeds
    "known-S1k2": [dict(name=f"tri3-S1k2-s{s[0]}", cfg=TRI3, seeds=s, folds=["SPLIT:S1k2"], want=["state"]) for s in SEED_SETS],
    "known-S1k3": [dict(name=f"tri3-S1k3-s{s[0]}", cfg=TRI3, seeds=s, folds=["SPLIT:S1k3"], want=["state"]) for s in SEED_SETS],
    "known-SCH": [dict(name=f"tri3-SCH-s{s[0]}", cfg=TRI3_SCH, seeds=s, folds=["SPLIT:SCH"], want=["state"]) for s in SEED_SETS],
    "final-fit": [dict(name=f"tri3-final-s{s[0]}", cfg=TRI3, seeds=s, folds=["ALL"]) for s in SEED_SETS],  # all ten people
    # LOSO again with seeds 0-2, keeping the fold models and the head inputs of the held-out rows
    "feats": [dict(name="tri3-feats-s0", cfg=TRI3, seeds=[0, 1, 2], want=["state", "feats"], feats_stem="tri3")],
    # a second seed set with fold models and head inputs (replication of the self-refined teacher, job F)
    "feats-s3": [dict(name="tri3-feats-s3", cfg=TRI3, seeds=[3, 4, 5], want=["state", "feats"], feats_stem="tri3b")],
    # the same (fold, seed) twice: run-to-run difference on Modal A10G
    "determinism": [dict(name=f"tri3-det-{k}", cfg=TRI3, seeds=[0], folds=["P01"]) for k in "ab"],
    # the same with cfg deterministic (cuDNN deterministic algorithms)
    "determinism-strict": [dict(name=f"tri3-detx-{k}", cfg={**TRI3, "deterministic": True}, seeds=[0], folds=["P01"]) for k in "ab"],
    # final fit with cfg deterministic (bit-reproducible on A10G), and seeds 0-2 of it once more
    "final-fit-det": [dict(name=f"tri3-finaldet-s{s[0]}", cfg={**TRI3, "deterministic": True}, seeds=s, folds=["ALL"]) for s in SEED_SETS],
    "final-fit-det-repeat": [dict(name="tri3-finaldetb-s0", cfg={**TRI3, "deterministic": True}, seeds=[0, 1, 2], folds=["ALL"])],
    # tri3 as a TEACHER of the in-session head (track2/pop_teacher.py): more seeds of the same recipe ...
    "seeds-12-23": [dict(name=f"tri3-s{k}", cfg=TRI3, seeds=[k, k + 1, k + 2]) for k in (12, 15, 18, 21)],
    # ... and three recipes aimed at teacher value (6 seeds each): every between-person augmentation at
    # p 0.5 (adds external re-colouring and frequency warp); the same at higher probability and strength;
    # two external batches per PROTEUS batch
    "teacher-variants": [dict(name=f"{n}-s{s[0]}", cfg={**TRI3, **c}, seeds=s) for n, c in (
        ("tri3-rxf", {"recol_ext": 0.5, "aug_freq": 0.5}),
        ("tri3-strong", {"recol_ext": 0.5, "aug_freq": 0.5, "aug_recol": 0.8, "aug_spat": 0.8, "aug_spec": 0.8,
                         "spat_eps": 0.5, "spec_sigma": 0.5, "freq_d": 0.12}),
        ("tri3-ext2", {"ext": {"shared": 0.3, "per": 2}})) for s in SEED_SETS[:2]],
    "teacher-ext2-more": [dict(name="tri3-ext2-s6", cfg={**TRI3, "ext": {"shared": 0.3, "per": 2}}, seeds=[6, 7, 8])],
    # REVE-LoRA with the teacher recipe (track2/pop_reve.py DEFAULTS: augmentation + person balance, no
    # external data). NOT for pop_modal: modal run track2/pop_reve_modal.py::main --jobs @jobs.json --raw-dir <dir>
    "reve-teacher": [dict(name=f"reve-t-s{s[0]}", cfg={}, seeds=s) for s in SEED_SETS[:2]],
    # a teacher complementary to the student's covariance view (track2/pop_cov.py; needs its cache file):
    # boosting-style sampling weights from the nested errors of a covariance classifier (hard, beta 1 / 3;
    # soft, beta 3), online runs sampled twice as often, and the classifier's log-probabilities as a
    # training-time logit offset (product-of-experts debiasing)
    "complementary": [dict(name=f"{n}-s{s[0]}", cfg={**TRI3, **c}, seeds=s) for n, c in (
        ("tri3-bh1", {"sw": {"kind": "hard", "beta": 1.0}}), ("tri3-bh3", {"sw": {"kind": "hard", "beta": 3.0}}),
        ("tri3-bs3", {"sw": {"kind": "soft", "beta": 3.0}}), ("tri3-on2", {"sw": {"kind": "online", "beta": 2.0}}),
        ("tri3-poe", {"poe": 1.0})) for s in SEED_SETS[:2]],
    # job F, part 2 (teacher accuracy): tri3 with reflection-padded FFT filters (no wrap-around edge transients)
    "fftpad": [dict(name=f"tri3-pad-s{s[0]}", cfg={**TRI3, "fft_pad": 120}, seeds=s) for s in SEED_SETS[:2]],
    # honest hold-out teacher (shipped recipe): deterministic recipe without the warm-up test people (reproduce.WARMUP_EXCLUDE)
    "holdout-noP04P09": [dict(name=f"tri3-noP04P09-s{s[0]}", cfg={**TRI3, "deterministic": True}, seeds=s,
                              folds=["EXCL:P04+P09"]) for s in SEED_SETS],
}

# ---------------------------------------------------------------- licence-clean teachers (job E)
# BNCI2015_004 (Scherer 2015) is CC BY-NC-ND: "noscherer" removes it from the external stream (seven
# datasets; the shared 3-class head term, which only that dataset fed, is off), "noext" uses no external
# data at all. Both deterministic, seeds 0-11.
EXT7 = ["dreyer2023", "lee2019", "physionet", "shin2017a", "shin2017b", "wang2022", "shin2018wg"]
CLEAN = {"noscherer": {**TRI3, "ext": {"shared": 0.0, "datasets": EXT7}, "deterministic": True},
         "noext": {**TRI3, "ext": None, "deterministic": True}}
for _t, _c in CLEAN.items():
    GROUPS[f"{_t}-loso"] = [dict(name=f"tri3-{_t}-s{s[0]}", cfg=_c, seeds=s) for s in SEED_SETS]
    GROUPS[f"{_t}-known-S1k2"] = [dict(name=f"tri3-{_t}-S1k2-s{s[0]}", cfg=_c, seeds=s, folds=["SPLIT:S1k2"], want=["state"]) for s in SEED_SETS]
    GROUPS[f"{_t}-known-S1k3"] = [dict(name=f"tri3-{_t}-S1k3-s{s[0]}", cfg=_c, seeds=s, folds=["SPLIT:S1k3"], want=["state"]) for s in SEED_SETS]
    GROUPS[f"{_t}-final-fit"] = [dict(name=f"tri3-{_t}-final-s{s[0]}", cfg=_c, seeds=s, folds=["ALL"]) for s in SEED_SETS]
    GROUPS[f"{_t}-holdout-noP04P09"] = [dict(name=f"tri3-{_t}-noP04P09-s{s[0]}", cfg=_c, seeds=s, folds=["EXCL:P04+P09"]) for s in SEED_SETS]


def spec(names):
    out = []
    for n in names:
        out += GROUPS[n] if n in GROUPS else [dict(name=n, cfg=JOBS[n]["cfg"], seeds=JOBS[n]["seeds"])]
    return out


if __name__ == "__main__":
    print(json.dumps(spec(sys.argv[1:] or sorted(JOBS))))
