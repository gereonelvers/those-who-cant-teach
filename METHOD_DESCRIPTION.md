# Method description: team PNPL, Track 2 (PROTEUS, BCI decoding)

**Sealed submission 1060839**, package `pnpl-proteus-gated-v34b`: score 0.860, run time 2,012.68 s, uploaded 19 November
2026. EEG Foundation Challenge 2026, Track 02.

Code, exact configuration and the retraining command are in the audit repository (`AUDIT.md`). A longer description with
the evidence for every part is `docs/track2/METHOD.md` there.

## 1. Task and what it demands

Three mental commands (motor imagery, mental subtraction, word generation) are decoded from 41 EEG channels at 120 Hz, in
4-second windows. The evaluation gives the model one window at a time, per participant × session stream, without labels or
metadata. Every stream starts from a fresh copy of the model, and the order of the windows inside a stream is not published.
The sealed set holds later sessions of the ten released people and people who are not in the release.

Three design rules follow, and every part obeys them:

- **Causal and label-free.** The answer for a window uses that window, earlier windows of the same stream, and constants
  fitted before the stream. An answer is never revised.
- **Nothing crosses a session.** All running state is rebuilt when a stream starts.
- **No dependence on the delivery order.** Nothing may assume that windows arrive in recording order.

## 2. The model

The answer for a window is a product of class probabilities from four layers. Each layer multiplies or teaches the one
before it.

### 2.1 Base decoder

- **Classical decoder.** Ten feature views of the window: filter-bank log-Euclidean covariances with log power, a
  filter-bank Riemannian tangent space, and slow potentials below 6 Hz, each on the original and on the
  common-average-referenced signal, plus views of 2-second sub-windows. Each view is re-centred with a causal running mean
  that starts from the training mean. Each view has one logistic-regression head per released person; the heads are
  averaged as experts.
- **Four deep branches**, each added with weight 0.25, on input that is Euclidean-aligned causally within the session:
  - ShallowFBCSPNet (32 seeds), FBCNet (32), EEGInceptionMI (12);
  - **REVE-base with LoRA** of rank 16 (12 seeds): the published REVE encoder stays frozen, and we train LoRA and head
    weights.

  All four are person-conditioned: a shared trunk and read-out, and for each released person a feature-wise scale and
  shift, a read-out delta, and a person classifier on the trunk features. For a recognised person the network mixes its
  shared read-out with that person's. For a stream the recogniser does not accept, it answers with a soft mixture of the
  read-outs of the three released people it finds most similar.
- **Recogniser for returning people.** The sealed set contains new sessions of the released people, so the package
  recognises them from their EEG and then weights the parts fitted to that person. Three sources of evidence are combined:
  a person router on covariance features that accumulates evidence over the stream, with a calibrated prior; the person
  classifiers of the deep networks; and an open-set recogniser on the band-power profile (287 log band powers, projected on
  100 components), which compares the stream's running mean with each released person's mean and stays closed when the
  nearest person is too far. A stranger keeps the experts ensemble.

### 2.2 Label-free learner inside the session

From the twelfth window on, kernel-ridge heads are fitted inside the stream, on features of the stream's earlier windows,
to soft targets. No label is involved.

- **Views.** Covariance views (tangent-space vectors, full rank and rank 20) for every stream. For streams the package does
  not recognise, also delay-embedded covariances, slow potentials, the teacher network's internal features and the features
  of the REVE branch.
- **Targets.** For an unrecognised stream the targets come from the population teacher (2.3). For a recognised stream they
  are the teacher's answer multiplied by the package's own. The heads also teach each other over several passes.
- **Class balance without the order.** Every run presents the three cues equally often. Targets are balanced over each
  window's nearest earlier windows in a recording-state space, not over the most recent windows. That space is the 38 to
  58 Hz covariance of the window plus a run-identity vector from a small encoder (68 parameters) trained on run labels of
  the released data. This makes the heads independent of the delivery order. A detector adds the usual balance over recent
  windows only when the stream itself shows that it arrives in time order.
- **Combination.** Heads, package and teacher are multiplied with 21 fixed exponents that depend on the number of windows
  delivered so far. For a recognised stream the heads are shrunk in proportion to the recognition.
- **Safety.** A window whose amplitude is more than 8 times away from the stream's running median is answered by the base
  decoder alone. After a numerical failure the base decoder answers the rest of the stream.

### 2.3 Static population teacher

A small three-stream network (a filter-bank stream, a ShallowNet-like stream and a linear slow-potential stream), 12 seeds.
It is trained once, on the PROTEUS release together with eight external public datasets (section 3), with between-person
augmentation and with re-colouring of each window by the covariance of its session's other run type. Its read-outs are then
refitted on the acquisition windows of the release. At inference it is a fixed network: it is not adapted, and it only
whitens the stream causally. It gives the in-session heads their soft targets, and its answer also enters the final product
with a small exponent (0.02 to 0.17). Its value is that its errors are independent of the features the heads learn from.

### 2.4 Second pipeline ("night" branch), weight 0.04

A second causal pipeline was designed independently of the package. It lives in the same `submission.py`, shares nothing
with the package, and nothing of it feeds back.

- It has its own running whitening, four small convolutional encoders (about 0.2 M parameters each, trained with random
  rotations of the whitened sensor space), two linear read-outs (window mean per channel; 4 to 30 Hz band power in 1-second
  segments), and its own label-free ridge learner inside the stream, with class balance inside groups of windows that it
  infers from the EEG.
- Its class probabilities multiply the package's final answer: p ← p × (p_night + 1e-6)^0.04, renormalised. The weight is
  a fixed constant.
- It is trained on the PROTEUS release only, without external data or pretrained weights.

### 2.5 Streaming and reset

- The harness copies the model for every participant × session stream and calls `reset_state()`. That call rebuilds every
  running statistic, every in-session fit and the state of every branch, the night branch included. The fitted constants
  are never written during inference.
- `predict` receives the window alone. No label, run, task, cue time, session or subject identifier is read.
- The inference budget is switched off: no branch is ever dropped to save time.
- The sealed run took 2,012.68 s. On an A100 the package takes about 143 to 156 ms per window.

## 3. Data and pretrained models

### 3.1 Training data

The public **PROTEUS** release, NEMAR nm000290 v1.0.0 (DOI 10.82901/nemar.nm000290), licence **CC-BY-4.0**: ten people, 14
sessions, 2,655 labelled cue windows. The windows are extracted with the organizers' pipeline (neuroai 0.4.0): 41 EEG
channels, 0.1 to 75 Hz band-pass, 50/60 Hz notches, 120 Hz, microvolts, 1 to 5 s after the cue. Resting-state runs are not
used.

### 3.2 External datasets

External data enter through **one part only: the population teacher** (2.3). It is co-trained on eight public datasets,
prepared like PROTEUS (the organizers' preprocessing; the 41-channel layout, with missing channels interpolated by spherical
splines). Each dataset has its own output on the shared trunk. The hand, subtraction and word windows of BNCI2015004 also
train the PROTEUS output, at weight 0.3.

| Dataset | People | Windows | Source | Licence (as read on 10 Nov 2026) |
|:------------------------|-----:|-------:|:--------------------------------------|:------------------------|
| Dreyer2023 | 87 | 20,607 | Zenodo 8089820 | CC BY 4.0 |
| Lee2019 MI | 54 | 10,790 | GigaDB 100542 | CC0 |
| PhysionetMI | 109 | 19,021 | PhysioNet eegmmidb 1.0.0 | ODC-By 1.0 |
| Shin2017 A | 29 | 5,213 | TU Berlin hBCI | GNU GPL |
| Shin2017 B | 29 | 5,211 | TU Berlin hBCI | GNU GPL |
| Shin 2018 word generation | 25 | 4,498 | DepositOnce 10.14279/depositonce-5830 | CC0 |
| Wang2022 | 60 | 17,979 | OpenNeuro ds004148 | CC0 |
| BNCI2015004 (Scherer 2015) | 9 | 7,100 | BNCI Horizon 2020, entry 004-2015 | CC BY-NC-ND 4.0 |
| **Total** | **402** | **90,419** | | |

- People are counted per dataset.
- BNCI2015004 is listed for Track 02 in the organizers' dataset directory. We train on it, do not redistribute it, and ship
  only model weights. Required citation: Scherer et al. 2015, PLoS ONE, doi:10.1371/journal.pone.0123727.
- **No external data** is used at inference, or by any other fitted part: the classical decoder, the deep branches, the
  recogniser, the run-identity encoder and the night branch are trained on PROTEUS alone.
- Two thresholds of one rule (how far the in-session heads open on a recognised stream) were taken from a study on another
  public dataset (Stieger 2021, 62 people, CC BY 4.0). None of its data trains any part or is in the package.
- During development the same eight datasets were also used in pretraining and adaptation studies that were not adopted,
  and two of them (BNCI2015004, Dreyer2023) served as a stand-in task before PROTEUS was released.

### 3.3 Pretrained models

- **REVE-base**, the published REVE foundation model ([arXiv 2510.21585](https://arxiv.org/abs/2510.21585)).
  - Source: Hugging Face, `brain-bzh/reve-base`.
  - Pinned snapshot: `dc2a075c287bb2f6c04ee5875bd79535a0f7dba6`.
  - Use: the frozen encoder of the REVE branch. Our LoRA and head weights are trained on PROTEUS.
  - Licence: REVE Responsible Use License v1.0.
- **REVE electrode positions**, the position table that belongs to REVE.
  - Source: Hugging Face, `brain-bzh/reve-positions`.
  - Pinned snapshot: `befa5b57a455b77cf302daf610c2e9ed8140bace`.
  - Use: once, offline, to embed the 41 electrode positions in our weight file.
  - Licence: none is stated in the snapshot.
- **Nothing else is pretrained.** ShallowFBCSPNet, FBCNet and EEGInceptionMI are architectures from braindecode 1.8.1,
  without weights. They, the teacher, the run-identity encoder and the night encoders are trained from random
  initialisation. We checked the code for this: the only place that loads pretrained weights is the REVE loader, at the
  pinned snapshot.
- We did not pretrain REVE and did not see its pretraining data. Its paper (October 2025) predates the PROTEUS release.
- The REVE licence allows redistributing derived weights if its text is included and the model is marked as modified. The
  package ships `REVE_LICENSE.txt` and `REVE_NOTICE.txt`. The REVE base weights themselves are not in the package; the
  evaluation worker provides them.

## 4. Final fit

**Every fitted part is trained on all released PROTEUS data**: ten people, 14 sessions, all 2,655 labelled windows, nobody
held out. This holds for the classical decoder, the four deep branches, the recogniser, the run-identity encoder, the
teacher (PROTEUS plus the external datasets) and the night branch.

- **One stated exception.** The 21 exponents that combine heads, package and teacher are the mean of ten leave-one-person-out
  fits. They are fixed constants and are not fitted in the build.
- **Constants chosen on the released people**, for example the night weight 0.04, are listed with their evidence in
  `docs/track2/METHOD.md`. The evidence comes from leave-one-person-out tests and from held-out sessions of two people, with
  every fitted part retrained without the test data.

## 5. Training compute

| | Compute |
|:-----------------|:------------------------------------------------------|
| **Full retraining of the submitted model** | about **10 A10G GPU-hours, USD 18, 2 h 45 min** on Modal (the original pipeline, up to 24 jobs at once), measured in a from-scratch rehearsal on 21 November 2026 |
| The same on a single GPU, without a cloud account | **12 to 12.5 hours on one NVIDIA A10G (24 GB), 9.0 GPU-hours of training**, measured in two from-scratch runs on 24 and 25 November 2026; the machine needs 32 GB of memory and about 100 GB of disk |
| of which | person-conditioned networks 6.4 GPU-hours; teacher 1.5; general networks 1.3; night encoders 0.4; run-identity encoder 0.06 |
| CPU parts | external datasets: 32 min on Modal CPU containers (USD 2.3); classical fit, read-outs and packaging: minutes on a machine with 8 GB of memory |
| Inference | 2,012.68 s on the sealed worker |

Development used far more than one retraining. Our partial records show about 114 GPU-hours (USD 121) up to 25 October,
USD 525 between 9 and 13 November (teacher search, leave-one-person-out folds of the whole package, full-scale rehearsals),
about USD 110 for developing the night branch, and about USD 120 for the checks of the final builds. These are parts of the
total, not the total.

## 6. Reproducibility

One command retrains every fitted part from the public sources and builds the submission ZIP (`AUDIT.md`, section 4). There
are two routes: on one Linux machine with one 24 GB NVIDIA GPU, in Docker and without any cloud account (the primary
route for the audit), and the original pipeline on Modal, which trained the submitted weights. The first runs the same
training code through a local stand-in for the Modal client. In two from-scratch rehearsals on Modal and three on single
GPUs the rebuilt package made the same decision as the submitted one on all 2,655 released windows. Some
networks do not come back with identical weights, because the GPU model and the platform change floating-point results;
`AUDIT.md` (sections 7 and 8) says which parts repeat bit for bit and gives our estimate of the rebuild noise on the sealed
score.
