# Track 2 (PROTEUS, BCI decoding): task contract and build

> **Export note.** This is the team's build document, adapted for the audit export from the source repository at commit
> `558ec73` (the section "Reproduce without Modal" from commit `fb75542`). Kept: the task contract, the build path, the set-up for a rebuild from a fresh clone and the checks. Left out:
> the upload planning of the sealed phase, the notes on earlier candidate packages and the project history. The audit's entry
> point is [`AUDIT.md`](../../AUDIT.md); the method is in [`METHOD_DESCRIPTION.md`](../../METHOD_DESCRIPTION.md) (short) and
> [`METHOD.md`](METHOD.md) (full).

[Codabench competition](https://www.codabench.org/competitions/17982/) · [organizer task description](https://neural-interfaces26.github.io/tracks.html)

## Contract

- **Task:** three commands. `0` is motor imagery, `1` mental subtraction, `2` word generation.
- **Who is scored:** later sessions of the ten released people, plus people absent from the release. The cohort size, the
  identities, the session allocation and the evaluation order are private.
- **Input:** 41 EEG channels, 120 Hz, microvolts, 4-s windows starting 1 s after the cue. One window at a time, per
  participant × session stream. The order of the windows within a stream is not published, so the package must not depend on
  it. Every stream starts from a deep copy of the model and calls `reset_state()`.
- **No metadata** reaches `predict`.
- **Metric:** balanced accuracy per participant × session × interface cell, averaged over cells.
- **Time limit:** the live rules page, the terms and the competition configuration (`competition_bci.yaml`,
  `execution_time_limit: 3600`), as we fetched them on 14 November, say the test pass must finish within 60 minutes
  (3,600 s) on one A100. The sealed run of submission 1060839 took 2,012.68 s. The worker sets `meta["device"]` to `cuda`
  when it has a GPU.
- **Code:** `submission.py` must hold all Python inference code. Other Python modules are not supported; non-Python weight
  files are fine.
- **Sealed submission under audit:** Codabench id **1060839**, package `pnpl-proteus-gated-v34b`, uploaded 19 November 2026,
  score **0.860**, run time 2,012.68 s, ZIP sha256 `71ea0de5a617d094306cafb42d90b9a577e63c1772de085891f31b0b67797d0d`
  ([`reports/track2/submission-1060839.json`](../../reports/track2/submission-1060839.json)).

## Build

[`track2/reproduce.py`](../../track2/reproduce.py) is the single build path.

```bash
.venv/bin/python -m track2.reproduce all --prefix <never used> --only pnpl-proteus-gated-v34b --gpu --data-from-release   # from-scratch rebuild of the scored package
.venv/bin/python -m track2.reproduce night --prefix <never used> --only pnpl-proteus-gated-v34b   # the night file alone: about 15 min, under $1; compares itself with the shipped file
.venv/bin/python -m track2.reproduce compare --prefix <the prefix> --only pnpl-proteus-gated-v34b --gpu   # rebuilt against shipped, every released stream
```

`track2/proteus_submission.py` is copied verbatim into the ZIP as `submission.py`. A ZIP is never edited by hand.

Not available in this export: `reproduce package --inplace` and `reproduce package --prefix ""`. They build from weight blobs
that are committed in the source repository (and three that are not in Git at all). The from-scratch path above does not
need them.

**Set-up for a rebuild from a fresh clone (the audit).** Two rehearsals ran this in a fresh Linux clone and an empty Modal
environment on 21 November ([`chain-v34-rebuild.md`](../../reports/track2/chain-v34-rebuild.md)); the steps they had to do by
hand are fixed.

1. **Environments.** `bash scripts/bootstrap.sh` (needs [uv](https://docs.astral.sh/uv/) and `git`). It installs three
   environments from pinned versions: `.venv` (Python 3.13, `requirements-lock.txt`: the pipeline and the packages),
   `.venv-official2` (Python 3.12, `requirements-official2-lock.txt`: the organizers' extraction stack) and `.venv-modal`
   (the Modal client 1.6.4). It also checks out the two pinned harness commits under `vendor/`. Nothing needs to be
   activated: the commands call `.venv/bin/python`, and `reproduce.py` calls the `hf` of that environment.
2. **Modal account and login** (route B of `AUDIT.md`; route A needs no cloud account, see "Reproduce without Modal"
   below). Every training stage of this route runs on [Modal](https://modal.com). Log in once with
   `.venv-modal/bin/modal setup` (opens a browser) or `.venv-modal/bin/modal token new`; on a machine without a browser,
   `.venv-modal/bin/modal token set --token-id <id> --token-secret <secret>` with a token made in the Modal web page.
   `reproduce.py` takes the `modal` on `PATH` first, then `~/.local/bin/modal`, then `.venv-modal/bin/modal`. If another
   Modal client is on `PATH`, it should be version 1.6.4.
3. **Workspace, environment and secrets.** Any Modal workspace works. No Modal secret is needed: no stage reads a token or a
   password. The stages create the volumes they need themselves, in the order of `all` (`pnpl-track2-pretrain`, `-deep`,
   `-known`, `-pop`, `-v34`, `-timing`). To keep a rebuild apart from other work, make a new environment and name it for
   every command: `modal environment create <name>`, then `export MODAL_ENVIRONMENT=<name>`. A full rebuild costs about
   USD 18 on Modal, so the workspace's spend limit must allow about USD 25.
4. **Other accounts.** Hugging Face: none; the REVE weights are public. GitHub: none when you work from the audit archive, which holds the window file and the shipped ZIP at the paths the
   stages `data --data-from-release` and `compare` read (sha256-checked). In a clone the stages fetch the two files from
   this repository's releases (below); while the repository is private this needs `gh auth login` or a token with read
   access in `GH_TOKEN`.
5. **Machine.** At least 8 GB of memory (the night views peak at 6 GB), `curl`, and about 20 GB of free disk (the three
   environments take 9 GB, the PROTEUS release 1.6 GB).

What the stages do where a fresh clone differs from the development machine:

- **`data`: the window file.** If `data/track2/official/proteus_windows_uv.npz` is there and its sha256 is the pinned
  `6030e45a…` (the Mac extraction every shipped model was trained on), the stage uses it and says so. Otherwise, or with
  `--rebuild-data`, it extracts the windows again. A Linux extraction is not bit-identical: in the rehearsal 1,111 of
  52,250,400 samples (823 of 2,655 windows) differed by at most 7.6e-6 µV, one float32 step, and the 11 metadata arrays were
  identical. The stage therefore accepts a file with another sha256 if it matches the fingerprint of the pinned file,
  `track2/proteus_windows_fingerprint.json`: every metadata array byte for byte, and five sums of every window within 1e-6 of
  their size. It prints a NOTE when it does. On such a file every network is another draw of its recipe, so `night.pt` and
  the other trained files do not come back bit for bit.
- **`data --data-from-release` (opt-in).** With this flag a missing window file is downloaded from the GitHub release
  `track2-data-windows` of this repository (asset `proteus_windows_uv.npz`) and used only if its sha256 is the pinned
  `6030e45a05f6f67a64b962756d6d04beef8afa6eb1c8ae8a60fdb3c5a6eaed5e`; a file with another sha256 is refused and removed, and
  if the release or asset cannot be fetched the stage says so and extracts as above. Attribution, also in the release notes:
  the file is an extraction of PROTEUS, [NEMAR nm000290](https://nemar.org/dataset/nm000290) v1.0.0 (DOI
  10.82901/nemar.nm000290; Dreyer, Bourdil, Bechon, Kojima, Velut, Rimbert, Roy, Lotte), CC-BY-4.0, the organizers' released
  data unchanged except for windowing.
- **`corpus`: the teacher's external data.** One Modal CPU container per person downloads the eight public datasets from
  their publishers (MOABB 1.7.2 for six of them, the OpenNeuro S3 bucket for ds004148, the TU Berlin server for Shin 2018),
  prepares them like PROTEUS and writes them to the workspace's own volume `pnpl-track2-pretrain` under `/<prefix>corpus` and
  `/<prefix>aligned`. Nothing is read from the team's workspace.
- **`runid`: the corpus folder.** The launcher builds a cache of the external corpus before it trains. It reads it from
  `pnpl-track2-pretrain:/<prefix>corpus` when stage `corpus` built that folder in this run. `--corpus-dir <folder>` names
  another one. The encoder's recipe uses no external data, so the folder only has to exist.
- **`compare`: the shipped ZIP.** It is not in Git. It is downloaded from the GitHub release `track2-v34b` of this repository
  into `artifacts/track2/release/`, with `gh release download` or over HTTPS, and checked against the committed
  `artifacts/track2/pnpl-proteus-gated-v34b.sha256`. If it cannot be had or its checksum differs, the comparison is skipped
  with a message, and `all` still finishes.
- **Another repository for the releases.** `PNPL_RELEASE_REPO=<owner>/<repo>` makes both downloads use another repository
  (a fork or a mirror with the same release tags and assets).

**`gated-v34b`.** Details and evidence: [`METHOD.md`](METHOD.md), section "v34" (item 34), "Compute" and "Reproducibility".

- **What it is.** `gated-v34b` (scored, 0.860) = `gated-v32sa` + the night branch at weight 0.04.
- **Night branch.** A second, independent causal pipeline in the same `submission.py` (`NightBranch`). It has its own
  whitening, four small encoders, two linear read-outs and its own label-free learner inside the stream. Its class
  probabilities multiply the package's final output of every window: p × (p_night + 1e-6)^w, renormalised, with the fixed
  **w = 0.04**. Its file is `night.pt`.
- **Amplitude guard of the night branch.** A window more than 100 times away from the stream's running median amplitude, or
  with values that are not finite, is left out of the branch and keeps the package's output. The package's own guard stays at
  8. After a numerical failure the branch stops for the rest of the stream and the package answers alone.
- **External data: none new.** The night file is trained on the PROTEUS release only (all 2,655 windows, ten people, nobody
  held out). The external corpora enter through the teacher alone.
- **Bit-identity depends on the GPU model.** The shipped encoders were trained on "NVIDIA A10" cards. On the same model the
  training repeats bit for bit: on 21 November the rebuilt file equalled the shipped one in every tensor, and assembled on
  Linux it has the same sha256 (`3189dab2…`). Modal's `A10G` pool also hands out "NVIDIA A10G" cards, and a request cannot
  choose. An encoder trained there is a different network (39 of 10,620 night answers differ on the released windows). The
  stage records the card of every job and trains a seed again if the card was not "NVIDIA A10".

## Reproduce without Modal (platform-agnostic, route A of `AUDIT.md`)

The training can be re-run without a Modal account, on one Linux machine with one NVIDIA GPU (24 GB) and Docker. The guide is [`audit/LOCAL_REPRODUCTION.md`](audit/LOCAL_REPRODUCTION.md); this is the summary.

```bash
docker build -f docker/Dockerfile.track2-audit -t pnpl-track2-audit .
docker run --rm --gpus all --ipc=host -v "$PWD":/work -w /work pnpl-track2-audit \
    bash scripts/reproduce_local.sh --prefix audit-local- --stress
```

- **Same training code.** `scripts/reproduce_local.sh` runs `python -m track2.reproduce <stage> --backend local --prefix <p> --only pnpl-proteus-gated-v34b` for the stages of `all`. With `--backend local` the unchanged launchers run on the machine through a stand-in for the Modal client ([`track2/local_backend/`](../../track2/local_backend/README.md)): every Modal function call becomes one local process, GPU jobs run one after the other, volumes are folders linked at the same mount paths. Without the flag nothing changes: the Modal route above stays the original one and is how every shipped file was made.
- **Pinned environment.** [`docker/Dockerfile.track2-audit`](../../docker/Dockerfile.track2-audit) holds `.venv` and `.venv-official2` from the two lock files, and one virtual environment per distinct Modal image definition. Python version and pins are read from the launchers' own `modal.Image…pip_install(…)` lines. The images do not agree on one set of pins (numpy 2.5.3 and 2.5.4), so there is one environment each, not one superset. Without Docker, the same script builds the same environments with uv; it must then run as root (the launchers use absolute container paths).
- **Public data only.** PROTEUS from NEMAR, the eight external corpora from their publishers, the REVE weights from Hugging Face at their pinned revisions. The pinned window file and the shipped ZIP for the comparison are in the audit archive; in a clone they are downloaded from this repository's releases with a GitHub token (`-e GH_TOKEN`); without either, the windows are extracted from the public release and the comparison is skipped. Nothing reads our Modal workspace, its volumes or a secret.
- **GPU model.** The local route records the card of every job and does not fail on another model than the "NVIDIA A10" of the shipped night encoders. On another card the weights differ in the last bits or more, and the decisions are expected to agree as in the rehearsals.
- **Verified end to end** on 24 and 25 November in containers without the Modal client and without Modal credentials, twice on an NVIDIA A10G (24 GB): the one command ran 12.0 and 12.5 hours (9.0 GPU-hours of training) and its ZIP makes the same decision as the shipped one on all 2,655 released windows, in recording order and under a permutation; 27 of 27 stress cases pass. With the pinned window file, the run-identity encoder and 9 of the 24 person-conditioned training files came back bit for bit. Details, a second card model, and what is not verified: [`audit/LOCAL_REPRODUCTION.md`](audit/LOCAL_REPRODUCTION.md), "Verification".
- **Tests.** `tests/test_track2_local_backend.py` (14, CPU, seconds).

## Checks

1. **Unit tests** of the package code against the reference implementations: `.venv/bin/python -m pytest tests -q`. Tests
   that need the team's recorded streams, caches or the source repository's Git history skip themselves.
2. **Rebuilt against shipped:** stage `compare` (above) and `tools/zip_manifest.py <rebuilt.zip> --against config/gated-v34b`.
3. **What the team ran on the shipped ZIP before the upload** (results in
   [`chain-v34b.md`](../../reports/track2/chain-v34b.md)): checksums; equivalence of the night branch with its reference
   `track2/night_ref.py` on 60 fold streams; a stress test of 27 contract variations on a GPU; causality (prefix runs),
   isolation between streams and degenerate input.

## PROTEUS release

[NEMAR nm000290](https://nemar.org/dataset/nm000290) v1.0.0 (CC-BY-4.0) is the only training data of the classical part, the
networks, the run-identity encoder, the recogniser and the night branch. The teacher network is in addition co-trained on
eight external public datasets (402 people, 90,419 windows; list, licences and use in
[`METHOD_DESCRIPTION.md`](../../METHOD_DESCRIPTION.md)); no external data at inference.
`.venv/bin/python -m track2.download_proteus` downloads the release into the ignored folder `data/track2/nm000290-v1.0.0/`
and verifies every checksum. `reproduce data` then links it where the organizer loader looks and extracts the windows (or
fetches the pinned window file, above).
