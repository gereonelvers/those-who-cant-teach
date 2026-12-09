# Track 2: reproduce the training without Modal

> **Export note.** This is the team's guide to the platform-agnostic route (route A of [`AUDIT.md`](../../../AUDIT.md),
> section 4A), copied from the source repository. Read it with these differences in mind:
>
> - **In the audit archive no GitHub token is needed.** The archive holds the pinned window file at
>   `data/track2/official/proteus_windows_uv.npz` and the shipped ZIP at
>   `artifacts/track2/release/pnpl-proteus-gated-v34b.zip`. The stages `data` and `compare` use them after checking their
>   sha256, and download nothing from our repository. Leave `-e GH_TOKEN` out of the command. What this guide says about
>   running without a token (extraction from the public PROTEUS release, comparison skipped) applies only if you delete
>   those files.
> - **In a clone of the audit repository** the two files come from that repository's releases (`track2-data-windows`,
>   `track2-v34b`), with `GH_TOKEN` or a logged-in `gh` while it is private. "This repository" below means the audit
>   repository.
> - Commits named under "Verification" (`1e2a44a`, `003dba2`) are commits of the team's source repository. The training
>   code of this export is the code of those runs. Our rehearsal of this route from the archive itself is recorded in
>   [`REHEARSAL_RESULTS.md`](../../../REHEARSAL_RESULTS.md).

This is the platform-agnostic way to retrain and rebuild the audited package `pnpl-proteus-gated-v34b` (Codabench submission 1060839). It runs on one Linux machine with one NVIDIA GPU. It needs no Modal account, no Modal client and none of our credentials.

The original route, where every training stage is a Modal app, is unchanged and is described in [`../SUBMISSION.md`](../SUBMISSION.md), "Build". Both routes run the same training code: the local route executes the same launcher files through a small stand-in for the Modal client ([`track2/local_backend/`](../../../track2/local_backend/README.md)).

## Prerequisites

| | |
|---|---|
| Machine | Linux x86-64, one NVIDIA GPU with 24 GB (verified on an NVIDIA A10G; see "Verification"), 8 CPU cores or more, 32 GB of memory or more. Measured peaks: 6.5 GB per corpus download (eight at once on a large machine), 10 GB for the corpus alignment, 14 GB for a person-conditioned training job, 6 GB for the night views |
| Disk | the run itself writes about 25 GB (public data while it is converted, the corpus, the networks, the ZIP). The image comes on top: nine environments with torch and its CUDA libraries, which share their files through hard links when the builder keeps them. Plan for 100 GB free |
| Software | Docker with the NVIDIA container toolkit (`docker run --gpus all` works). Without Docker: see "Without Docker" |
| Network | access to PyPI, GitHub, Hugging Face, the PROTEUS release (NEMAR) and the eight public data sets' servers |
| Accounts | none for the training. A GitHub token with read access to this repository is used for two downloads while the repository is private (below); without it the run still trains and builds everything |

## The one command

From a clone of the repository:

```bash
docker build -f docker/Dockerfile.track2-audit -t pnpl-track2-audit .
docker run --rm --gpus all --ipc=host -e GH_TOKEN -v "$PWD":/work -w /work pnpl-track2-audit \
    bash scripts/reproduce_local.sh --prefix audit-local- --stress
```

Expect 12 to 13 hours on one 24 GB card (measured twice on an NVIDIA A10G, "Verification") and about 20 GB written to disk.

`scripts/reproduce_local.sh` checks the machine, prepares the environments, and then runs the stages of the rebuild one after the other. It is the same as

```bash
.venv/bin/python -m track2.reproduce all --backend local --prefix audit-local- --only pnpl-proteus-gated-v34b --gpu
```

with a time stamp per stage and a summary at the end. A stage whose output exists is skipped, so the command can be repeated after an interruption. `--prefix` must be a name that was never used; rebuilt files carry it and no shipped file is written.

What the GitHub token is for (`-e GH_TOKEN`, or leave it out):

- **The pinned window file.** With a token, stage `data` downloads `proteus_windows_uv.npz` from the release `track2-data-windows` and uses it only if its sha256 is the pinned `6030e45a…` (`--data-from-release`). Without a token it extracts the windows from the public PROTEUS release with the organizers' code. On Linux that extraction differs from the pinned file in the last float bit of a few samples; the stage accepts it within a stated tolerance and says so. Every network is then another draw of its recipe.
- **The shipped ZIP for the comparison.** Stage `compare` downloads the shipped `pnpl-proteus-gated-v34b.zip` from the release `track2-v34b` and checks it against the committed sha256. Without a token the comparison is skipped with a message. A copy placed at `artifacts/track2/pnpl-proteus-gated-v34b.zip` is used instead of the download.

## What runs

| Stage | What it does locally | Public source |
|---|---|---|
| `data` | downloads PROTEUS (checksummed), the pinned REVE weights; window file as above | NEMAR `nm000290` v1.0.0; Hugging Face `brain-bzh/reve-base`, `brain-bzh/reve-positions` at pinned revisions |
| `corpus` | downloads and prepares the teacher's eight external data sets, one process per person, then aligns them | the publishers' servers, through MOABB |
| `deep` | ShallowNet, FBCNet, REVE-LoRA, InceptionMI on the GPU | – |
| `v15` | 24 person-conditioned networks on the GPU, export and check on the CPU | – |
| `pop` | the teacher: four fits on the GPU, read-out refit, export | – |
| `runid` | the run-identity encoder on the GPU | – |
| `night` | two linear read-outs on the CPU, four encoders on the GPU, assembly, comparison with the shipped `night.pt` | – |
| `package` | the classical part on the CPU, then the ZIP | – |
| `compare` | rebuilt against shipped on all 2,655 released windows, on the GPU | GitHub release `track2-v34b` |
| `--stress` | the 27 contract cases of `track2/stress_test.py` on the rebuilt ZIP, on the GPU | – |

The stages `personal`, `pdeep` and `pcond` belong to older packages and skip themselves.

The image holds a C compiler (`build-essential`): torch 2.14 runs some operations through Triton kernels, which are compiled at run time.

## Outputs and how to check them

- `artifacts/track2/repro/audit-local-pnpl-proteus-gated-v34b.zip`: the rebuilt package.
- `artifacts/track2/repro/audit-local-local-run.json` and the lines printed at the end: the ZIP's sha256, the GPU model, wall time per stage, every training job with its card and seconds, and the comparison with the shipped ZIP.
- `reports/track2/reproduce-compare.json`: share of equal decisions and the mean and largest probability change on the 2,655 released windows in recording order.
- `artifacts/track2/night/audit-local-v34/check.json`: `night.pt` against the shipped file, tensor by tensor.
- `artifacts/track2/repro/logs/audit-local-local-stages.tsv`: start, end and exit status of every stage.
- `<store>/provenance.jsonl` (default store `.cache/track2/local-backend`): one line per function call with the card, the environment and the peak memory.

A retrained package is not byte-identical to the shipped ZIP, on any platform. The check is the comparison: equal decisions on the released windows, and bit-identical arrays and networks where the hardware allows it (next section).

## Known non-determinism

- **GPU model.** A training repeats bit for bit on the same GPU model and differs on another. The shipped networks were trained on Modal's `A10G` pool, which hands out "NVIDIA A10" and "NVIDIA A10G" cards; every network file records its card, and the shipped night encoders were trained on "NVIDIA A10". The Modal route therefore trains a night seed again when it lands on another card. The local route records the card of every job, does not fail on another model, and prints a note. On another card the weights differ in the last bits or more, and the decisions are expected to agree as measured in the rehearsals on Modal (`reports/track2/chain-v34-rebuild.md`).
- **The window file.** See "The one command". With the pinned file the inputs are bit-identical to the shipped training's.
- **CPU parts.** The classical fit and the read-outs are deterministic on one machine. Across CPUs and BLAS builds the last bits can differ.
- **Library versions.** The pins of the launchers fix the packages they name. What those pull in is fixed by the lock files in `track2/local_backend/locks/` and by a cut-off date for the resolution (`PNPL_LOCAL_EXCLUDE_NEWER`, default 22 November 2026).

## What differs from the Modal route

| | Modal route | Local route |
|---|---|---|
| Training code, recipes, seeds | the launchers `track2/*_modal.py`, `track2/modal_*.py` | the same files, unchanged |
| Where a job runs | one Modal container per job, many at once | one fresh process per job on this machine; GPU jobs one after the other |
| Python packages of a job | the launcher's `modal.Image…pip_install(…)` pins | one virtual environment per image definition, built from the same pins read from the launcher |
| Python build, base system | Modal's `debian_slim` image | uv's Python builds on Ubuntu 24.04 with the CUDA 13.0.3 base image |
| Volumes | Modal volumes | folders under the store, linked at the same mount paths (`/vol`, `/ext`, `/v`, `/out`) |
| Files of an image | uploaded into the image | at the same container paths (`/data`, `/hf`, `/repo`, `/harness`, `/root`): source files as copies, the window file and folders as links |
| A container's own `/tmp` | fresh per container | fresh per job where the container may create mount namespaces; otherwise shared within one launch and cleaned after it |
| GPU model | pool `A10G`; night seeds re-trained until they ran on "NVIDIA A10" | the card of the machine, recorded |
| Check of `night.pt` | tensor by tensor; on "NVIDIA A10" it is bit-identical and the check ends there | tensor by tensor; on another card the tensors differ, and the stage then also compares the night branch's answers on 56 streams on the CPU, which takes about 75 minutes |
| Time-outs, memory limits | enforced by Modal | not enforced |
| Changes to `track2/reproduce.py` | – | a guarded switch `--backend local`: it replaces the `modal` command by `track2/local_backend/bin/modal`, does not re-train night seeds for another card, and stops a stage when a local launch fails instead of waiting for a volume |

Nothing of the local route reads our Modal workspace, its volumes or a secret. The stand-in refuses to start when the Modal SDK is installed in its interpreter or Modal credentials are in reach, so a run cannot fall back to Modal unnoticed.

## Without Docker

On a machine where you are root (a rented GPU machine, for example) and [uv](https://docs.astral.sh/uv/), git and a C compiler (`apt-get install build-essential`) are installed:

```bash
bash scripts/reproduce_local.sh --prefix audit-local- --stress
```

The script then builds the same environments itself: `.venv` and `.venv-official2` from the two lock files (`scripts/bootstrap.sh`, which does not install the Modal client in this mode), and the per-image environments under the store. Root is needed because the launchers address their volumes and image files by absolute container paths. The run creates the links `/vol`, `/ext`, `/v`, `/out`, entries under `/data`, `/hf`, `/repo`, `/harness`, and two files under `/root`. It stops with a message if one of these paths exists and is not its own link. As root on a machine, every job gets its own `/tmp` through a mount namespace.

## Knobs

| Variable | Meaning | Default |
|---|---|---|
| `PNPL_LOCAL_STORE` | folder of the volumes, the call records and (without Docker) the environments | `.cache/track2/local-backend` |
| `PNPL_LOCAL_CPU_JOBS` | corpus downloads at once | one per two cores and per 8 GB of memory, at most 8 |
| `PNPL_LOCAL_GPU_JOBS` | GPU jobs at once on the card; more than 1 only where every job can have its own `/tmp` | 1 |
| `PNPL_LOCAL_GPUS` | CUDA device indices to spread GPU jobs over | the visible card |
| `PNPL_LOCAL_EXCLUDE_NEWER` | cut-off date of the package resolution | `2026-11-22T00:00:00Z` |

Other options of the script: `--only <package>`, `--stages "<stage> …"`, `--no-data-from-release`, `--no-gpu-compare`, `--force`.

## Verification

Three complete rebuilds were made on 24 and 25 November 2026 and checked against the shipped ZIP. All three make the same decision as the shipped ZIP on every one of the 2,655 released windows, in recording order and under a permutation.

How the runs were made: a GPU container built from `docker/Dockerfile.track2-audit`, with no Modal client installed and no Modal credentials in it, was rented by the hour (`scripts/track2_local_rental.py`; the rental happens to be a Modal sandbox, used as a plain GPU machine). The tracked files of one commit were unpacked in it and `scripts/reproduce_local.sh` was started. Every process of the stand-in checks that the module named `modal` is the stand-in, that no distribution named `modal` is installed and that no Modal credential is in reach, and stops otherwise.

| Run | Card | Window file | What it is |
|---|---|---|---|
| B | NVIDIA A10G (24 GB) | none given: extracted from the public PROTEUS release (sha256 `93fb1a58…`, accepted within the tolerance) | **the clean run.** The one command (`bash scripts/reproduce_local.sh --prefix local2- --stress`) from commit `003dba2`, in the final image, uninterrupted, exit 0. Nothing placed or changed by hand, no credential of any kind in the container (so the comparison inside the container was skipped, as designed, and was made afterwards) |
| A | NVIDIA A10G (24 GB) | pinned (`6030e45a…`), placed by hand, with the shipped ZIP | the one command with `--prefix local1-`, uninterrupted, exit 0, from commit `1e2a44a`. Two things were done by hand while it ran, each before the stage that needs it: the C compiler was installed, and the stand-in got fix 2 below |
| S | NVIDIA L40S (46 GB) | pinned, placed by hand | development run: stages started in groups, three GPU jobs at once for `deep` and `v15`. The two faults below were found in it |

### Time on a 24 GB card: 12 to 12.5 hours

| Stage | Run A, wall | Run B, wall | GPU time in the jobs (A / B) |
|---|---|---|---|
| `data` | 1 min (window file in place) | 3 min (download and extraction) | – |
| `corpus` (8 downloads at once; 402 people, 90,419 windows, as shipped, in both runs) | 77 min | 73 min | – |
| `deep` (5 jobs) | 75 min | 75 min | 74 / 73 min |
| `v15` (24 jobs, then export and check on the CPU) | 385 min | 372 min | 360 / 350 min |
| `pop` (4 fits, read-out refit, export) | 92 min | 103 min | 89 / 100 min |
| `runid` | 3 min | 3 min | 2.5 / 2.5 min |
| `night` (4 encoders; then the comparison of 56 streams on the CPU, about an hour) | 82 min | 69 min | 13.5 / 13.5 min |
| `package` | 7 min | 17 min | – |
| **to the ZIP** | **12.0 h** | **11.9 h** | **9.0 / 9.0 GPU-hours** |
| `compare --gpu` | 19 min | skipped (no shipped ZIP without a token) | 18 min / – |
| `--stress` | 8.5 min | 8.3 min | 8.5 / 8.3 min |
| **total** | **12.5 h** | **12.0 h** | |

Run A's container had 16 CPU cores and 64 GB reserved, run B's 8 cores and 32 GB. The Modal route needed 9.6 A10G-hours and 2 h 42 min of wall time for the same stages (rehearsal of 21 November, `reports/track2/chain-v34-rebuild.md`), because it runs up to 24 jobs at once. A single job takes the same time on both routes: a REVE person-conditioned job took 1,494 to 1,515 s when the shipped networks were trained and 1,514 to 1,521 s here. The largest process used 10 GB of memory, and the eight corpus downloads together up to 52 GB (the script starts one per 8 GB of memory). Each run wrote about 20 GB to disk.

### Run B (clean, public data only) against the shipped ZIP

Rebuilt ZIP: sha256 `0da1b0a4…386da8`, 557,000,109 bytes.

| Check | Result |
|---|---|
| Decisions on the 2,655 released windows, recording order | **0 differ**; probability change mean 1.0e-3, largest 3.4e-2 |
| Decisions under the fixed permutation of every session | **0 differ**; probability change mean 1.6e-3, largest 4.5e-2 |
| Stress test, 27 cases, inside the Modal-free container (A10G) | 27 pass; smallest agreement 0.938 |
| Bit-identical | `submission.py` and the two licence files; 4 of 141 arrays. No network: the windows were extracted on Linux and differ from the pinned file in the last float bit of a few samples, so every network is another draw of its recipe (0 of the 24 person-conditioned training files equal the shipped ones) |
| Night branch alone (56 streams, 10,620 answers) | 84 answers differ from the shipped file's; it enters the package at weight 0.04 |

### Run A (pinned window file) against the shipped ZIP

Rebuilt ZIP: sha256 `820cf5d7…a732b`, 556,979,765 bytes.

| Check | Result |
|---|---|
| Decisions on the 2,655 released windows, recording order | **0 differ**; probability change mean 8.0e-4, largest 2.6e-2 |
| Decisions under the fixed permutation of every session | **0 differ**; probability change mean 9.0e-4, largest 1.9e-2 |
| The shipped ZIP twice in the same container | identical (0 differ, change 0) |
| The same comparison inside the Modal-free container (`compare --gpu`, A10G, recording order) | agreement 100.00 %, change mean 8.0e-4, largest 2.6e-2 |
| Stress test, 27 cases | 27 pass in the Modal-free container (A10G) and 27 pass on an A100; smallest agreement 0.938 |
| Bit-identical members of the ZIP | `submission.py`, `REVE_LICENSE.txt`, `REVE_NOTICE.txt` |
| Bit-identical arrays of `weights.npz` | 11 of 141: all 8 arrays of the run-identity encoder, and one each of the recogniser, the window-mean model and ShallowNet. Of the 130 others, 107 differ by less than 1e-6 of their size: the classical part, refitted on another CPU. The rest are retrained networks |
| Person-conditioned networks, training file by training file | **9 of 24 files bit-identical in every tensor** (6 of 8 FBCNet files, 3 of 6 REVE files); in the ZIP, 1,551 of 4,239 tensors of `pcond.pt` |
| `night.pt` | 13 of 61 tensors bit-identical (the two read-outs). The four encoders differ: the card was an "NVIDIA A10G", the shipped encoders are from "NVIDIA A10" cards. The night branch alone gives 89 other answers in 10,620 (56 streams) |
| `fbcnet.pt`, `inceptionmi.pt`, `reve_lora.pt`, `pop.pt` | not bit-identical (another card model than the shipped training's; the shipped teacher also predates the deterministic switch) |

The bit-identical networks of run A are the evidence that the local route computes the same thing as the Modal route: with the same inputs, and where the card model is the one the shipped training ran on, the weights come back bit for bit. Where it is not, the weights differ and no decision does.

The decision rows and the bit-identity rows come from `track2/local_chk_modal.py`, which reuses the check jobs of the earlier rehearsals unchanged and ran on an A100; the per-file comparison from `track2/local_chk_v15pe.py`. Numbers: `reports/track2/local-rebuild-checks.json`, `reports/track2/local-rebuild-v15pe.json`.

### Run S: another card model

Rebuilt ZIP sha256 `a3ded1e1…`. Every network was trained on an L40S, so none is bit-identical. Decisions against the shipped ZIP: 0 of 2,655 differ in recording order and 0 under the permutation; probability change mean 1.8e-3 and 2.1e-3, largest 3.6e-2 and 3.7e-2. Stress test: 27 of 27 in the container and on an A100. Night branch alone: 95 other answers in 10,620.

### Faults found and fixed during the runs

Both are in the repository now.

1. The image had no C compiler. torch 2.14 compiles Triton kernels at run time, and the person-conditioned trainings stopped with "Failed to find C compiler". The Dockerfile now installs `build-essential`, and the script checks for a compiler before it starts.
2. The stress test's script finds the repository through its own resolved path. The stand-in had linked it into `/repo`, so its result went to another folder than the launcher reads. Source files of an image are now copied to their container path.

### Not verified

- A build of the Dockerfile with Docker itself. The image was built from this Dockerfile by the rental's builder; with Docker only the first steps (base image, uv, build context) were run on our side. Under the rental's builder the image is 62 GB, because that builder stores hard-linked files once per environment; we have not measured its size under Docker.
- The download of the window file and of the shipped ZIP with a GitHub token inside the container. In runs S and A both files were put in place by hand and passed the same sha256 checks; run B used neither. The download code is the Modal route's and was verified there on 21 November.
- The route without Docker on a machine that builds its environments itself. It runs the same script and the same environment code as the image build.
- More than one GPU job at once with a private `/tmp` per job (root on a machine). The mechanism is tested with a toy launcher only.
- A card with less than 24 GB, and a card that is not from NVIDIA.
- New people. The released windows are training data of every part, so equal decisions on them are a necessary check and not a measure of the sealed score.

## Tests

`.venv/bin/python -m pytest tests/test_track2_local_backend.py -q` (14 tests, about 6 seconds, CPU only): argument passing, the mapping of volumes and image files to container paths, ordered and sequential maps, retries, exit status, the volume commands, the `/tmp` handling, the refusal to run next to Modal credentials, and that every launcher of the rebuild loads under the stand-in.
