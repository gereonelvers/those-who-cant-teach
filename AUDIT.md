# Reproducibility audit: Track 2, sealed submission 1060839 (team PNPL)

This file is the auditor's entry point. It says what the submission is, what the exact configuration is, how to retrain it
(two routes, section 3), what that costs, what to expect from the retrained model, and where the rules are met in the code.

Short method description: [`METHOD_DESCRIPTION.md`](METHOD_DESCRIPTION.md). What is in this repository and where it came
from: [`README.md`](README.md). Contact: see the form.

**If you received the archive `pnpl-track2-audit-1060839.zip`:** it is self-sufficient. Unpack it and go to section 4. It
holds this repository, the submitted package and the training windows at the paths where the pipeline looks for them, so
no access to our GitHub repository, no token and no `git clone` is needed. The primary route (4A) needs one Linux machine
with one 24 GB NVIDIA GPU and no account anywhere.

## 1. The submission

| | |
|---|---|
| Competition | EEG Foundation Challenge 2026, Track 02 (PROTEUS, BCI decoding), [Codabench 17982](https://www.codabench.org/competitions/17982/), sealed phase |
| Team | PNPL |
| Codabench submission id | **1060839**, uploaded 19 November 2026, 20:39 CET |
| Package | `pnpl-proteus-gated-v34b` |
| Sealed score, run time | **0.860**, 2,012.68 s |
| ZIP | `pnpl-proteus-gated-v34b.zip`, 556,969,243 bytes, sha256 `71ea0de5a617d094306cafb42d90b9a577e63c1772de085891f31b0b67797d0d` |
| Where the ZIP is | in the archive at `artifacts/track2/release/pnpl-proteus-gated-v34b.zip`, and in the release [`track2-v34b`](https://github.com/gereonelvers/eeg-challenge-2026-track2-audit/releases/tag/track2-v34b) of the repository (the file that was uploaded, byte for byte) |
| Inference code | `submission.py` in the ZIP = [`track2/proteus_submission.py`](track2/proteus_submission.py) in this repository, sha256 `d591695daf9821e2e9d0913e35d6163ac8de5e6fee9b6b6dda20d3283e6b741d` |

The ledger entry is [`reports/track2/submission-1060839.json`](reports/track2/submission-1060839.json).

**How the uploaded ZIP was made.** `gated-v34b` is the earlier package `gated-v32sa` plus one new fitted file, `night.pt`,
and one configuration key. Its parts were trained on different days between mid-October and 18 November, as the method grew, and
the ZIP was assembled from the `gated-v32sa` ZIP and `night.pt` ([`reports/track2/chain-v34b.md`](reports/track2/chain-v34b.md)). The
commands in section 4 are the same pipeline run in one go (4B on Modal, as the parts were trained; 4A on one machine): they
retrain every fitted part from the public data and build the ZIP from the result.

## 2. The exact configuration

Three files describe the shipped ZIP, and one describes its training. All are committed under [`config/`](config/).

| File | What it is |
|---|---|
| [`config/gated-v34b.config.json`](config/gated-v34b.config.json) | The configuration inside the shipped ZIP: the entry `config_json` of `weights.npz`, which `load_model` reads. 166 entries |
| [`config/gated-v34b.members.json`](config/gated-v34b.members.json) | The ZIP's sha256 and its 11 members with size and sha256 |
| [`config/gated-v34b.model_card.json`](config/gated-v34b.model_card.json) | `model_card.json` from the ZIP: data, external corpora, pretrained weights and every part, as declared at build time |
| [`config/gated-v34b.training.json`](config/gated-v34b.training.json) | The training configuration: the package definition and the stage recipes that [`track2/reproduce.py`](track2/reproduce.py) holds, with the pins of the inputs |

- `tools/zip_manifest.py <zip>` prints the first three for any ZIP. With `--against config/gated-v34b` it compares a rebuilt
  ZIP with the shipped one, member by member and configuration entry by entry.
- `tools/dump_training_config.py` prints the fourth from the code, so the file can be checked against the pipeline.
- The package definition is `packages()["pnpl-proteus-gated-v34b"]` in `track2/reproduce.py`. Seeds, epochs and steps of
  every network are in the stage recipes named in `config/gated-v34b.training.json`.

Members of the shipped ZIP:

| Member | Bytes | sha256 |
|---|---|---|
| `submission.py` | 199,097 | `d591695daf9821e2e9d0913e35d6163ac8de5e6fee9b6b6dda20d3283e6b741d` |
| `weights.npz` (141 arrays and the configuration) | 33,153,266 | `8fdcdb34d0d906a761f0d69786d0775a794168afe4c0096e854e8a34d06a3a24` |
| `model_card.json` | 19,690 | `00e7784eae4bcbede5deab29aa1cb91197a59f9610e89ac672d25671acf4b25e` |
| `REVE_LICENSE.txt` | 17,760 | `cda77c38a1fcf002009678642608748f221458f83bc5ee3944f1e0c83939cd96` |
| `REVE_NOTICE.txt` | 740 | `c70e87d985b0d83ebb5d52bafe8f830277425a2dd42bd42b2650a98f5491abdf` |
| `fbcnet.pt` | 621,235 | `19fa4317e2b219f5f3ba832f8909a595b2646f0d2477a6e3ae465d249f29ce3c` |
| `inceptionmi.pt` | 105,756,557 | `f2d96da1d7348746c611cacec1f82f5a4a697178effcd7851aee1b240690e3ff` |
| `pcond.pt` | 387,923,620 | `7180eb28cdda57626537e37c3c77f7a455fd81eaa89516512d6c5d552f9fb8c6` |
| `pop.pt` | 2,253,510 | `6c3a98a49158da96aac83c9a5ee0dc43f7ce6d3e72865fd87b6758f98825e54e` |
| `reve_lora.pt` | 69,741,973 | `e44dc7c2e914a32f244d50398c7217d23320ba6eef8282f917710217a69411bd` |
| `night.pt` | 3,149,438 | `3189dab22a30e9ea57cba761458561690b589767c36076e2cde28407187b94fd` |

## 3. Two routes, and what each needs

There are two ways to retrain the model. Both run the same training code, recipes, seeds and configuration (section 2).
They differ in where the training jobs run.

| | **A. Platform-agnostic** (primary route) | **B. Original pipeline on Modal** |
|---|---|---|
| Where the training runs | on one Linux machine with one 24 GB NVIDIA GPU, in Docker or as root; GPU jobs one after the other | as apps on [Modal](https://modal.com), GPUs of its `A10G` pool, up to 24 jobs at once |
| Accounts | **none** | a Modal account with about USD 25 of credit |
| Time | **12 to 12.5 hours** on one NVIDIA A10G (9.0 GPU-hours of training), measured twice | about **2 h 45 min** (about 10 A10G GPU-hours) |
| Cost | the price of the machine; our rented A10G container (16 cores, 64 GB) cost about USD 2 per hour, about USD 25 for the run | about **USD 18** |
| State | verified end to end on 24 and 25 November 2026 in containers without the Modal client, twice on an A10G (once with the pinned window file, once from public data only) and once on an L40S: in every run 0 of 2,655 released decisions differ from the shipped package, stress test 27 of 27 (section 7) | how the submitted model was trained; rehearsed from scratch twice on 21 November: 0 of 2,655 decisions differ (section 7) |

**Which route produced the shipped weights.** Route B. Every fitted file in the submitted ZIP was trained by the Modal
launchers in `track2/` (`*_modal.py`, `modal_*.py`). **Route A runs the same launcher files, unchanged, through a local
stand-in for the Modal client** ([`track2/local_backend/`](track2/local_backend/README.md)): every Modal function call
becomes one process on the machine, Modal volumes become folders at the same mount paths, and the Python packages of each job
are installed from the pins that the launcher's own image definition names. Route A never talks to Modal: the stand-in
refuses to start when the Modal SDK is installed in its interpreter or Modal credentials are in reach. The full guide to
route A, with what differs from route B line by line, is
[`docs/track2/audit/LOCAL_REPRODUCTION.md`](docs/track2/audit/LOCAL_REPRODUCTION.md).

**Needed for both routes**

1. **This archive, unpacked.** `pnpl-track2-audit-1060839.zip` holds this repository and the two large files the pipeline
   needs, at the paths where it looks for them. Nothing else of ours is needed: no access to our GitHub repository, no token,
   no secret, no stored data.

   | File in the archive | What it is | Check |
   |---|---|---|
   | `data/track2/official/proteus_windows_uv.npz` (210 MB) | the extracted PROTEUS windows every shipped model was trained on | stage `data` uses it only if its sha256 is the pinned `6030e45a…ed5e` |
   | `artifacts/track2/release/pnpl-proteus-gated-v34b.zip` (557 MB) | the submitted package, byte for byte | stage `compare` uses it only if its sha256 is the committed `71ea0de5…7d0d` |

   If you work from a clone of the repository instead of the archive, the pipeline downloads these two files from the
   repository's releases (`track2-data-windows`, `track2-v34b`). That needs read access while the repository is private:
   `export GH_TOKEN=<token>` or `gh auth login`.
2. **Network access to public servers.** Everything else is downloaded during the run from its publisher, without an
   account:

   | What | From | Used by |
   |---|---|---|
   | PROTEUS release, nm000290 v1.0.0 (1.6 GB) | `https://data.nemar.org/nm000290/v1.0.0/` | stage `data` downloads and verifies it in any case; it is read only if the windows are extracted again |
   | REVE weights and electrode positions | `https://huggingface.co/brain-bzh/reve-base`, `https://huggingface.co/brain-bzh/reve-positions`, at pinned revisions | stages `data`, `deep`, `v15`; inference |
   | Organizers' harness, two pinned commits | `https://github.com/neural-interfaces26/2026-competition` | `scripts/bootstrap.sh` |
   | Six of the teacher's eight datasets: Dreyer2023, Lee2019 MI, PhysionetMI, Shin2017 A and B, BNCI2015004 | their publishers' servers (Zenodo, GigaDB, PhysioNet, TU Berlin, BNCI Horizon 2020), as MOABB 1.7.2 resolves them | stage `corpus` |
   | ds004148 | `https://s3.amazonaws.com/openneuro.org/ds004148` | stage `corpus` |
   | Shin 2018 | `http://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/EEG/` | stage `corpus` |
   | Python packages and Python builds | `https://pypi.org`; uv's Python builds from `https://github.com/astral-sh/python-build-standalone` | the environments |
   | Route A with Docker: base image, system packages, uv | `nvidia/cuda:13.0.3-base-ubuntu24.04` (Docker Hub), Ubuntu's package archive, `https://astral.sh/uv/` | the image build |
   | Route B: the Modal client 1.6.4 | `https://pypi.org` | `scripts/bootstrap.sh` |

**Needed for route A only**

- **Machine:** Linux x86-64, one NVIDIA GPU with 24 GB (verified on an NVIDIA A10G), 8 CPU cores or more, 32 GB of memory or
  more. Measured peaks: 6.5 GB per corpus download (the script starts one per 8 GB of memory, at most eight), 10 GB for the
  corpus alignment, 14 GB for a person-conditioned training job, 6 GB for the night views.
- **Disk:** plan for 100 GB free. The run writes about 25 GB. The Docker image comes on top: it holds twelve Python
  environments (`.venv`, `.venv-official2` and ten for the launchers), most with torch and its CUDA libraries. Under the builder of our GPU rental, which stores every environment's
  files separately, they take 62 GB. Their distinct files come to about 10 GB, and that is the size to expect where the
  builder keeps the hard links between environments; we have not measured the image under Docker itself (section 7).
- **Software:** Docker with the NVIDIA container toolkit (`docker run --gpus all` works). Without Docker: root on the
  machine, [uv](https://docs.astral.sh/uv/), `git` and a C compiler (section 4A, "Without Docker").
- No Modal account, no Modal client, no GitHub token.

**Needed for route B only**

- **A Modal account with about USD 25 of credit.** Any Modal workspace works. Nothing of ours is needed in it: no secret,
  no volume, no stored data. The stages create their own volumes in your workspace.
- **A Linux or macOS machine** with at least 8 GB of memory, of which one process may use about 6 GB (the night views), about
  20 GB of free disk, `git`, `curl` and [uv](https://docs.astral.sh/uv/). It drives the run for about 3 hours and does the CPU
  parts (window file, read-out fits, classical fit, packaging). No local GPU. The eight external datasets are downloaded
  inside Modal's containers.

**What comes from where (both routes).**

| Input | Source | Check |
|---|---|---|
| PROTEUS release, nm000290 v1.0.0 (1.6 GB) | `data.nemar.org`, by `track2/download_proteus.py` | every file against the release manifest |
| Extracted window file `proteus_windows_uv.npz` | in the archive; in a clone, the release `track2-data-windows` (with `--data-from-release`); or extracted locally from the PROTEUS release | sha256 `6030e45a…ed5e`; a local extraction is checked against a fingerprint |
| REVE weights and electrode positions | Hugging Face `brain-bzh/reve-base`, `brain-bzh/reve-positions` | pinned snapshot hashes |
| The teacher's eight external datasets | their publishers: MOABB 1.7.2 for Dreyer2023, Lee2019 MI, PhysionetMI, Shin2017 A and B, BNCI2015004; the OpenNeuro S3 bucket for ds004148; the TU Berlin server for Shin 2018 (`track2/pretrain_prep.py`) | people and windows per dataset against the shipped corpus (`EXPECTED` in `track2/modal_pretrain.py`) |
| Organizers' harness | `github.com/neural-interfaces26/2026-competition`, two pinned commits, by `scripts/bootstrap.sh` | commit hashes |
| Shipped ZIP (only for the comparison) | in the archive; in a clone, the release `track2-v34b` | sha256 `71ea0de5…7d0d` |

- **Stage `corpus`** downloads the eight datasets, one process (route A) or one Modal container (route B) per person,
  prepares them like PROTEUS and writes them to the volume `pnpl-track2-pretrain` under `/<prefix>corpus` and
  `/<prefix>aligned` (route A: a folder of that name under the store). The teacher (stage `pop`) then trains on
  `/<prefix>aligned`.
- **Stage `runid`** needs a corpus folder to exist, although its recipe reads no external data (`"ext": []`). It takes
  `/<prefix>corpus`, which stage `corpus` built in the same run. Nothing has to be passed by hand.
- One person of Shin 2018 (number 17) cannot be read from the publisher's archive. The shipped corpus lacks that person
  too, and the stage knows it (`KNOWN_MISSING`).

## 4. How to retrain

Unpack the archive first. Every command below is run in the unpacked folder. No `git clone` is needed, and the folder does
not have to be a Git checkout.

```bash
unzip pnpl-track2-audit-1060839.zip && cd pnpl-track2-audit-1060839
# optional: the pipeline checks both files itself before it uses them
(cd data/track2/official && sha256sum -c proteus_windows_uv.npz.sha256)
(cd artifacts/track2/release && sha256sum -c ../pnpl-proteus-gated-v34b.sha256)
```

### 4A. Platform-agnostic route (Docker or plain Linux, one 24 GB NVIDIA GPU, no Modal account)

**The one command:**

```bash
docker build -f docker/Dockerfile.track2-audit -t pnpl-track2-audit .
docker run --rm --gpus all --ipc=host -v "$PWD":/work -w /work pnpl-track2-audit \
    bash scripts/reproduce_local.sh --prefix audit-local- --stress
```

The retrained package is **`artifacts/track2/repro/audit-local-pnpl-proteus-gated-v34b.zip`**.

- **What the script does.** [`scripts/reproduce_local.sh`](scripts/reproduce_local.sh) checks the machine (GPU, C
  compiler, no Modal SDK and no Modal credentials), prepares the environments, and runs the stages one after the other:
  `data`, `corpus`, `deep`, `v15`, `pop`, `runid`, `night`, `package`, `compare`, and with `--stress` the 27 contract cases
  of `track2/stress_test.py` on the rebuilt ZIP. It is the same as
  `.venv/bin/python -m track2.reproduce all --backend local --prefix audit-local- --only pnpl-proteus-gated-v34b --gpu`,
  with a time stamp per stage and a summary at the end.
- **The prefix** names everything the run writes. Rebuilt files carry it, and no shipped file is written. Use a prefix that
  was not used in this folder before: outputs that exist under a prefix are reused, not retrained.
- **If the command stops**, run the same line again. A stage whose output exists is skipped.
- **The window file and the shipped ZIP** are taken from the archive (table in section 3) after their sha256 has been
  checked. No token and no download from our repository is involved. If you delete the window file, stage `data` extracts
  the windows from the public PROTEUS release with the organizers' code instead. On Linux that extraction differs from the
  pinned file in the last float bit of a few samples; the stage accepts it within a stated tolerance and says so, and every
  network is then another draw of its recipe (section 8). If you delete the shipped ZIP, the comparison is skipped with a
  message.
- **Time on one NVIDIA A10G: 12 to 12.5 hours** (two verified runs, 24 and 25 November; run A with the pinned window file
  and the shipped ZIP in place, as in this archive; run B from public data only):

  | Stage | Run A, wall | Run B, wall | GPU time in the jobs (A / B) |
  |---|---|---|---|
  | `data` | 1 min (window file in place) | 3 min (download and extraction) | |
  | `corpus` (8 downloads at once; 402 people, 90,419 windows, as shipped, in both runs) | 77 min | 73 min | |
  | `deep` (5 jobs) | 75 min | 75 min | 74 / 73 min |
  | `v15` (24 jobs, then export and check on the CPU) | 385 min | 372 min | 360 / 350 min |
  | `pop` (4 fits, read-out refit, export) | 92 min | 103 min | 89 / 100 min |
  | `runid` | 3 min | 3 min | 2.5 / 2.5 min |
  | `night` (4 encoders; then a comparison of 56 streams on the CPU, about an hour) | 82 min | 69 min | 13.5 / 13.5 min |
  | `package` | 7 min | 17 min | |
  | **to the ZIP** | **12.0 h** | **11.9 h** | **9.0 / 9.0 GPU-hours** |
  | `compare --gpu` | 19 min | skipped (no shipped ZIP in that container) | 18 min / – |
  | `--stress` | 8.5 min | 8.3 min | 8.5 / 8.3 min |
  | **total** | **12.5 h** | **12.0 h** | |

  Run A's container had 16 CPU cores and 64 GB of memory, run B's 8 cores and 32 GB. The image build comes before that
  and is not in the table. A single training job takes the same time on both routes; route A is slower in wall time
  because it runs the jobs one after the other. Each run wrote about 20 GB to disk; the largest process used 10 GB of
  memory, and the eight corpus downloads together up to 52 GB.
- **Outputs, and how to check them:**
  - `artifacts/track2/repro/audit-local-pnpl-proteus-gated-v34b.zip`: the rebuilt package, a normal submission ZIP
    (section 6).
  - `reports/track2/reproduce-compare.json`: the share of the 2,655 released windows on which the rebuilt and the shipped
    ZIP decide the same (`agreement`; expected 1.0), and the mean and largest change of a class probability (run A:
    8.0e-4 and 2.6e-2).
  - The stress test prints its 27 cases; expected: 27 pass.
  - `artifacts/track2/repro/audit-local-local-run.json` and the lines printed at the end: the ZIP's sha256, the GPU
    model, wall time per stage, every training job with its card and seconds, and the comparison.
  - `artifacts/track2/night/audit-local-v34/check.json`: the rebuilt `night.pt` against the shipped file, tensor by tensor.
  - `artifacts/track2/repro/logs/audit-local-local-stages.tsv`: start, end and exit status of every stage.
  - `.cache/track2/local-backend/provenance.jsonl`: one line per function call with the card, the environment and the peak
    memory.
  - `python3 tools/zip_manifest.py artifacts/track2/repro/audit-local-pnpl-proteus-gated-v34b.zip --against config/gated-v34b`
    shows which members are byte-identical to the shipped ZIP and which configuration entries differ (section 6).
- **A retrained package is never byte-identical to the shipped ZIP**, on any platform. The check is the comparison: equal
  decisions on the released windows, and bit-identical networks where the GPU model is the one the shipped training ran on
  (section 7).
- **Without Docker.** On a machine where you are root (a rented GPU machine, for example) with uv, `git` and a C compiler
  (`apt-get install build-essential`): `bash scripts/reproduce_local.sh --prefix audit-local- --stress`. The script then
  builds the same environments itself. Root is needed because the launchers address their volumes and image files by
  absolute container paths (`/vol`, `/ext`, `/v`, `/out`, entries under `/data`, `/hf`, `/repo`, `/harness`, two files
  under `/root`); the script stops with a message if one of these paths exists and is not its own link.
- **Options and knobs** (`--stages`, `--no-gpu-compare`, `--force`, `PNPL_LOCAL_STORE`, `PNPL_LOCAL_CPU_JOBS`,
  `PNPL_LOCAL_GPU_JOBS`, …): [`docs/track2/audit/LOCAL_REPRODUCTION.md`](docs/track2/audit/LOCAL_REPRODUCTION.md), "Knobs".
- **Tests of the stand-in:** `.venv/bin/python -m pytest tests/test_track2_local_backend.py -q` (14 tests, seconds, CPU).

**What route A keeps and what it changes.** It keeps the package definition and every recipe (section 2), the inputs and
their checks (section 3), the launcher files and the training code they run, the form of the rebuilt ZIP and how to evaluate
it (section 6). It changes where a job runs (one process per job on one machine), the Python build and base system (uv's
Python builds on Ubuntu 24.04 instead of Modal's `debian_slim` image), and the GPU model: the card of the machine instead
of whatever Modal's `A10G` pool hands out. Time-outs and memory limits of the Modal functions are not enforced. The night
stage does not train a seed again when the card is not an "NVIDIA A10" (one machine has one card model); it records the
card and prints a note. The only change to `track2/reproduce.py` is a guarded switch `--backend local`.

### 4B. Original pipeline on Modal (as used for the sealed submission)

```bash
bash scripts/bootstrap.sh                 # .venv (Python 3.13), .venv-official2 (Python 3.12), .venv-modal (Modal 1.6.4), vendor/
.venv-modal/bin/modal setup               # or: .venv-modal/bin/modal token set --token-id <id> --token-secret <secret>
.venv-modal/bin/modal environment create pnpl-audit && export MODAL_ENVIRONMENT=pnpl-audit   # optional: an empty environment

.venv/bin/python -m track2.reproduce all --prefix audit- --only pnpl-proteus-gated-v34b --gpu --data-from-release
```

The retrained package is **`artifacts/track2/repro/audit-pnpl-proteus-gated-v34b.zip`**.

- **Stages**, in this order: `data`, `corpus`, `deep`, `v15`, `pop`, `runid`, `night`, `package`, `compare`. Three more
  stage names (`personal`, `pdeep`, `pcond`) belong to earlier packages and skip themselves.
- **The prefix** names everything this run writes, locally and on the Modal volumes. Use one that has not been used in
  that Modal environment: outputs that exist under a prefix are reused, not retrained.
- **If the command stops** (a lost connection, a pre-empted container), run the same line again. Finished stages and
  finished training jobs are fetched, not repeated.
- **`--data-from-release`** makes stage `data` use the window file that every shipped model was trained on, and accept it
  only with the pinned sha256. From the archive the file is already in place and nothing is downloaded; in a clone the
  stage downloads it from the release. Without the flag and without the file the stage extracts the windows from the
  PROTEUS release. Both are valid; the difference is in section 7.
- **`--gpu`** makes stage `compare` stream the released windows through the shipped and the rebuilt ZIP on a Modal GPU.
  On a CPU the same comparison takes hours.
- **The Modal client.** `reproduce.py` uses a `modal` on `PATH` first, then `~/.local/bin/modal`, then
  `.venv-modal/bin/modal`. If you have another Modal client on `PATH`, it should be version 1.6.4.
- **From a clone instead of the archive:** `git clone https://github.com/gereonelvers/eeg-challenge-2026-track2-audit.git`
  and `export GH_TOKEN=<token with read access>` (or `gh auth login`) before the command; the two files are then downloaded
  from the releases. Without access, put the window file at `data/track2/official/proteus_windows_uv.npz` and the shipped
  ZIP at `artifacts/track2/release/pnpl-proteus-gated-v34b.zip`, as the archive does. Without the shipped ZIP only the
  comparison is skipped; the training is not affected.
- **One stage at a time** is possible: `.venv/bin/python -m track2.reproduce <stage> --prefix audit- --only pnpl-proteus-gated-v34b [--gpu] [--data-from-release]`.

The two from-scratch rehearsals of 21 November used this command with two package names
(`--only pnpl-proteus-gated-v34b,pnpl-proteus-gated-v34t4`): one training, two ZIPs that differ in configuration constants.
With one name the training is the same. They ran without `--data-from-release`, which was added after them (section 7).
Commands and checks for a rehearsal are in [`REHEARSAL.md`](REHEARSAL.md).

### 4C. Expected messages, and what to do after an interruption

- **`ERROR ('shin2018wg', 17, False, '<prefix>corpus') FileNotFoundError(2, 'No such file or directory')`** in stage
  `corpus`, on both routes, with a traceback that names a file `wor2.eeg`. This is the one person of Shin 2018 whose
  archive at the publisher cannot be read (section 3). The stage knows this person (`KNOWN_MISSING` in
  `track2/modal_pretrain_data.py`), goes on and ends with exit 0. The lines to look for are
  `shin2018wg: 25 subjects ok` and the totals **402 people, 90,419 windows**, which the stage checks against the shipped
  corpus itself. Any other missing person stops the stage.
- **If a run is interrupted** (a lost connection, a machine that was rebooted or taken back by its provider, a full disk):
  **repeat the same command in the same folder.** Finished stages skip themselves, and training jobs that had finished are
  fetched, not trained again. On route A this needs the folder to have survived, with its `.cache/track2/local-backend`
  (the networks trained so far are there); on route B the finished jobs are on your Modal volumes. Our own rehearsals of
  this path, and one fault it had in an earlier build of this archive, are in
  [`REHEARSAL_RESULTS.md`](REHEARSAL_RESULTS.md), section 5.
- **Harmless warnings** we see in every run: Hugging Face's note about unauthenticated requests (the REVE weights are
  public), `InsecureRequestWarning` from one publisher's download server in stage `corpus`, braindecode's `UserWarning`
  about filter banks, and `Could not initialize NNPACK` on CPUs without that instruction set.
- **Route A on a card that is not an "NVIDIA A10":** stage `night` prints a NOTE that the encoders will differ from the
  shipped ones and then compares the night branch's answers on 56 streams on the CPU, which takes 65 to 75 minutes with
  little output. This is expected (section 7).

## 5. Expected time and cost

**Route A:** 12.5 hours on one NVIDIA A10G, 9.0 GPU-hours of training; table in section 4A. The cost is the price of the
machine. Our rented container (one A10G, 16 cores, 64 GB) was billed at about USD 2 per hour, about USD 25 for the run.

**Route B:** measured in our from-scratch rehearsal of 21 November 2026 on Modal (fresh Linux machine, empty Modal
environment), billed at that day's rates (A10G USD 1.10 per GPU-hour). Source:
[`reports/track2/chain-v34-rebuild.md`](reports/track2/chain-v34-rebuild.md), section 4.

| Stage | What it does | Where | Wall time | GPU-hours | Billed (USD) |
|---|---|---|---|---|---|
| `data` | PROTEUS release (checksummed), REVE snapshots, window file | local | 2 min | | |
| `corpus` | the teacher's eight datasets, 402 people | Modal CPU, one container per person | 32 min | | 2.28 |
| `deep` | ShallowNet, FBCNet, REVE-LoRA, InceptionMI | Modal `A10G`, 5 jobs | 34 min | 1.26 | 1.87 |
| `v15` | person-conditioned networks | Modal `A10G`, 24 jobs; export on local CPU | 41 min | 6.42 | 9.94 |
| `pop` | teacher, 12 seeds | Modal `A10G`, 4 jobs; read-out on local CPU | 25 min | 1.46 | 2.09 |
| `runid` | run-identity encoder | Modal `A10G` | 4 min | 0.06 | 0.16 |
| `night` | night file: four encoders, two read-outs | Modal `A10G`, 4 to 5 jobs; local CPU 34 s, 6 GB | 10 min | 0.41 | 0.64 |
| `package` | classical fit, recogniser, ZIP | local CPU, 2 to 3 GB | 6 min (two ZIPs) | | |
| **Training, to the ZIP** | | | **2 h 42 min** | **9.6** | **17.0** |
| `compare --gpu` | rebuilt against shipped | Modal `A10G` | 11 min (two pairs) | 0.59 | 0.92 |

- **In all for route B: about 10 A10G GPU-hours, USD 18, and 2 h 45 min.**
- `package` and `compare` were measured for two ZIPs. With one package name they handle one ZIP; we did not time that
  separately.
- The second rehearsal took 2 h 37 min. Its night stage cost USD 0.98, because three of the four seeds first landed on the
  other card model and were trained again (section 8).
- The times assume that Modal starts the 24 jobs of `v15` side by side. If GPUs are scarce, the stage waits longer; the
  GPU-hours stay the same.

## 6. How to evaluate the retrained model

- **The rebuilt ZIP is a normal submission ZIP** (`artifacts/track2/repro/audit-local-pnpl-proteus-gated-v34b.zip` from
  route A, `artifacts/track2/repro/audit-pnpl-proteus-gated-v34b.zip` from route B). It has the same eleven members as the uploaded one, and its
  `submission.py` is byte-identical to the uploaded file. Run it through the sealed evaluation exactly as submission
  1060839 was run.
- **Entry points** (the competition's contract): `Solver.load_model(meta)` in `submission.py` returns the model. The
  harness makes a deep copy per participant × session stream, calls `reset_state()` and then `predict(X)` with one window
  at a time. `predict` returns the class index (0 motor imagery, 1 mental subtraction, 2 word generation).
- **REVE base weights are not in the ZIP.** As for the uploaded package, `load_model` reads `brain-bzh/reve-base`
  (`model.safetensors`) from the local Hugging Face cache, or from the path in `REVE_BASE_WEIGHTS`. The competition worker
  provides them. If they are missing, `load_model` raises `FileNotFoundError`; it does not continue without the branch.
- **Run time.** The rebuilt ZIP runs the same code on files of the same size. In our full-scale rehearsal on A100 cards the
  rebuilt and the shipped package took 157.7 and 146.0 ms per window on two different node types.
- **A check you can run before the sealed evaluation.** Stage `compare` writes `reports/track2/reproduce-compare.json`:
  the share of the 2,655 released windows on which the rebuilt and the shipped ZIP decide the same (`agreement`), and the
  largest and mean difference of a class probability. In the rehearsals of both routes the agreement was 1.0. This check cannot fail
  badly, because the released windows are training data for both packages. It shows that the rebuild is the same model,
  not how it scores on new data.
- `tools/zip_manifest.py <rebuilt ZIP> --against config/gated-v34b` shows which
  members are byte-identical to the shipped ZIP and which configuration entries differ. Expect differences only in the
  provenance entries (`*_source`, `rid_train.run`, `fit.night_source`) and in a few fitted floats in their last digits.
  The shipped `model_card.json` names the commit `917ccc0` of the team's source repository as `code_commit`. A rebuild
  from the unpacked archive has no Git commit to name and leaves `code_commit` empty; a rebuild from a clone names the
  clone's commit.

## 7. What reproduces bit for bit, and what by its decisions

**Bit-identity depends on the GPU card model.** A training of ours repeats bit for bit on the same card model and
differs on another. Modal's `A10G` pool, where the shipped networks were trained, hands out two card models, "NVIDIA A10"
and "NVIDIA A10G"; the shipped night encoders are from "NVIDIA A10" cards, the shipped person-conditioned networks from
both. So what comes back bit for bit depends on the card a rebuild runs on, on either route. No decision on the released
windows changed in any rebuild, on any card.

**Route B (Modal's `A10G` pool: cards "NVIDIA A10" and "NVIDIA A10G").** Source: the two rehearsals of 21 November
([`reports/track2/chain-v34-rebuild.md`](reports/track2/chain-v34-rebuild.md); numbers in `chain-v34-rebuild.json` and
`chain-v34-rebuild2.json`). The first trained on the pinned window file, the second on a window file extracted on Linux.

| Part | With the pinned window file (`--data-from-release`) | With a Linux extraction (no flag) |
|---|---|---|
| `submission.py`, licence files | byte-identical | byte-identical |
| `night.pt` | **byte-identical** (sha256 `3189dab2…`, 61 of 61 tensors), if all four seeds are trained on "NVIDIA A10" cards | differs: another draw of the recipe |
| InceptionMI, REVE-LoRA, FBCNet as trained, run-identity encoder | identical tensor for tensor (the FBCNet export differs in the last float32 bit) | differ |
| Classical decoder, recogniser, window-mean model, metric | last bits only (121 of 123 arrays differ, 94 of them by under 1e-12) | last bits (all under 1e-3) |
| ShallowNet, person-conditioned networks (`pcond.pt`), teacher (`pop.pt`) | retraining noise in every rebuild | retraining noise |
| **Decisions on the 2,655 released windows**, in recording order and under a random permutation | **0 of 2,655 differ**; mean / largest change of a probability 0.00046 / 0.0060 and 0.00059 / 0.0084 | **0 of 2,655 differ**; 0.0013 / 0.036 and 0.0022 / 0.044 |
| **Full-scale rehearsal**: 8 replicas, 21,240 windows, through the organizers' `predict_streams` | **0 of 21,240 differ** | not run |
| Stress test, 27 contract variations | 27 of 27 valid, every case equal to the shipped ZIP's run | 27 of 27 valid |

**Route A (one "NVIDIA A10G" card, 24 GB).** Source: three complete rebuilds of 24 and 25 November in containers
without the Modal client ([`docs/track2/audit/LOCAL_REPRODUCTION.md`](docs/track2/audit/LOCAL_REPRODUCTION.md),
"Verification"; numbers in [`reports/track2/local-rebuild-checks.json`](reports/track2/local-rebuild-checks.json) and
`reports/track2/local-rebuild-v15pe.json`). Run A trained on the pinned window file, which was put in place as this archive
does. Run B is the clean run: the final image, public data only (windows extracted from the PROTEUS release on Linux),
nothing placed or changed by hand, no credential of any kind in the container.

| Check | Run A: pinned window file (ZIP sha256 `820cf5d7…a732b`) | Run B: public data only (ZIP sha256 `0da1b0a4…386da8`) |
|---|---|---|
| **Decisions on the 2,655 released windows**, recording order | **0 differ**; probability change mean 8.0e-4, largest 2.6e-2 | **0 differ**; mean 1.0e-3, largest 3.4e-2 |
| **Decisions under the fixed permutation** of every session | **0 differ**; mean 9.0e-4, largest 1.9e-2 | **0 differ**; mean 1.6e-3, largest 4.5e-2 |
| The shipped ZIP twice in the same container | identical (0 differ, change 0) | |
| The same comparison inside the Modal-free container (`compare --gpu`, A10G, recording order) | agreement 100.00 %, change mean 8.0e-4, largest 2.6e-2 | skipped as designed (no shipped ZIP in that container); made afterwards, rows above |
| Stress test, 27 contract variations | 27 pass in the Modal-free container (A10G) and 27 pass on an A100; smallest agreement 0.938 | 27 pass in the Modal-free container (A10G); smallest agreement 0.938 |
| `submission.py`, licence files | byte-identical | byte-identical |
| Arrays of `weights.npz` | 11 of 141 bit-identical: all 8 arrays of the run-identity encoder, and one each of the recogniser, the window-mean model and ShallowNet. Of the 130 others, 107 differ by less than 1e-6 of their size (the classical part, refitted on another CPU). The rest are retrained networks | 4 of 141 bit-identical |
| Person-conditioned networks, training file by training file | **9 of 24 files bit-identical in every tensor** (6 of 8 FBCNet files, 3 of 6 REVE files); in the ZIP, 1,551 of 4,239 tensors of `pcond.pt` | 0 of 24: the windows differ from the pinned file in the last float bit of a few samples, so every network is another draw of its recipe |
| `night.pt` | 13 of 61 tensors bit-identical (the two read-outs). The four encoders differ: the card was an "NVIDIA A10G", the shipped encoders are from "NVIDIA A10" cards. The night branch alone gives 89 other answers in 10,620 (56 streams); it enters the package at weight 0.04 | the night branch alone gives 84 other answers in 10,620 |
| `fbcnet.pt`, `inceptionmi.pt`, `reve_lora.pt`, `pop.pt` | not bit-identical (another card model than the shipped training's; the shipped teacher also predates the deterministic switch) | not bit-identical |

- The bit-identical networks of run A are the evidence that route A computes the same thing as route B: with the same
  inputs, and where the card model is the one the shipped training ran on, the weights come back bit for bit. Where it is
  not, the weights differ and no decision does.
- A development run of route A on another card type (NVIDIA L40S, 46 GB; stages started in groups, three GPU jobs at once
  for `deep` and `v15`) gave no bit-identical network, as expected, and the same decisions: 0 of 2,655 differ in both
  orders (probability change mean 1.8e-3 and 2.1e-3, largest 3.6e-2 and 3.7e-2); stress test 27 of 27.
- In run A two things were done by hand while it ran, each before the stage that needs it: the C compiler was installed
  (the Dockerfile now installs it), and the stand-in got a fix that is in this repository. Run B needed nothing by hand.

**Not verified for route A** (the list of `LOCAL_REPRODUCTION.md`):

- A build of the Dockerfile with Docker itself. The image was built from this Dockerfile by the builder of our GPU rental;
  with Docker only the first steps (base image, uv, build context) were run on our side. Under the rental's builder the
  image is 62 GB, because that builder stores hard-linked files once per environment; we have not measured its size under
  Docker.
- The download of the window file and of the shipped ZIP with a GitHub token inside the container. In run A and in the
  L40S run both files were put in place by hand, as the archive does, and passed the same sha256 checks; run B used
  neither. The download code is route B's and was verified there on 21 November. From the archive no download is made.
- The route without Docker on a machine that builds its environments itself. It runs the same script and the same
  environment code as the image build.
- More than one GPU job at once with a private `/tmp` per job (root on a machine). The mechanism is tested with a toy
  launcher only.
- A card with less than 24 GB, and a card that is not from NVIDIA.
- New people. The released windows are training data of every part, so equal decisions on them are a necessary check and
  not a measure of the sealed score.

**For both routes:**

- **Judge a rebuild by its decisions and its score, not by file hashes.** ShallowNet, the person-conditioned networks and
  the teacher never come back with the same weights, so the sha256 of a rebuilt ZIP always differs from the shipped one's.
- **We recommend the pinned window file** (in the archive; `--data-from-release` on route B). It is the only way to train on the bytes the shipped model saw. With a Linux
  extraction the probabilities move about three times as much, although no decision changed in the rehearsal.
- **Our own rehearsals of both routes from this archive** are recorded in [`REHEARSAL_RESULTS.md`](REHEARSAL_RESULTS.md).
  - Route B, 25 November: the one command ran from the unpacked archive in an empty Modal environment in one invocation
    (exit 0, 2 h 53 min, USD 17.88); 0 of 2,655 decisions differ from the submitted package in recording order and under
    the permutation, the stress test passes 27 of 27, and `night.pt` came back byte-identical.
  - Route A: a first full run from the unpacked archive was lost after 10.6 hours when the rented container was taken back
    by its provider (three stages done, no stage failed). On 26 November two short runs then took every stage of route A
    through the archive tree in a Modal-free container, with training outputs of the route B run copied in and one or more
    real training jobs per launcher: all stages exit 0, `agreement` 1.0, stress test 27 of 27, and `night.pt` byte-identical
    on an "NVIDIA A10" card. They found one fault in the path of a repeated command, which this build corrects. A second
    full run, which survives the loss of its container, was in progress when the archive was built.

## 8. Known non-determinism, and our estimate of the rebuild noise

**Sources.**

- **GPU card model.** Modal's `A10G` pool serves two card models, "NVIDIA A10" and "NVIDIA A10G", and a request cannot
  choose. For most of our networks a training repeats bit for bit on the same card model and never across models.
  - The night stage handles this itself: it records the card of every seed and trains a seed again, up to three launches
    (`NIGHT_GPU`, `NIGHT_TRIES` in `track2/reproduce.py`), until all four ran on "NVIDIA A10", the model the shipped
    encoders were trained on. If a seed still has the other card, the stage says so and goes on.
  - A night encoder from the other card is a different network. Swapped in for one seed, it changes the night branch's own
    answer on 39 of 10,620 released windows; in the package, at weight 0.04, a log-probability moves by at most 0.096.
  - The other stages take the card they get. The shipped person-conditioned networks are themselves a mixture of both
    card models.
  - InceptionMI and ShallowNet do not repeat reliably even on one card model.
  - Cards of other types (A100, H100, L4, L40S) give yet other weights.
  - Route A trains on the one card of the machine and records it for every job. On an "NVIDIA A10G" the night encoders
    differ from the shipped ones and 9 of the 24 person-conditioned training files come back bit for bit (section 7).
- **Linux against macOS float bits.**
  - The window extraction is bit-exact on the Mac that made the pinned file and not on Linux: 1,111 of 52,250,400 samples
    (in 823 of 2,655 windows) differ, by at most 7.6e-6 µV. The 11 metadata arrays are identical.
  - The classical CPU fit differs in the last bits between the two platforms.
  - PyTorch writes a platform-dependent record into every file it saves, so a file written on a Mac has another sha256
    even when its tensors are equal.
- **Python build and base system.** Route A uses uv's Python builds on Ubuntu 24.04 with the CUDA 13.0.3 base image, route
  B Modal's `debian_slim` image. The package pins are the same; what they pull in is fixed for route A by the lock files in
  `track2/local_backend/locks/` and by a cut-off date for the resolution (`PNPL_LOCAL_EXCLUDE_NEWER`, default 22 November
  2026).
- **The teacher's external corpus.** A corpus downloaded again is not byte-identical (the preprocessing differs in the last
  digits for about 3% of the people, with the container's CPU), so the teacher's two corpus-trained streams differ in
  every rebuild.

**Our estimate of the rebuild noise on the sealed score.** This is an estimate, not a measurement: we have no access to
the sealed split, and we never built a hold-out version of `gated-v34b`.

- **What we measured on training data.** No decision differs between the rebuilt and the shipped package on the 2,655
  released windows or on the 21,240 windows of the full-scale rehearsal. This bounds nothing on new people, because the
  released windows are training data.
- **What we measured on held-out people, for earlier packages of the same family.** For two earlier packages we rebuilt
  the hold-out version (fitted without the two released people P04 and P09) and scored both builds on those two people
  (755 windows, 8 cells):
  - rebuilt minus shipped: −0.27 points for `gated-v29k` (three delivery orders) and −0.21 points for `gated-v30` (twelve
    orders, standard error 0.14);
  - the rebuilt package made the same decision on 98.2 to 99.1% of the held-out windows;
  - over four builds of one earlier hold-out package on three kinds of GPU, the standard deviation of the score was 0.05
    to 0.25 points, depending on the delivery order.
  One point is 0.01 on the leaderboard scale.
- **What this suggests for the sealed score.**
  - Taken directly from those two people, the standard deviation of a rebuild is about **0.2 to 0.3 points, that is 0.002
    to 0.003 on the scale of the 0.860**.
  - The sealed set has many more sessions. If the changed decisions fall independently across sessions, the noise is
    smaller there, a few hundredths of a point up to about 0.1 point (0.001).
  - We cannot show that independence. One retraining is one set of networks, used for every stream, so part of the
    difference may be common to all sessions. Both hold-out rebuilds came out lower than the shipped build, by an amount
    inside their noise.
- **In short:** our estimate of σ for one retraining is 0.001 to 0.003 on the leaderboard scale. We expect the reproduced
  score within about ±0.003 of 0.860, and a difference of up to about 0.006 (twice our upper estimate of σ) would still be
  rebuild noise by this estimate. A larger difference would surprise us, and we would want to look into it with you.

## 9. Where the code is

| Stage | Launcher | Training code |
|---|---|---|
| `data` | `track2/reproduce.py` (`stage_data`) | `track2/download_proteus.py`, `track2/official_extract.py` |
| `corpus` | `track2/modal_pretrain_data.py`, `track2/modal_pretrain.py --mode build` | `track2/pretrain_prep.py`, `track2/pretrain_train.py` |
| `deep` | `track2/modal_deep.py` | `track2/deep_cnn.py`, `track2/deep_reve.py`, `track2/deep_common.py`; exports `track2/deep_fbcnet_branch.py`, `track2/deep_inception_branch.py`, `track2/reve_branch.py` |
| `v15` | `track2/pop_known_permea.py::train_pe` (app of `track2/pop_known_modal.py`) | `track2/v15_core.py`, `track2/pcond_core.py`; export `track2/v15_final.py` |
| `pop` | `track2/runtype_modal.py::main` | `track2/runtype_net.py`, `track2/pop_net.py`, `track2/pop_jobs.py`; read-out and export `track2/runtype_final.py` |
| `runid` | `track2/runid_modal.py::main` | `track2/runid_train.py`, `track2/runid_net.py`; export `track2/runid_plain.py` |
| `night` | `track2/v34_night_modal.py::main` | `track2/v34_night_train.py`, `track2/night_core.py`; read-outs `track2/night_feats.py`, `track2/v34_night_static.py`; file `track2/v34_night_blob.py`; check `track2/v34_night_check.py` |
| `package` | `track2/proteus_package.py` | classical fit, router, recogniser (`track2/known4_fit.py`), window-mean model (`track2/wm_fit.py`), model card |
| `compare` | `track2/modal_compare.py` | streams both ZIPs with `submission.py`'s own code |
| inference | `track2/proteus_submission.py` | copied verbatim into the ZIP as `submission.py` |
| route A | `scripts/reproduce_local.sh`, `docker/Dockerfile.track2-audit`, `track2/reproduce.py --backend local` | the launchers above, run through the stand-in `track2/local_backend/` (`bin/modal`, `shim/modal/`); stress test `track2/modal_stress_test.py`, `track2/stress_test.py`; summary `track2/local_backend/report.py` |

## 10. Inference only, with the shipped ZIP

In the unpacked archive (in a clone: first `export GH_TOKEN=<token with read access>` and
`gh release download track2-v34b --repo gereonelvers/eeg-challenge-2026-track2-audit --pattern '*.zip' --dir artifacts/track2/release`):

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m track2.reproduce data --data-from-release    # REVE snapshot, PROTEUS release; the window file is in place (2 min)
sha256sum artifacts/track2/release/pnpl-proteus-gated-v34b.zip   # 71ea0de5a617d094306cafb42d90b9a577e63c1772de085891f31b0b67797d0d

.venv/bin/python tools/run_inference.py artifacts/track2/release/pnpl-proteus-gated-v34b.zip --streams 3 --per-stream 20
.venv/bin/python tools/run_inference.py artifacts/track2/release/pnpl-proteus-gated-v34b.zip --device cuda      # all 2,655 windows
```

- `tools/run_inference.py` unpacks the ZIP, imports its `submission.py` and streams released windows through it with the
  evaluation's protocol: a deep copy and `reset_state()` per participant × session, one window at a time.
- The networks are sized for a GPU. On a CPU with 4 threads we measured 7 s per window and a peak of 5.6 GB of memory
  (60 windows of 3 streams, 24 November). On an A100 the package takes about 150 ms per window.
- The accuracy it prints is on training data (close to 100%). It shows that the ZIP runs, not how good it is.
- The organizers' own code runs the ZIP as any submission: `vendor/competition-main` is their harness at the commit of the
  sealed phase.

## 11. Rule compliance, with code pointers

Line numbers are those of [`track2/proteus_submission.py`](track2/proteus_submission.py), which is `submission.py` in the
ZIP byte for byte.

1. **Causal per window.** The answer for window t uses window t, earlier windows of the same stream, and constants fitted
   before the stream. Earlier answers are never revised.
   - `StreamModel.decision` (line 3643) handles the windows of a call one at a time, in the order given. For each it calls
     `step` (line 3287) and then `_night_mix` (line 3655). `predict` (line 3667) returns the argmax of that.
   - The in-session learner fits its heads on the stream's earlier windows only, from the twelfth window on
     (`RobustHeadsX.step`, line 2653). The night branch does the same in `NightBranch.step` (line 1882).
   - Tested on the shipped ZIP on a GPU: the check chain's claims on plumbing, causality (prefix runs), isolation and
     degenerate input pass 9 of 9 ([`reports/track2/chain-v34b.md`](reports/track2/chain-v34b.md)).
   - Tested in more detail by an independent review on the ZIP of `gated-v34`, which has the same code and the same files
     and differs only in the night weight (0.05): the same prefix of 25, 60 or 120 windows followed by three different
     futures gives bit-identical outputs (60 of 60), and a stream cut after window t gives output t of the full stream
     (53 of 53). The review is among the team's internal records and can be provided.
2. **Nothing crosses the session boundary.**
   - `StreamModel.reset_state` (line 3109) rebuilds all state of a stream: the running means of the feature views, the
     router's evidence, the output balance, the in-session heads (new objects, lines 3113 to 3152), the recogniser's sums
     (line 3162), and the state of every branch through its own `reset_state`: teacher (line 3164, `PopBranch.reset_state`
     at 1610), night branch (line 3166, `NightBranch.reset_state` at 1823), REVE, FBCNet, InceptionMI and the
     person-conditioned networks (lines 3168 to 3178).
   - The fitted constants are never written during inference. The networks are in evaluation mode and run under
     `torch.inference_mode()`.
   - The harness makes a deep copy of the model per stream and calls `reset_state()`. The package does not rely on the
     copy. In the same review, a stream alone and the same stream after another one on the same object with
     `reset_state()` in between gave bit-identical outputs (6 of 6, including an adversarial and a 600-window first
     stream), and the controls without the reset differed, as they must. The isolation check of `chain-v34b.md` (several
     streams in one call) passes on the shipped ZIP.
3. **Predictions from the EEG only.**
   - `predict(X)` receives the window and nothing else. `meta` is read once, in `load_model` (line 3677) and
     `StreamModel.__init__` (lines 2846 to 2884): channel names, sampling rate, sizes, device and the directory of the
     submission.
   - No label, run number, task name, cue onset, interface, session id or subject id is read at inference.
   - Two quantities are derived from the stream itself: the number of windows the model has been given so far in this
     stream (the product schedule), and groups of windows with a similar recording state, inferred from the EEG (class
     balance of the in-session learner and of the night branch).
   - The package recognises released participants from their EEG (router, deep person classifier, open-set recogniser).
     It uses this to weight parts fitted to that person. The fitted parts for this were trained on person, session and run
     labels of the released data; at inference they are fixed functions of the EEG.
4. **No external data and no network access at inference.** The ZIP holds every weight except the REVE base weights, which
   the worker provides (section 6). External corpora were used in training only, for the teacher
   ([`METHOD_DESCRIPTION.md`](METHOD_DESCRIPTION.md)).
5. **Run time.** The sealed run took 2,012.68 s. The written limit, as we read it on the rules page and in the competition
   configuration on 14 November, is 3,600 s on one A100. The package's inference budget is switched off (`budget_off: true`
   in the configuration; `_Budget`, lines 379 to 410): no branch is ever dropped to save time, and a run that overran would fail
   rather than answer with a smaller model.

## 12. Licences

- **PROTEUS** (NEMAR nm000290 v1.0.0, DOI 10.82901/nemar.nm000290) is CC-BY-4.0. The window file in the archive (and in the
  release `track2-data-windows`) is an extraction of it and carries the attribution
  (`data/track2/official/PROTEUS_ATTRIBUTION.txt`).
- **REVE-derived weights** (`reve_lora.pt` and the REVE-LoRA networks inside `pcond.pt`) are under the REVE Responsible Use
  License v1.0. `REVE_LICENSE.txt` and `REVE_NOTICE.txt` are in the ZIP and in [`track2/licenses/`](track2/licenses/).
- **External corpora** and their licences are listed in [`METHOD_DESCRIPTION.md`](METHOD_DESCRIPTION.md). We do not
  redistribute them; the pipeline downloads them from their publishers.
- **Our own code and weights** are provided to the audit committee for the audit. No open licence is declared for them.
- Details: [`NOTICE.md`](NOTICE.md).
