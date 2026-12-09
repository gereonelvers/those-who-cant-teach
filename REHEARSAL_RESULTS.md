# Rehearsals of both routes from the audit archive (25 and 26 November 2026)

What the team ran itself, playing the auditor: the archive `pnpl-track2-audit-1060839.zip` unpacked on machines that hold
nothing else of the team, no Git checkout and no GitHub token, and then the commands of [`AUDIT.md`](AUDIT.md), section 4.
This file records the commands, the results, and everything that needed a hand.

**Status of this file: final, written on 26 November 2026 at 14:00 UTC, in the team's audit repository. Everything below is complete. Archive version 3 was built at 05:30 UTC the same day and holds this file as it stood then, with the second route A run (section 4.2) marked as in progress; that run has since ended with exit 0.**

## 1. What was rehearsed, and from which version of the archive

The archive was built three times. The version you hold is **version 3**. It differs from version 2, which most of the
rehearsals below ran from, **in one line of the pipeline** and otherwise in documents only.

| Version | Export commit | Built (UTC) | sha256 | Runs made from it |
|---|---|---|---|---|
| first builds | `721f7a9`, `3a70cc6` | 25 Nov, 16:29 and 16:45 | `6a3b6b4d…8f0f`, `568673f5…0a9e` | route B (section 3) from `721f7a9`; the first route A run, pre-empted (section 4) from `3a70cc6` |
| 1 | `3d28e6b` | 25 Nov, 17:02 | `3b4ab261…92bd` | none |
| 2 | `3c384a5` | 25 Nov, 20:20 | `a291a086…6f26` | the second route A run, complete (section 4.2); the plumbing runs p1 and p2 (section 5) |
| **3** | `2003534` | 26 Nov, 05:30 | `e2734997…34af` | the checks of section 2 marked "version 3"; the resume test of section 5 |

- From the first builds to version 2, **no file of the pipeline changed**: `track2/`, `scripts/`, `docker/`, the lock files and
  `config/` are byte-identical (`git diff 721f7a9 3c384a5 -- track2 scripts docker requirements-lock.txt requirements-official2-lock.txt config .dockerignore`
  is empty). What changed: the documents, `tools/`, reports under `reports/track2/`, and one unit test (section 2).
- From version 2 to version 3 the pipeline differs by **one added line** (`git diff 3c384a5 HEAD -- track2 scripts docker tests requirements-lock.txt requirements-official2-lock.txt config .dockerignore`):

  ```diff
  --- a/track2/reproduce.py
  +++ b/track2/reproduce.py
  @@ def fetch_run(name, cfg, seeds, folds, gpu):
       if len(folds) == 1 and (d / f"{keys[0]}.pt").exists():
  +        DEEP.mkdir(parents=True, exist_ok=True)      # a run repeated after an interruption before any job had written here
           shutil.copy(d / f"{keys[0]}.pt", DEEP / f"{name}.pt")
  ```

  The line creates the folder `artifacts/track2/deep-pilot` before stage `deep` copies into it a network that it found
  finished from an earlier, interrupted run. In a run that is not interrupted this code is not reached; why it was added
  is in section 5. The other changes of version 3 are documents: `AUDIT.md` (section 4C), `README.md`, this file, and
  the manifest.
- Source of the code: commit `5f79247` of the team's source repository, which is `fb75542` (the source of versions 1 and 2)
  plus that line.
- In none of the machines: a Git checkout, a GitHub token, any file of the team other than the archive (and, for the
  plumbing runs, outputs of the route B rehearsal, as section 5 says).

## 2. Cheap checks of the unpacked archive

Machine: a rented Linux container (Debian, 8 cores, 32 GB) with `git`, `curl`, `unzip` and uv 0.13.8; no GitHub token in its
environment; the archive unpacked with `unzip`. This is the machine that also drove the rehearsal of route B.

| # | Check | Result |
|---|---|---|
| 1 | `unzip pnpl-track2-audit-1060839.zip` | 279 entries; `scripts/reproduce_local.sh` and `track2/local_backend/bin/modal` executable; the folder is not a Git checkout (`git status`: "not a git repository") |
| 2 | `bash scripts/bootstrap.sh` | exit 0 in 46 s: `.venv`, `.venv-official2`, `.venv-modal`, `vendor/competition`, `vendor/competition-main` |
| 3 | `.venv/bin/python -m track2.reproduce --help` | exit 0; lists `--backend {modal,local}` |
| 4 | Every module of `track2/` imported (185 files with `__init__.py`) | 161 import with `.venv/bin/python`; 21 are Modal launchers and import with `.venv-modal/bin/python`; 3 (`proteus_submission`, `known4_submission`, `final_submission`) import the organizers' harness and import with `PYTHONPATH=vendor/competition`, as the tests and the pipeline run them. None fails |
| 5 | The eleven launchers of the two routes imported with the Modal client (`modal_pretrain_data`, `modal_pretrain`, `modal_deep`, `pop_known_modal`, `pop_known_permea`, `runtype_modal`, `pop_modal`, `runid_modal`, `v34_night_modal`, `modal_compare`, `modal_stress_test`) | all import and define their app |
| 6 | Unit tests, `.venv/bin/python -m pytest tests/<file> -q` for each of the 18 files, with the window file of the archive in place | **385 passed, 51 skipped, 0 failed** (18 files; with the corrected test below). The skipped tests need the team's recorded streams and caches or the source repository's Git history |
| 7 | `tools/dump_training_config.py` against the committed `config/gated-v34b.training.json` | identical (sha256 `29764ffb…4fcf`) |
| 8 | Stage `data` with `--data-from-release`, no token, no `gh` | no download from our repository: `[data] using the existing …/data/track2/official/proteus_windows_uv.npz: sha256 6030e45a…ed5e equals the pinned value`; the PROTEUS release (587 files) and the REVE snapshots were downloaded from their public servers and verified |
| 9 | Route A's preflight and help in a GPU container without the Modal client | `bash scripts/reproduce_local.sh --help`: exit 0. Preflight of the real run: `GPU: NVIDIA A10G, 23028 MiB`; `import modal is the stand-in …/track2/local_backend/shim/modal/__init__.py (0+pnpl.local); no Modal SDK, no Modal credentials`; stage `data` used the window file of the archive. The archive was unpacked there with Python's `zipfile`, which drops the executable bits; the script ran all the same |
| 10 | **Version 3**, fresh unpack in a GPU container without the Modal client, no credentials | the build of export commit `a1d6334`, whose pipeline files are those of version 3 (the image was built from its Dockerfile and build context by the rental's builder): both large files pass their sha256; `reproduce --help` and `reproduce_local.sh --help` exit 0; all 185 files of `track2/` import (165 with `.venv`, the other 20 with the stand-in in the place of `modal`); unit tests **385 passed, 51 skipped, 0 failed**; the resume test of stage `deep` passes (section 5) |

**Fixed because of these checks.** One unit test, `test_committed_fingerprint_is_the_pinned_file`, failed in the archive
as first built. It compares the window file with a committed fingerprint and expected a difference of exactly 0, which
holds only on the machine that wrote the fingerprint (measured here: 1.07e-17, against a tolerance of 1e-6). In the team's
repository the test skips, because the window file is not there. The export's copy of the test now accepts anything below
1e-12 (`README.md`, "Differences from the source commit", item 3). Nothing in the pipeline was involved.

## 3. Route B: the original pipeline on Modal, from the unpacked archive

**Result: the one command ran through in one invocation with exit 0, nothing done by hand, and the rebuilt package makes
the same decision as the submitted one on all 2,655 released windows in both delivery orders.**

Machine: the container of section 2 as the auditor's machine (no local GPU, no GitHub token). Modal environment
`pnpl-track2-exp2`, created empty for this run (`modal volume list` and `modal app list` printed `[]` before the start).
Prefix `audit12-`, never used before. Login with `.venv-modal/bin/modal token set`, as documented. 25 November 2026:

```bash
unzip pnpl-track2-audit-1060839.zip && cd pnpl-track2-audit-1060839
bash scripts/bootstrap.sh                                                  # exit 0, 46 s
.venv-modal/bin/modal token set --token-id <id> --token-secret <secret>
export MODAL_ENVIRONMENT=pnpl-track2-exp2
.venv/bin/python -m track2.reproduce all --prefix audit12- --only pnpl-proteus-gated-v34b --gpu --data-from-release
```

Started 16:35:19 UTC, ended 19:28:00 UTC with **exit 0**: 2 h 53 min in all, 2 h 43 min to the ZIP.

| Stage | UTC | Wall time | Billed (USD) | Notes |
|---|---|---|---|---|
| `data` | 16:35 to 16:37 | 1.4 min | | PROTEUS release 587 of 587 files verified; REVE snapshots; **window file taken from the archive** (`sha256 6030e45a…ed5e equals the pinned value`), nothing downloaded from our repository |
| `corpus` | 16:37 to 16:47 | 10.5 min | 2.40 | 402 people, 90,419 windows, as shipped |
| `deep` | 16:47 to 17:47 | 60 min | 2.36 | 5 jobs on `A10G`, exports on the local CPU |
| `v15` | 17:47 to 18:38 | 51 min | 9.71 | 24 jobs on `A10G`, export and check on the local CPU |
| `pop` | 18:38 to 19:02 | 24 min | 1.94 | 4 jobs, read-out refit |
| `runid` | 19:02 to 19:06 | 4.3 min | 0.13 | corpus folder `pnpl-track2-pretrain:/audit12-corpus` found without a hand step |
| `night` | 19:06 to 19:15 | 9 min | 0.86 | seeds 0, 1 and 3 first ran on "NVIDIA A10G" cards and were trained again by the stage; all four then on "NVIDIA A10" |
| `package` | 19:15 to 19:18 | 3 min | | |
| **to the ZIP** | | **2 h 43 min** | **17.40** | |
| `compare --gpu` | 19:18 to 19:28 | 9.6 min | 0.48 | **shipped ZIP taken from the archive** (`shipped ZIP from artifacts/track2/release/… (sha256 71ea0de5... as committed)`) |
| **all** | | **2 h 53 min** | **17.88** | Modal's billing report for the apps of the environment, as of 20:20 UTC |

The auditor's machine itself (8 cores, 32 GB, held for the whole run) is not in the table; ours was a rented container.

**Checks of the rebuilt ZIP** `artifacts/track2/repro/audit12-pnpl-proteus-gated-v34b.zip` (556,978,871 bytes, sha256
`7f26e9fad3f0ba8a0581186616516b8565684375d432aa43864e3f55bde5fee5`) against the submitted ZIP (`71ea0de5…7d0d`):

| Check | Result |
|---|---|
| Stage `compare` (in the run; 2,655 released windows, recording order, A10G) | `agreement` 1.0; probability change mean 3.0e-4, largest 7.6e-3 |
| **Decisions, recording order** (one A100 container: shipped, rebuilt, shipped again) | **0 of 2,655 differ**; probability change mean 3.0e-4, largest 7.2e-3 |
| **Decisions under the fixed permutation of every session** (same container) | **0 of 2,655 differ**; probability change mean 4.0e-4, largest 8.4e-3 |
| The shipped ZIP twice in that container | identical in both orders (0 differ, change 0) |
| **Stress test, 27 contract variations** (`track2/stress_test.py`, A100) | **27 of 27 pass**; smallest agreement 0.938 |
| `night.pt` | **byte-identical** to the shipped file (sha256 `3189dab2…94fd`, 61 of 61 tensors; `check.json`: no record differs) |
| Members of the ZIP | 11; `submission.py`, the two licence files and `night.pt` byte-identical; the others retrained |
| `weights.npz` | 11 of 141 arrays bit-identical (all 8 of the run-identity encoder; one each of the recogniser, the window-mean model and ShallowNet) |
| Network files, tensors bit-identical | `fbcnet.pt` 73 of 137, `reve_lora.pt` 548 of 1,094, `pcond.pt` 1,711 of 4,239, `pop.pt` 7 of 19, `inceptionmi.pt` 1 of 733 |
| Configuration (`tools/zip_manifest.py … --against config/gated-v34b`) | 12 of 166 entries differ: 9 provenance entries (`*_source`, `rid_train.run`, `fit.night_source`) and 3 fitted values in their last digits (`fit.rec_R`, `fit.router_prior_mass`, `router_bias`) |
| Modal environment after the run | no running app |

Numbers: [`reports/track2/rehearsal-archive-route-b.json`](reports/track2/rehearsal-archive-route-b.json). The three checks
in the A100 container are the check jobs of the earlier rehearsals (`track2/audit10_chk_modal.py`), launched from the
unpacked archive with [`tools/rehearsal/exp2_chk_modal.py`](tools/rehearsal/exp2_chk_modal.py); they cost USD 2.56.

Against the pass criteria of [`REHEARSAL.md`](REHEARSAL.md), section 3: checks 1 to 8 pass. Check 2 (one invocation, exit 0)
passes for the first time: the two rehearsals of 21 November had stopped at stage `compare`.

## 4. Route A: one machine with one 24 GB GPU, from the unpacked archive

### 4.1 First run (25 November, 16:56 UTC): not a complete run

**The rented GPU container was pre-empted by its provider at about 03:30 UTC on 26 November, 10.6 hours
after the start and before the run had ended. This is a property of the rental, not of the pipeline: no stage failed.**
The route's complete, checked rebuilds remain the two earlier runs of the same code on the same card type (runs A and B of
[`docs/track2/audit/LOCAL_REPRODUCTION.md`](docs/track2/audit/LOCAL_REPRODUCTION.md): 0 of 2,655 decisions differ from the
submitted package in both orders, stress test 27 of 27). They were made from the source repository's tree, not from the
archive; the training code is the same (the export's differences from the source are listed in `README.md`).

Machine: a rented GPU container (one NVIDIA A10G with 23 GB, 8 CPU cores and 32 GB reserved) started from the image that
the rental's builder made from the archive's own `docker/Dockerfile.track2-audit` and build context (the two lock files and
`track2/`). The image holds no Modal client. The container held no Modal credentials and no GitHub token, and the script's
own check confirmed it at the start. The rental was a Modal sandbox, used as a plain GPU machine, as in the verification
runs of `LOCAL_REPRODUCTION.md`. The archive was copied into the container and unpacked there. Started 25 November 2026,
16:56 UTC, in the unpacked folder:

```bash
bash scripts/reproduce_local.sh --prefix audit-local- --stress
```

This is the command of `AUDIT.md`, section 4A, as it runs inside `docker run … pnpl-track2-audit`.

| Stage | UTC | Wall time | Exit | Notes |
|---|---|---|---|---|
| preflight, environments | 16:56 | 3 s | | `GPU: NVIDIA A10G, 23028 MiB`; the stand-in check passed; the environments were in the image |
| `data` | 16:56 to 16:58 | 78 s | 0 | PROTEUS release verified; **window file taken from the archive**, no token |
| `corpus` | 16:58 to 18:12 | 74.5 min | 0 | 402 people, 90,419 windows, as shipped |
| `deep` | 18:12 to 19:28 | 75.6 min | 0 | 5 jobs on the card |
| `v15` | from 19:28 | | not recorded | 24 jobs, one after the other; running when we last read the stage record (20:20 UTC). About 6.3 hours in the earlier runs |
| `pop`, `runid`, `night`, `package`, `compare`, `--stress` | | | not recorded | |

**What is and is not known.**

- Recorded: `data`, `corpus` and `deep` ended with exit 0, with the times of the earlier verified runs (corpus 73 to 77 min,
  deep 75 min). The offline paths of the archive worked in the Modal-free container: no token, no release download.
- Not recorded: anything after 20:20 UTC. The work folder was on the container's own disk, and our wrapper copied results
  to permanent storage only at the end of the run. When the container was pre-empted (the provider's log:
  "Container terminated due to preemption"; exit status 137), the stage record, the logs and the trained networks were lost
  with it. By the timing of the earlier runs the run would have been in `pop` or `night` at that moment; we cannot show it.
- No rebuilt ZIP exists from this run, so there is no decision check and no stress test for it.
- Cause: our rental. A rented GPU container of this kind can be taken back by the provider at any time; the two earlier
  runs (12.0 and 12.5 hours) were not interrupted, this one was. On a machine of your own this cannot happen, and after an
  interruption of any kind the same command continues from the finished stages (`AUDIT.md`, section 4A), provided the
  folder is still there. The fault of our wrapper was to keep the folder where a pre-emption destroys it.

### 4.2 Second run (26 November, 03:40 to 13:48 UTC): complete, exit 0

**Result: the one command of route A ran from the unpacked archive to the end, in one container, uninterrupted, with exit 0
and nothing done by hand. The rebuilt package makes the same decision as the submitted one on all 2,655 released windows
(recording order), passes the stress test 27 of 27, and its `night.pt` is byte-identical to the shipped file.**

Started from a fresh unpack of the archive (version 2; version 3 differs by the one line of section 1, which an
uninterrupted run does not reach) in a new rented GPU container: one "NVIDIA A10" with 23 GB, the card model of the shipped
night encoders; 8 CPU cores and 32 GB reserved; image built from the archive's `docker/Dockerfile.track2-audit`; no Modal
client, no Modal credentials, no GitHub token.

```bash
bash scripts/reproduce_local.sh --prefix audit-local- --stress
```

Our wrapper copied everything the run had written to permanent storage after every finished job and stage (73 copies), so
that a lost container could have been replaced. It was not needed: the container was not taken back, and the wrapper did
not touch the run.

| Stage | UTC | Wall time | Exit | Notes |
|---|---|---|---|---|
| `data` | 03:40 to 03:41 | 80 s | 0 | window file taken from the archive (sha256 `6030e45a…ed5e`), no token |
| `corpus` | 03:41 to 04:21 | 39 min | 0 | 402 people, 90,419 windows; the one expected ERROR line for Shin 2018, person 17 |
| `deep` | 04:21 to 05:36 | 75 min | 0 | 5 jobs |
| `v15` | 05:36 to 11:37 | 362 min | 0 | 24 jobs, then export and check |
| `pop` | 11:37 to 13:02 | 84 min | 0 | 4 fits, read-out refit, export |
| `runid` | 13:02 to 13:05 | 2.6 min | 0 | |
| `night` | 13:05 to 13:18 | 14 min | 0 | four encoders on "NVIDIA A10" (189 to 191 s each); **`night.pt` sha256 `3189dab2…94fd`, byte-identical to the shipped file**, so the long comparison on the CPU was not needed |
| `package` | 13:18 to 13:23 | 4.9 min | 0 | |
| **to the ZIP** | | **9 h 43 min** | | 9.1 GPU-hours in the jobs |
| `compare --gpu` | 13:23 to 13:40 | 17 min | 0 | shipped ZIP taken from the archive |
| `--stress` | 13:40 to 13:48 | 7.8 min | 0 | |
| **all** | 03:40 to 13:48 | **10 h 8 min** | **0** | largest process 10 GB of memory |

Rebuilt ZIP `artifacts/track2/repro/audit-local-pnpl-proteus-gated-v34b.zip`: 556,992,114 bytes, sha256
`effe468e8d450e13e9dc9e1811c66039798bb0ac7c658375a05aa6d7ed3ccfa9`.

| Check | Result |
|---|---|
| Stage `compare` (2,655 released windows, recording order, on the local A10) | **`agreement` 1.0: 0 decisions differ**; probability change mean 3.1e-4, largest 6.4e-3 |
| Stress test, 27 contract variations (on the local A10) | **27 of 27 pass**; smallest agreement 0.938 |
| `night.pt` | byte-identical to the shipped file; `check.json`: no record differs |
| Function calls of the local backend | 459, of which 2 failed: the two attempts for Shin 2018, person 17 (expected, `AUDIT.md` 4C) |

Numbers: [`reports/track2/rehearsal-archive-route-a.json`](reports/track2/rehearsal-archive-route-a.json) (in the audit
  repository; added after archive version 3 was built).

- Not done for this ZIP: the comparison under the permuted delivery order and the tensor-by-tensor comparison of the other
  network files. They were made for the route B ZIP (section 3) and for the earlier route A runs (`LOCAL_REPRODUCTION.md`).
- The run was faster than the earlier ones on A10G cards (12.0 and 12.5 hours): the corpus downloads took 39 instead of 75
  minutes, and on an "NVIDIA A10" card the night stage ends after its trainings.
- The rental cost about USD 19 for this run (10.3 hours at about USD 1.85 per hour).

## 5. Interruptions and the resume path

An auditor's run can be interrupted as our first route A run was. The documented answer is to repeat the same command
(`AUDIT.md`, section 4C). On 26 November we tested that path from the unpacked archive (version 2), and it found one fault,
which version 3 corrects.

**Plumbing runs p1 and p2: every stage of route A from the archive tree, in minutes instead of hours.** The pipeline has no
setting for a short training (no flag or variable for epochs, seeds or folds; the recipes are constants of the code). So
we used what an interrupted run leaves behind. Two rented GPU containers (NVIDIA A10, 23 GB; no Modal client, no
credentials), each with a fresh unpack of the archive. Before the start we copied training outputs of the route B
rehearsal of section 3 (prefix `audit12-`) into the folder where the local backend keeps its volumes
(`.cache/track2/local-backend/volumes/`), and nothing else. Then the one command, with that prefix:

```bash
bash scripts/reproduce_local.sh --prefix audit12- --stress                                                         # p1
bash scripts/reproduce_local.sh --prefix audit12- --stages "data corpus deep personal pdeep pcond v15 pop runid night package"   # p2
```

A stage then fetches what it finds finished and trains what is missing. This is the state of a run that was interrupted
and is repeated, with the local folders gone.

| | p1 | p2 |
|---|---|---|
| Copied in beforehand | corpus, `deep`, all 24 `v15` networks, all four teacher fits, run-identity encoder | as p1, **without** one FBCNet and one REVE job of `v15`, one teacher fit and the run-identity encoder |
| `data` | exit 0 (73 s) | exit 0 (75 s) |
| `corpus` | exit 0 (172 s): all 402 people found finished, aligned again, 90,419 windows | exit 0 (166 s), the same |
| `deep` | **stopped, exit 1, after 1 s** (the fault below); after the folder was made by hand and the command repeated: exit 0 (55 s), five networks fetched, exported and verified | the same: exit 1, then exit 0 (56 s) |
| `v15` | exit 0 (11 min): 24 jobs found finished, export and check on the CPU | exit 0 (42 min): **two jobs trained here** (FBCNet 379 s, REVE 1,503 s), 22 found finished, export and check |
| `pop` | exit 0 (3 min): four fits found finished, read-out refit, export | exit 0 (24 min): **one fit trained here**, three found finished, read-out refit, export |
| `runid` | exit 0 (1 s): found finished | exit 0 (150 s): **trained here** |
| `night` | exit 0 (14 min): **four encoders trained here** on "NVIDIA A10"; the rebuilt `night.pt` is **byte-identical** to the shipped file (sha256 `3189dab2…94fd`) | exit 0 (14 min): the same four trainings; `night.pt` byte-identical again |
| `package` | exit 0 (5 min) | exit 0 (5 min); ZIP built |
| `compare --gpu` | exit 0 (17 min): `agreement` 1.0 on the 2,655 released windows, probability change mean 3.0e-4, largest 7.6e-3 | not run |
| `--stress` | exit 0 (8 min): 27 of 27 cases pass, smallest agreement 0.938 | not run |

- **What this shows:** from the archive tree, in a container without Modal, every stage of route A runs to exit 0, and
  every launcher trained at least one real job there: `deep` and `corpus` in the first route A run (section 4), `v15`,
  `pop` and `runid` in p2, `night` in p1 and p2; `package`, `compare` and the stress test ran on the local GPU.
- **What it does not show:** a full-size `v15` or `pop` stage from the archive, or a score. The ZIPs of p1 and p2 are
  mostly made of the networks of the route B rehearsal, so their agreement with the shipped package says nothing new.
- A side result: on an "NVIDIA A10" card, the model the shipped night encoders were trained on, route A returns `night.pt`
  bit for bit. The earlier route A runs were on "NVIDIA A10G" cards and could not show that.

**The fault, and the correction in version 3.** Stage `deep` asks first whether a job is already finished on the volume
(`fetch_run` in `track2/reproduce.py`) and copies its network to `artifacts/track2/deep-pilot/`. It did not create that
folder; in a run without interruption the launcher creates it when the first job ends. So the stage stopped with
`FileNotFoundError: … artifacts/track2/deep-pilot/audit12-final-shallow-ea.pt` whenever a job was finished on the volume
and the folder was not there yet. For an auditor that is a run on route B whose connection drops during the first jobs of
`deep` (they go on training on Modal) and which is then repeated. It is not reached in a run that is not interrupted: the
route B rehearsal and the first route A run passed `deep`. With version 2 the remedy is `mkdir -p artifacts/track2/deep-pilot`
and the same command again, which is what we did in p1 and p2. Version 3 creates the folder itself (the one line of
section 1).

**Resume test on version 3.** A fresh unpack of version 3 in a new GPU container (image built from version 3's own
Dockerfile and build context), the five `deep` outputs of the route B rehearsal copied into the volume folder, no folder
`artifacts/track2/deep-pilot`, then `bash scripts/reproduce_local.sh --prefix audit12- --stages "data deep"`: `data` exit 0
(38 s), `deep` exit 0 (58 s), all five networks fetched, exported and verified, nothing done by hand. The same state made
p1 and p2 stop on version 2.

**No other fault of this kind was found**: with outputs present on the volumes and all local folders absent, `corpus`,
`v15`, `pop`, `runid`, `night`, `package`, `compare` and the stress test went through.

**The message about Shin 2018, person 17.** Stage `corpus` prints
`ERROR ('shin2018wg', 17, False, '<prefix>corpus') FileNotFoundError(2, 'No such file or directory')` in every run, on both
routes (also in the route B rehearsal, at 16:44 UTC). It is the documented person whose archive at the publisher cannot be
read; the stage goes on, reports `shin2018wg: 25 subjects ok` and ends with exit 0 and 402 people, 90,419 windows
(`AUDIT.md`, sections 3 and 4C).

## 6. Steps done by hand

**Route B: none.** It ran from `unzip` to the compared ZIP with the documented commands only, in one invocation.

**Route A:** in the plumbing runs p1 and p2 (version 2), one step: `mkdir -p artifacts/track2/deep-pilot` and the same
command again, after stage `deep` had stopped on its resume path. Version 3 does not need it (section 5). Nothing else in
any stage.

Things about our own set-up, which an auditor does not meet:

- The image of route A has no `unzip`. We unpacked the archive in the container with Python's `zipfile`, which drops the
  executable bits; the script ran all the same. An auditor unpacks on the host and mounts the folder
  (`-v "$PWD":/work`).
- The Modal environment for route B was created with the team's existing Modal client before the run
  (`modal environment create`), which `AUDIT.md` shows as an optional step.
- The check in both delivery orders and the stress test of route B's ZIP are not part of the one command. We ran them
  afterwards from the same unpacked folder (section 3).
- For the plumbing runs, outputs of the route B rehearsal were copied into the local backend's volume folders before the
  start (section 5).

## 7. What these rehearsals do not show

- A complete run of either route from version 3 itself. The complete runs were made from version 2 and the first builds;
  version 3 differs by the one line of section 1, which was tested on its own (section 5).
- For the route A ZIP of section 4.2: the comparison under the permuted delivery order.
- A build of `docker/Dockerfile.track2-audit` with Docker itself, and the image's size under Docker. The image of the
  route A rehearsal was built from the archive's Dockerfile and build context by the builder of the GPU rental.
  Under that builder the image's environments take 62 GB (`du -sh /opt/pnpl`), because every environment holds its own copy of the torch and CUDA libraries. Counted by file name and size, the distinct files of its twelve environments come to about 10 GB; that is what the image holds if the builder keeps the hard links uv makes between environments. We have not measured it with Docker, so `AUDIT.md` asks for 100 GB of free disk.
- Route A without Docker on a machine that builds its environments itself, and more than one GPU job at once.
- The download of the two files from the repository's releases inside route A's container. From the archive no download
  is made.
- New people. Equal decisions on the released windows show that a rebuild is the same model, not how it scores on the
  sealed set.
