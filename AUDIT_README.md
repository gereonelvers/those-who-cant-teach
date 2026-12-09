# PNPL, Track 2 (PROTEUS BCI decoding): audit export of sealed submission 1060839

> This was the repository's front page during the reproducibility audit, when the repository was private and named
> `eeg-challenge-2026-track2-audit`. It is kept unchanged below as the guide to the files. GitHub redirects the old name,
> so the links and commands in the audit documents still work. The archive the committee received is the release
> [`audit-bundle`](https://github.com/gereonelvers/those-who-cant-teach/releases/tag/audit-bundle). The Git history
> was reduced to one commit on publication, so commit hashes of this repository that the audit documents mention are
> no longer in it.

EEG Foundation Challenge 2026, Track 02, [Codabench competition 17982](https://www.codabench.org/competitions/17982/).
This repository holds what the reproducibility audit needs for team PNPL's sealed submission **1060839** (package
`pnpl-proteus-gated-v34b`, score 0.860): the training pipeline, the inference code, the exact configuration, and the
documents. It is an export from the team's private development repository and contains nothing else from it.

**Start with [`AUDIT.md`](AUDIT.md).**

| Document | For |
|---|---|
| [`AUDIT.md`](AUDIT.md) | the submission, its exact configuration, the two routes to retrain it (A: one Linux machine with one 24 GB NVIDIA GPU, Docker, no cloud account; B: the original pipeline on Modal), time and cost, how to evaluate, what reproduces, rule compliance |
| [`METHOD_DESCRIPTION.md`](METHOD_DESCRIPTION.md) ([PDF](METHOD_DESCRIPTION.pdf)) | the method in four pages: model, external datasets, pretrained models, compute |
| [`docs/track2/METHOD.md`](docs/track2/METHOD.md) | the team's full method record, with the evidence for every part |
| [`docs/track2/SUBMISSION.md`](docs/track2/SUBMISSION.md) | task contract, build path and set-up in more detail |
| [`docs/track2/audit/LOCAL_REPRODUCTION.md`](docs/track2/audit/LOCAL_REPRODUCTION.md) | the full guide to route A and the record of its verification |
| [`REHEARSAL_RESULTS.md`](REHEARSAL_RESULTS.md) | our rehearsals of both routes from the audit archive: commands, results, what needed a hand |
| [`REHEARSAL.md`](REHEARSAL.md) | commands and pass criteria for a rehearsal of route B, and the checks run when the export was first made |
| [`NOTICE.md`](NOTICE.md) | licences and attributions |

## Layout

| Path | Content |
|---|---|
| `track2/reproduce.py` | the pipeline: stages `data`, `corpus`, `deep`, `v15`, `pop`, `runid`, `night`, `package`, `compare` |
| `track2/proteus_submission.py` | all inference code; copied verbatim into the ZIP as `submission.py` |
| `track2/proteus_package.py` | classical fit, recogniser, window-mean model, model card, ZIP |
| `track2/*.py` (184 modules) | stage launchers (Modal apps), training code, exports, and the reference implementations the unit tests compare the inference code with |
| `scripts/reproduce_local.sh`, `docker/Dockerfile.track2-audit`, `track2/local_backend/` | route A: the one command, the image, and the stand-in for the Modal client that runs the unchanged launchers on one machine |
| `track2/licenses/` | REVE licence and notice, as shipped in the ZIP |
| `config/` | configuration, member list and model card of the shipped ZIP; the training configuration |
| `tools/` | `zip_manifest.py`, `dump_training_config.py`, `run_inference.py`; `export_from_source.py` regenerates this export from a source commit; `make_archive.py` builds the one-file audit archive; `rehearsal/` holds the scripts of the team's own rehearsals |
| `scripts/bootstrap.sh` | the three Python environments and the organizers' harness at pinned commits |
| `requirements-lock.txt`, `requirements-official2-lock.txt` | pinned versions of the pipeline and of the organizers' extraction stack |
| `tests/` | unit tests of the shipped code |
| `artifacts/track2/` | sha256 of the shipped ZIPs; the shipped `night.pt` (the night stage compares its rebuild with it) |
| `reports/track2/` | the records `AUDIT.md` cites: checks of the shipped ZIP, the two from-scratch rehearsals on Modal, the checks of the single-GPU rebuilds (`local-rebuild-checks.json`, `local-rebuild-v15pe.json`), the checks of the rehearsal from the archive (`rehearsal-archive-route-b.json`), the ledger entry |

## Releases

| Tag | Asset | sha256 |
|---|---|---|
| [`track2-v34b`](https://github.com/gereonelvers/eeg-challenge-2026-track2-audit/releases/tag/track2-v34b) | `pnpl-proteus-gated-v34b.zip` (556,969,243 bytes): the uploaded submission | `71ea0de5a617d094306cafb42d90b9a577e63c1772de085891f31b0b67797d0d` |
| [`track2-data-windows`](https://github.com/gereonelvers/eeg-challenge-2026-track2-audit/releases/tag/track2-data-windows) | `proteus_windows_uv.npz` (210,226,322 bytes): the extracted PROTEUS windows every shipped model was trained on (CC-BY-4.0, attribution in the release notes) | `6030e45a05f6f67a64b962756d6d04beef8afa6eb1c8ae8a60fdb3c5a6eaed5e` |
| [`audit-bundle`](https://github.com/gereonelvers/eeg-challenge-2026-track2-audit/releases/tag/audit-bundle) | `pnpl-track2-audit-1060839.zip`: **the one-file audit archive**: this repository, the two assets above at the paths where the pipeline reads them, and a `README.txt` (built by `tools/make_archive.py`) | in the release notes and the `.sha256` asset |

**The archive is self-sufficient.** Unpacked, it runs both routes without Git, without a token and without these
releases: stage `data` takes the window file and stage `compare` the shipped ZIP from the unpacked folder after checking
their sha256. In a clone, the pipeline downloads the first two assets itself. `PNPL_RELEASE_REPO=<owner>/<repo>` points it at another repository with the
same tags and assets.

## Where the files come from

Source: the team's private repository `gereonelvers/eeg-foundation-challenge-2026`, branch `main`, commit
**`5f79247985eeb501329cb8d6aeca44b8dc93bc45`** (26 November 2026). Every file set below was taken from that one commit.
It differs from commit `fb75542` (25 November), from which the first builds of the audit archive were made, by one added
line in `track2/reproduce.py` (`REHEARSAL_RESULTS.md`, section 1). The
export was first made from commit `558ec73` (24 November); between the two commits the source gained the files of route A
and nothing else of the pipeline changed except the guarded switch `--backend local` in `track2/reproduce.py` and four
lines of `scripts/bootstrap.sh`.
[`EXPORT_MANIFEST.json`](EXPORT_MANIFEST.json) lists every file with its sha256, its source path and whether it was changed.

| File set | Source at commit `5f79247` | Changed for the export |
|---|---|---|
| `track2/*.py`, 184 of the source's 1,189 modules, and `track2/__init__.py` | `track2/` | 11 files, listed below |
| Route A: `scripts/reproduce_local.sh`, `docker/`, `.dockerignore`, `track2/local_backend/`, `tests/test_track2_local_backend.py`, `docs/track2/audit/LOCAL_REPRODUCTION.md`, `docs/track2/audit/LOCAL_BACKEND_FILES.txt`, `reports/track2/local-rebuild-*.json`, `scripts/track2_local_rental.py` (the file list is `LOCAL_BACKEND_FILES.txt`, passed as `--extra-list`) | the same paths | 3 files, listed below |
| `track2/night_port_cfg.json`, `track2/proteus_windows_fingerprint.json`, `track2/licenses/*` | `track2/` | no |
| `tests/test_track2_*.py`, 18 of the source's 24 files | `tests/` | 2 files, listed below |
| `scripts/bootstrap.sh` | `scripts/` | no |
| `scripts/track2_publish_windows.sh` | `scripts/` | the repository name |
| `requirements-lock.txt`, `requirements-official2-lock.txt` | repository root | no |
| `artifacts/track2/night-v34-all.pt`, `artifacts/track2/pnpl-proteus-gated-v34{b,c,t4}.sha256` | `artifacts/track2/` | no |
| `reports/track2/chain-v34b.md`, `chain-v34-rebuild.md`, `chain-v34-rebuild.json`, `chain-v34-rebuild2.json` | `reports/track2/` | no |
| `reports/track2/submission-1060839.json` | one entry of `reports/track2/codabench-submissions.json` | its free-text note is left out; the artifact and code fields point into this repository |
| `docs/track2/METHOD.md` | `docs/track2/METHOD.md` | export note and a correction at the top; one sentence removed; a first name replaced |
| `docs/track2/SUBMISSION.md` | `docs/track2/SUBMISSION.md` | shortened and adapted to this repository and to the archive |
| `config/gated-v34b.config.json`, `.members.json`, `.model_card.json` | read from the shipped ZIP (sha256 `71ea0de5…7d0d`) with `tools/zip_manifest.py` | generated |
| `config/gated-v34b.training.json` | printed from `track2/reproduce.py` with `tools/dump_training_config.py` | generated |
| `AUDIT.md`, `METHOD_DESCRIPTION.md` / `.pdf`, `REHEARSAL.md`, `README.md`, `NOTICE.md`, `tools/`, `pyproject.toml`, `.gitignore`, `reports/track2/deep-modal-ledger.json` (an empty list) | written for the export | new |

**The inference code is the uploaded one.** `track2/proteus_submission.py` has sha256
`d591695daf9821e2e9d0913e35d6163ac8de5e6fee9b6b6dda20d3283e6b741d`, the same as `submission.py` inside the uploaded ZIP and
as the file at the source commit `917ccc0cdede28491ca5b633384b8c5885608c5e`, which the ZIP's model card names.

**Regenerating the export.** `python3 tools/export_from_source.py --source <clone of the source repository> --commit <commit>`
rewrites every source-derived file from that commit, applies the differences listed below, rewrites
`EXPORT_MANIFEST.json` and scans the result for personal paths, tokens and mentions of other participants. Run as
`python3 tools/export_from_source.py --source <clone> --commit 5f79247 --extra-list docs/track2/audit/LOCAL_BACKEND_FILES.txt`
it reproduces the source-derived files of this repository byte for byte. `--extra-list <file of source paths>` pulls in
the files of route A, which were added to the source after the first export; their imports are followed like the others.

**How the modules were chosen.** Starting from `track2/reproduce.py`, `track2/proteus_package.py` and
`track2/proteus_submission.py`, every module that is imported (also inside functions, which is where the Modal jobs import
their training code) or named in a launch command or a file path was taken, and so on from each of those: 140 modules (131 before route A; its launcher list adds the stress test and the
check jobs it reuses). The
unit tests compare the inference code with the reference implementations it was ported from; those and their imports add
44 modules. When in doubt a file was included, so the set also holds code of stages that `gated-v34b` does not run. After
`bootstrap.sh`, every one of the 184 modules imports in the unpacked archive (IMPORTNOTE).

**Differences from the source commit, all of them:**

1. `track2/reproduce.py`
   - `RELEASE_REPO` names this repository, and the environment variable `PNPL_RELEASE_REPO` overrides it.
   - One clause is removed from a sentence of the model-card text of another package (`gated-v34t4`). It is not in the
     card of `gated-v34b`.
2. Ten modules held the path of the development checkout on the team lead's laptop as a constant: `cloud_replay.py`,
   `cloud_replay_modal.py`, `insession_lib.py`, `insession_r11_lib.py`, `insession_r13_metric.py`,
   `insession_r15_feats.py`, `insession_r6_bed.py`, `pop_t2_modal.py`, `retbed_lib.py`, `runtype_modal.py`. The constant
   is now `/tmp/pnpl-track2/eeg-foundation-challenge` in all ten. The code uses it as a fixed name that it creates itself
   (in Modal containers, for the team's replay studies). No stage of the command reads a file from it.
3. `tests/test_track2_night.py`: one helper reads two earlier versions of the inference file from the source repository's
   Git history. In this repository that history does not exist, and the two test cases now skip, as the tests in
   `test_track2_k3p.py` and `test_track2_v32.py` already did.
   `tests/test_track2_reproduce_r86.py`: one test compares the window file with its committed fingerprint and expected a
   difference of exactly 0. That holds only on the machine that wrote the fingerprint: the float64 sums of the same bytes
   differ in their last bits with the CPU (1.07e-17 on Linux x86-64, against a tolerance of 1e-6). In the source the test
   skips unless the window file is present; the archive ships the file, so the test now accepts anything below 1e-12.
4. `scripts/track2_publish_windows.sh`: the repository name. The script is the one that published the release
   `track2-data-windows`; a unit test reads it.
5. Route A, for the archive:
   - `scripts/reproduce_local.sh` and `docker/Dockerfile.track2-audit` do not rely on the executable bit of
     `track2/local_backend/bin/modal` (one added line and one added word), because an unpacker may drop file modes.
   - `docs/track2/audit/LOCAL_REPRODUCTION.md` has an export note at the top: in the archive the window file and the
     shipped ZIP are in place and no token is needed.
   - Route A's downloads of the two release files use the same code as route B's (`RELEASE_REPO`, item 1), so they point
     at this repository's releases and are not made at all when the files are in place.
6. The documents and the ledger entry, as in the table above.

**What is not here.** The other tracks; the team's research code that the pipeline and the tests do not use (about 1,000
modules); the internal reports and notes, except the four files `AUDIT.md` cites; the committed weight files of earlier
packages. Because those weight files are absent, `reproduce package --inplace` and `reproduce package --prefix ""` cannot
run here; the from-scratch command does not need them. Six test files of the source are not exported: five test code of
earlier tasks that is not part of this pipeline, and one tests a second implementation that was not shipped.

## Checks

The checks of the archive (unpack in a clean machine without Git credentials: `bootstrap.sh`, `--help`, imports, unit tests,
stage `data` offline) and the rehearsals of both routes from the archive are recorded in
[`REHEARSAL_RESULTS.md`](REHEARSAL_RESULTS.md). The checks run when the export was first made (24 November, from a clone)
are in [`REHEARSAL.md`](REHEARSAL.md), section 4.
