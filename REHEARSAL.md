# Rehearsal of the audit from this repository (route B, the original pipeline on Modal)

A rehearsal plays the auditor: a fresh clone of this repository on a machine that holds nothing else of the team, an empty
Modal environment, and the documented command. This file gives the exact commands, what to record, and what counts as a
pass. Section 4 records the checks that were run when the export was first made (24 November). **The rehearsals of both routes
from the audit archive (25 and 26 November) are recorded in [`REHEARSAL_RESULTS.md`](REHEARSAL_RESULTS.md).** The
verification of route A during its development is in
[`docs/track2/audit/LOCAL_REPRODUCTION.md`](docs/track2/audit/LOCAL_REPRODUCTION.md), "Verification".

From the audit archive the steps are the same with `unzip pnpl-track2-audit-1060839.zip && cd pnpl-track2-audit-1060839`
in place of the clone, and without any GitHub token: the window file and the shipped ZIP are in the unpacked folder.

## 1. Machine and accounts

- A Linux x86-64 machine with at least 8 GB of memory that may use about 6 GB in one process (the night views), 20 GB of
  free disk, `git`, `curl`, [uv](https://docs.astral.sh/uv/). The two earlier rehearsals used a Modal CPU container with 8
  cores and 32 GB.
- `PATH` without `.venv/bin` and without a `modal` of another version, so that the pipeline has to find its own tools.
- A Modal token, and a GitHub token with read access to this repository.
- **For the team's own rehearsal on its small shared machine:** that machine may not run the CPU parts. Drive the run from
  a Modal CPU container, as the rehearsals of 21 November did. The driver scripts are in the team's source repository, not
  in this export (`track2/audit10_modal.py`, `track2/audit10_ctl.py`, and the checks `track2/audit10_chk_modal.py`). Copy
  them under a new name, set the environment name to the one below and the clone URL to this repository.

## 2. Commands

Replace `audit11` by a name that has never been used in the Modal workspace.

```bash
# clone (the repository is private: the token is needed for the clone and for two release assets)
export GH_TOKEN=<token with read access>
git clone --depth 1 https://x-access-token:${GH_TOKEN}@github.com/gereonelvers/eeg-challenge-2026-track2-audit.git repo
cd repo && git rev-parse HEAD

# environments (expected: exit 0; .venv, .venv-official2, .venv-modal, vendor/competition, vendor/competition-main)
bash scripts/bootstrap.sh

# Modal: the documented login, and an EMPTY environment for everything the pipeline creates
.venv-modal/bin/modal token set --token-id <id> --token-secret <secret>
.venv-modal/bin/modal environment create pnpl-track2-audit11
export MODAL_ENVIRONMENT=pnpl-track2-audit11
.venv-modal/bin/modal volume list          # expected: no volumes

# unit tests (expected: no failure; tests that need the team's caches skip)
.venv/bin/python -m pytest tests -q

# the command of AUDIT.md, section 4B, in one invocation; keep the log with times
.venv/bin/python -m track2.reproduce all --prefix audit11- --only pnpl-proteus-gated-v34b --gpu --data-from-release 2>&1 \
  | while IFS= read -r l; do printf '%s %s\n' "$(date -u +%H:%M:%S)" "$l"; done | tee rebuild-audit11.log
echo "exit code: ${PIPESTATUS[0]}"

# what came out
sha256sum artifacts/track2/repro/audit11-pnpl-proteus-gated-v34b.zip data/track2/official/proteus_windows_uv.npz \
          artifacts/track2/night/audit11-v34/night-v34-all.pt
.venv/bin/python tools/zip_manifest.py artifacts/track2/repro/audit11-pnpl-proteus-gated-v34b.zip --against config/gated-v34b
cat artifacts/track2/night/audit11-v34/train.json     # card, torch version and seconds of every night seed
cat artifacts/track2/night/audit11-v34/check.json     # rebuilt night.pt against the shipped one
cat reports/track2/reproduce-compare.json             # rebuilt against shipped on the 2,655 released windows
git status --short                                    # expected: only files the pipeline writes under reports/track2/

# afterwards
.venv-modal/bin/modal app list                        # expected: no running app
.venv-modal/bin/modal environment delete pnpl-track2-audit11    # once nobody needs the rebuilt files
```

If the command stops before the end, note where and why, then run the same line again: finished outputs are reused. A
restart is a finding even if the second run succeeds.

## 3. What to record, and what counts as a pass

| # | Check | Pass | Reference (rehearsals of 21 November) |
|---|---|---|---|
| 1 | `bootstrap.sh` | exit 0 | exit 0 in 1.5 min |
| 2 | `reproduce all …` in **one** invocation, no step by hand | exit 0 | exit 1 at stage `compare` in both; the cause was fixed afterwards, and this is its first full test |
| 3 | Stage `data` with `--data-from-release` | the log says the window file was fetched from the release and its sha256 `6030e45a…ed5e` equals the pinned value | first full test of this path; run on its own on 24 November (section 4) |
| 4 | Stage `corpus` | 402 people, 90,419 windows; the stage checks the counts itself | as stated |
| 5 | Stage `runid` | no hand step; the log names `pnpl-track2-pretrain:/audit11-corpus` | 4 min |
| 6 | Stage `night` | every seed ends on "NVIDIA A10" (after at most three launches); `night-v34-all.pt` has sha256 `3189dab22a30e9ea57cba761458561690b589767c36076e2cde28407187b94fd` and `check.json` reports no differing tensor | byte-identical in the first rehearsal (pinned window file) |
| 7 | Rebuilt ZIP | 11 members; `submission.py` and the licence files byte-identical; `night.pt` as in check 6; configuration differs only in provenance entries and last digits of fitted floats | as stated |
| 8 | Stage `compare --gpu` | `agreement` 1.0 on the 2,655 released windows | agreement 1.0; largest probability difference 0.0062, mean about 0.0005 |
| 9 | Time and cost | to be recorded per stage from the log and from Modal's billing page | 2 h 42 min and USD 17.0 to the ZIPs; `compare` 11 min and USD 0.92 |

- If a night seed stays on an "NVIDIA A10G" card after three launches, check 6 cannot give the same sha256. That is the
  known card effect (AUDIT.md, section 8) and not a failure of the pipeline; record which seeds and what `check.json` says.
- If check 8 shows a decision that differs, or a largest probability difference above about 0.05, that is a finding.
- Further checks the team ran in the earlier rehearsals, with tools that are in the source repository only: the member-by-
  member comparison of every network file, both delivery orders in one container, the stress test of 27 cases and the
  full-scale rehearsal of 21,240 windows.

## 4. Checks run when the export was made (24 November 2026)

Run on the team's Linux machine in a fresh clone of this repository. No training was run.

| Check | Result |
|---|---|
| `bash scripts/bootstrap.sh` in a fresh clone (commit `8b5051a`) | exit 0; the three environments and both `vendor/` checkouts were made |
| `.venv/bin/python -m track2.reproduce --help` | exit 0 |
| Every module of `track2/` imported with `.venv/bin/python` | 162 of 175 import; the other 13 are Modal launchers and need only `modal`, which is in `.venv-modal` |
| The ten launchers of the command's stages imported with `.venv-modal/bin/python` (`modal_pretrain_data`, `modal_pretrain`, `modal_deep`, `pop_known_modal`, `pop_known_permea`, `runtype_modal`, `pop_modal`, `runid_modal`, `v34_night_modal`, `modal_compare`) | all import and define their Modal app; nothing was launched |
| `.venv/bin/python -m track2.reproduce data --data-from-release` | exit 0 in 1 min 47 s: REVE snapshots, 587 files of the PROTEUS release verified, window file fetched with `gh` from the release `track2-data-windows`, sha256 equal to the pinned value |
| Release download over HTTPS with `GH_TOKEN` (no `gh`) | works for both releases (the `.sha256` assets) |
| `reproduce.shipped_zip("pnpl-proteus-gated-v34b")` | the ZIP was fetched from the release `track2-v34b`, sha256 as committed |
| Inference smoke test of the shipped ZIP: `tools/run_inference.py <zip> --streams 3 --per-stream 20 --device cpu`, in a Modal CPU container (the team's machine is too small) | exit 0; 60 windows of 3 streams, probabilities finite and normalised, 60 of 60 correct (training data), 7 s per window on 4 CPU threads, peak memory 5.6 GB |
| Unit tests, `.venv/bin/python -m pytest tests/<file> -q` for each of the 17 files, without the `data/` folder | 368 passed, 54 skipped, 0 failed; largest process 1.4 GB. With the window file in place more tests run, and they need more memory (the night views, about 6 GB); that run was not completed on this machine |

## 5. Record of the full rehearsal

See [`REHEARSAL_RESULTS.md`](REHEARSAL_RESULTS.md).
