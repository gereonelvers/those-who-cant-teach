# Track 2: from-scratch rehearsal `audit9-` of `reproduce all` for gated-v34b and gated-v34t4 (21 November 2026)

**Purpose.** The reproducibility audit (22 to 30 November) re-runs the training pipeline of the top three from the committed configuration and re-scores the weights. Our retained sealed score is `gated-v34b`'s 0.860, and the last upload `gated-v34t4` differs from it only in `sched.teach` × 4. This run plays the auditor: a fresh clone on a fresh Linux machine, a Modal environment with nothing of ours in it, and the documented command. The earlier rehearsals were `audit6-` to `audit8-` ([`audit-rehearsal-2.md`](audit-rehearsal-2.md)) and the package checks of [`chain-v31-rebuild.md`](chain-v31-rebuild.md) / [`chain-v32sa-rebuild.md`](chain-v32sa-rebuild.md). All of them ran on the Mac or in the development Modal workspace. Numbers are in [`chain-v34-rebuild.json`](chain-v34-rebuild.json).

**Result in one paragraph.** The command does **not** run from the committed configuration as it stands: six steps stop it, and each needed a step by hand (section 1). With those steps it rebuilt both packages in 2 h 42 min.
- `night.pt` came back **byte for byte**: sha256 `3189dab2…` equals the shipped file.
- InceptionMI, REVE-LoRA, the trained FBCNet and the run-identity encoder came back **identical tensor for tensor**.
- The person-conditioned networks, the teacher and ShallowNet are a different draw, as in every rebuild.
- The classical part differs from the shipped one at float precision, because it was refitted on Linux and the shipped one on the Mac.
- No decision differs from the shipped ZIP: 0 of 2,655 released windows in both orders for both packages, and 0 of 21,240 in the full-scale rehearsal of v34b.
- The stress test passes 27 of 27 for both.

## 0. What ran

| Item | Value |
|---|---|
| Code | `origin/main` at `e62ae475409adff62f1ab34de9c93d64f8e7a34c` (04:20 UTC), shallow clone, clean tree; nothing of the development checkout in the machine |
| Machine | Modal CPU container `pnpl-track2-audit9` (8 cores, 32 GB, Debian slim, system Python 3.12.10, uv 0.13.8), driven as a remote shell (`track2/audit9_modal.py`, `track2/audit9_ctl.py`; every command and its log on the volume `pnpl-track2-audit9:/logs`) |
| Cloud jobs | the pipeline's own launchers, in the Modal environment `pnpl-track2-audit9`, created **empty** at 04:22 UTC (no volume, no secret, no app). So no stage could read a development volume |
| Command | `bash scripts/bootstrap.sh`, then `.venv/bin/python -m track2.reproduce all --prefix audit9- --only pnpl-proteus-gated-v34b,pnpl-proteus-gated-v34t4 --gpu` (the documented line without v34c, which holds the same arrays) |
| Rebuilt ZIPs | `pnpl-track2-timing:/audit9-pnpl-proteus-gated-v34b.zip` sha256 `da4b33b9e0ac3208ebd1ba53b1b018dffe7de00b05b8df688e9d01e3498865fc` (556,985,340 bytes); `/audit9-pnpl-proteus-gated-v34t4.zip` sha256 `b4bef04fdab8476e039d42005d44ad0de5331e2bc3efbd25e0e1b1b1026af013` (556,986,019 bytes); `.sha256` next to each. No shipped file was written |

| Stage | UTC | Wall time | Notes |
|---|---|---|---|
| `bootstrap.sh` | 04:27:51–04:28:18 | 27 s | **exit 2** (finding 1); finished by hand by 04:31 |
| `data` | 04:35:27–04:37:20 | 2 min | download 36 s, extraction 72 s; **stops at the window-file checksum** (finding 4). Third try at 04:43 with the development window file |
| `corpus` | 04:43:10–05:15:29 | 32 min | 402 people, 90,419 windows (as shipped). One 1.08 GB file at about 300 kB/s for 25 min. One container preempted and restarted by Modal. `shin2018wg` 17 known missing |
| `deep` | 05:15:30–05:49:43 | 34 min | five jobs, all "NVIDIA A10" |
| `v15` | 05:49:43–06:30:18 | 41 min | 24 jobs (22 "NVIDIA A10", 2 "NVIDIA A10G"), then export and check on CPU (14 min) |
| `pop` | 06:30:18–06:55:41 | 25 min | four fits: s0 and s3 on "NVIDIA A10", s6 and s9 on "NVIDIA A10G"; read-out refit; export |
| `runid` | 06:55:42–07:09:06 | 13 min | **the cloud job fails** (finding 5); corpus copied by hand, the stage's command relaunched at 07:04:42 |
| `night` | 07:09:06–07:18:57 | 10 min | seeds 0, 2, 3 on "NVIDIA A10"; seed 1 landed on "NVIDIA A10G", and the stage trained it again on "NVIDIA A10" by itself, as designed |
| `package` | 07:18:57–07:25:16 | 6 min | v34b, then v34t4 |
| `compare --gpu` | 07:25:17 | 2 s | **stops: the shipped ZIPs are not in the clone** (finding 6), so `all` exits 1. Run by hand 07:26–07:36 after copying them in |

## 1. Stages that cannot be re-run from the committed configuration (what the audit would find)

Each item gives what stops, where, what I did by hand, and what would need changing. I changed no package code and no line of `reproduce.py`.

1. **`scripts/bootstrap.sh` exits 2 on any machine.** Line 3 of `requirements-official2-lock.txt` is a uv status line that was frozen into the file, not a requirement: `Using Python 3.12.14 environment at: .venv-official2`. `uv pip install -r` refuses it, so `.venv-official2` stays empty, and stage `data` cannot extract windows without it. By hand: installed the file without that line. **Fix:** delete line 3 of the lock file.
2. **`reproduce.py` calls `hf` from `PATH` (lines 947 and 999).** The documented commands run `.venv/bin/python` without activating the environment, so the call fails with `FileNotFoundError: 'hf'` after 1 s. By hand: put `.venv/bin` first on `PATH`. **Fix:** call the environment's own `hf` (`Path(PY).parent / "hf"`), or say "activate `.venv`" in the docs.
3. **The Modal tool and account are a step nobody documents.** `modal` is not in `requirements-lock.txt` and not installed by `bootstrap.sh`. `reproduce.py` looks for it on `PATH` or in `~/.local/bin`, and every training stage needs a logged-in Modal workspace. By hand: `uv tool install modal==1.6.4`. **Fix:** one line each in `bootstrap.sh` and `METHOD.md` ("a Modal account and `modal token new`; client 1.6.4").
4. **Stage `data` stops on Linux: the window extraction is not bit-identical across platforms.**
   - The fresh extraction here (Linux x86-64, Intel Xeon with OpenBLAS's AVX-512 kernels, the lock's packages, Python 3.12.10) has sha256 `93fb1a58…b710`. The pinned value is `6030e45a…` (line 87), so the assertion at line 962 stops `reproduce all`.
   - All 11 metadata arrays are identical. In `X`, 1,111 of 52,250,400 samples differ (823 of 2,655 windows), by at most 7.6e-6 µV: one float32 step at those amplitudes.
   - The shipped file was extracted on the Mac. `METHOD.md` says a fresh extraction reproduces it byte for byte, which is true there only.
   - By hand: I put the development window file (`6030e45a`) in place, and every result below uses it.
   - I did not measure what training on the Linux file would give. Every input then differs in the last bit, so every network would be another draw, and `night.pt` would no longer come back byte for byte. Stage `night` also asserts the window file's hash (line 1487).
   - **Fix:** publish the window file itself (it is derived from CC-BY-4.0 data) with its sha256 and a fetch step. Or accept a tolerance (metadata equal, `X` within 1e-5) and say in `METHOD.md` that bit-identity of the trained parts then no longer holds.
5. **Stage `runid` fails in any Modal workspace but ours.**
   - `track2/runid_modal.py::prep` (line 33) builds an external-corpus cache from the fixed folder `pnpl-track2-pretrain:/corpus`, through `track2/runid_train.build_ext`. Only the development workspace has that folder. A prefixed rebuild writes `/<prefix>corpus`.
   - The cloud job fails with `FileNotFoundError: '/ext/corpus/physionet'`. The local stage would then wait 120 minutes in `wait_volume` and stop.
   - The encoder recipe has `"ext": []`, so the corpus is not even used. The earlier rehearsals did not see this because the development workspace holds the cache (`/runs/runid-data/ext_info.json`).
   - By hand: copied this run's own `/audit9-corpus` to `/corpus` inside the audit environment (`track2/audit9_corpus_modal.py`), then relaunched the stage's exact command (`track2/audit9_runid_cmd.py`). The encoder then came back identical to the shipped one.
   - **Fix:** skip `prep` when `ext` is empty, or pass the prefixed corpus folder.
6. **Stage `compare` needs the shipped ZIPs, which an auditor does not have.** It reads `artifacts/track2/<name>.zip` (line 1263). Those files are ignored in Git (`artifacts/*/*.zip`), and nothing fetches them. So `reproduce all` ends with exit 1 after building the ZIPs. By hand: copied them from `pnpl-track2-timing` and checked them against the committed `.sha256`. **Fix:** skip with a message when the shipped ZIP is missing, or name a download location. The ZIPs and the training are unaffected.
7. **Not blocking for the from-scratch rebuild, but the docs promise it: the cross-build from committed blobs cannot run from a clone.** `reproduce package --inplace` / `--prefix ""` (`SUBMISSION.md`, "Build") needs `final-reve-lora16-s6.pt`, `final-inceptionmi-ea-plain.pt` and `v15/final-pe/pcond.pt`. None of the three is in Git (`.gitignore` line 9: `artifacts/*/*/`; the other deep-pilot blobs are force-added). **Fix:** add the three files, about 0.7 GB, or document that the cross-build needs them.

What worked without a hand: the release download (587 files, checksummed), the corpus from the publishers in a workspace that never had it, and every GPU stage's launch, detach, fetch and export. The night stage's card check also worked: it retrained the one seed that landed on an A10G. After the run the clone differs from Git only in three report files the pipeline itself writes: `deep-modal-ledger.json`, `proteus-download.json` and `reproduce-compare.json`.

## 2. Rebuilt against shipped: what is bit-identical and what is retraining noise

`track2/audit9_chk_modal.py::zipdiff_job`, member by member, array by array, and every network file tensor by tensor. The v34t4 pair gives exactly the same table as the v34b pair. Rebuilt v34t4 against rebuilt v34b: every member byte-identical except `weights.npz`'s configuration and the model card, 141 of 141 arrays equal, and the configuration differs in `sched.teach` alone.

| Part (`gated-v34b`, rebuilt against shipped) | Found | Kind |
|---|---|---|
| `submission.py`, licence files | byte-identical | |
| **`night.pt`** | **byte-identical: sha256 `3189dab22a30e9ea57cba761458561690b589767c36076e2cde28407187b94fd`, 61 of 61 tensors**; read-outs refitted on Linux, four encoders on "NVIDIA A10" | **bit for bit** |
| `inceptionmi.pt` (general InceptionMI) | 733 of 733 tensors equal; the file differs in metadata only | bit for bit |
| `reve_lora.pt` | 1,094 of 1,094 tensors equal; differs only in `cfg.ea_order` and the GPU record | bit for bit |
| `fbcnet.pt` | trained blob 216 of 216 tensors equal; the exported file has 129 of 137 equal, and 8 `lin_w` differ by at most 1.1e-8 (one float32 step, from the export on the CPU: Linux against Mac) | bit for bit as trained; last bit in the export |
| Run-identity encoder (`rid_*`) | 8 of 8 arrays equal (new training, "NVIDIA A10") | bit for bit |
| Classical part, recogniser, window-mean model, metric (`le*`, `tsg*`, `erp*`, `aug`, `router`, `state`, `rec`, `wm`, `wmap`) | **121 of 123 arrays differ**, all from the CPU refit (Linux against the Mac; the same count as the Modal build in `chain-v34.md`). 94 by under 1e-12 and 16 more by under 1e-6. The `erp` heads differ by up to 4e-4: the LR fit amplifies the last bit. Five `wmap_V` differ by up to 0.41 in 3 to 6% of their entries (eigenvector signs in near-degenerate directions) | refit noise |
| ShallowNet (`deep_*`) | 9 of 10 arrays differ (largest 0.10, the batch-norm mean) | retraining noise, as in every rebuild |
| `pcond.pt` (person-conditioned networks) | 1,711 of 4,239 tensors equal; 22 of 24 jobs on "NVIDIA A10" (v29k's rebuild: 1,690; v30's: 2,418) | retraining noise (card mix, ShallowNet / InceptionMI not repeating) |
| `pop.pt` (teacher) | 7 of 19 entries equal; the slow stream to 7e-8; the two corpus-trained streams differ (corpus re-downloaded; two of the four fits on "NVIDIA A10G") | retraining noise, as for v29k / v30 |
| Configuration | equal except the provenance keys (`*_source`, `rid_train.run`, `fit.night_source`) and three fitted floats in the last bits (`router_bias`, `fit.rec_R` 70.29016182993432 against …453, `fit.router_prior_mass`); `night`, `sched`, `agate`, `pexp`, `rec` identical | |

In the earlier rebuilds' wording: **the refit changes 121 of 141 arrays in the last bits** (130 with ShallowNet's nine). For the earlier packages the classical part came back identical, because they were rebuilt on the Mac. On Linux it does not, here or in any auditor's Linux rebuild.

## 3. Decisions against the shipped packages

**Released windows, the review's probs suite.** This is `chain_v31rb_modal.probs_job` unchanged: all 2,655 windows, every session a stream, a deep copy and `reset_state()` per stream, one window at a time. One A100-40GB container ran shipped, then rebuilt, then shipped again.

| Pair | Order | Decisions that differ | Mean / largest change of a probability | Windows above 0.01 |
|---|---|---|---|---|
| **rebuilt v34b against shipped v34b** | recording / permutation | **0 / 0** of 2,655 | 0.00046 / 0.0060; 0.00059 / 0.0084 | 0% / 0% |
| **rebuilt v34t4 against shipped v34t4** | recording / permutation | **0 / 0** of 2,655 | 0.00040 / 0.0047; 0.00054 / 0.0077 | 0% / 0% |
| shipped against shipped again (same container) | both | 0 | 0.0 | |
| yardsticks: faithful rebuilds of v31 / v32sa / v28 / v29k | recording / permutation | 0 | 0.00049 / 0.00059, 0.00048 / 0.00057, 0.00058 / 0.00073, 0.00061 / 0.00075 | |

In-sample accuracy is equal for rebuilt and shipped: 99.96% in recording order and 100% under the permutation. Both rebuilds sit on the faithful-rebuild line. That meets the bar of the v31 rebuild: no decision differs, and the mean is at most twice the faithful line. The pipeline's own `compare --gpu` (A10G, recording order) agrees: agreement 1.0, largest difference 0.0062 (v34b) and 0.0049 (v34t4).

**Stress test** (27 cases, A100-40GB, `chain_v31pkg_modal.stress_job` unchanged).
- v34b: **27 of 27** ok and valid, lowest agreement 0.938 ("opens with 25 repeats of window 19"). Every case equals the shipped v34b's run.
- v34t4: **27 of 27** ok and valid, lowest 0.938. 25 cases equal the shipped run. Two cases differ by one window in about 80: "volts instead of microvolts" 0.975 against 0.988, and "opens with 15 repeats of one window" 1.000 against 0.988.

**Full-scale rehearsal of v34b.** This is `modal_fullscale_rehearsal.rehearse` unchanged: 8 replicas, 21,240 windows, the organizers' `predict_streams`, random permutation seed 0. Both ZIPs ran in the same launch with the same window orders.
- **Decisions: 21,240 of 21,240 equal (0 differ in every replica).**
- Rebuilt: 157.7 ms per window, run 3,349 s, on A100-SXM4-**40GB**. Shipped: 146.0 ms, 3,101 s, on A100-SXM4-**80GB**. Tier 0 and nothing dropped in both.
- The 8% gap goes with the node type, as in chain-v32sa-rebuild (0.92× and 1.015× on mixed nodes). The code is byte-identical.
- No chronological rehearsal and none of v34t4 were run, because the v34t4 code is byte-identical too.

What none of this can show: the released windows are training data for every part, so equal decisions there cannot fail. On new people a retraining moves decisions more: REVIEW-v30 found 165 / 118 of 2,655 on rotated streams for v29k's rebuild, and the hold-out rebuilds were −0.27 / −0.21 (s.e. 0.14) on P04 / P09. No hold-out build exists for v34; it was not in scope.

## 4. Compute of a full rebuild (for the method description)

Measured in this run on Modal, billed at the rates of 21 November (A10G USD 1.10 per GPU-hour, CPU 0.047 per core-hour, memory 0.008 per GiB-hour). The figures include container start-up and the one retrained night seed.

| Stage | Hardware | Wall time | GPU-hours | Billed (USD) |
|---|---|---|---|---|
| `corpus` | Modal CPU, one container per person | 32 min | – | 2.28 |
| `deep` | A10G pool | 34 min | 1.26 (in-job 1.24) | 1.87 |
| `v15` | A10G pool, 24 jobs + CPU export | 41 min | 6.42 (in-job 5.88) | 9.94 |
| `pop` | A10G pool, 4 jobs | 25 min | 1.46 | 2.09 |
| `runid` | A10G | 4 min (13 with the hand step) | 0.06 | 0.16 |
| `night` | A10G pool, 4 to 5 jobs; CPU 34 s, 6 GB | 10 min | 0.41 (in-job 0.27) | 0.64 |
| `package` | CPU, 8 threads, 2 to 3 GB | 6 min (two ZIPs) | – | in the machine |
| **Training total** | | **2 h 42 min** to the two ZIPs | **9.6 A10G-hours** | **USD 17.0** |
| `compare --gpu` | A10G | 11 min | 0.59 | 0.92 |
| The driving machine (8-core, 32 GB container, non-preemptible, 3.4 h; an auditor's own workstation needs at least 8 GB) | Modal CPU | | – | 6.67 |

So a full rebuild of the scored package costs about **10 A10G-GPU-hours and USD 18 on Modal, in 2 h 45 min**. The CPU parts need a machine with at least 8 GB of memory: `night_feats` peaks at 6 GB, the classical fit at 2 to 3 GB.

## 5. Spend and leftovers

**USD 34.4** billed up to 08:00 UTC (read at 08:30; the last half-hour is not posted yet, about USD 2 more), against the cap of USD 70:
- rebuild USD 17.9 (with `compare`);
- driving machine USD 6.7;
- checks USD 9.8 (`pnpl-track2-audit9-chk`: four ZIP comparisons, two probs suites, two stress tests, two full-scale rehearsals).

All apps have stopped.

What is left:
- Environment `pnpl-track2-audit9`, with its volumes `pnpl-track2-pretrain` (`/audit9-corpus`, `/audit9-aligned`, `/corpus`), `pnpl-track2-known`, `pnpl-track2-deep`, `pnpl-track2-pop`, `pnpl-track2-v34` and `pnpl-track2-timing`. Removable as a whole with `modal environment delete pnpl-track2-audit9` once no one needs the fits.
- Volume `pnpl-track2-audit9` (main): the clone's `.git` tar, logs, and `/out/audit9-artifacts.tar` with every rebuilt blob.
- On `pnpl-track2-timing` (main): the two `audit9-` ZIPs with `.sha256`, `/audit9/` and `/rehearsal/*audit9*`.
- Scratch: `/tmp/t2-audit9/`.

Tools:
- `track2/audit9_modal.py` (machine), `track2/audit9_ctl.py` (control).
- `track2/audit9_chk_modal.py` (checks), `track2/audit9_report.py` (collector).
- `track2/audit9_corpus_modal.py` and `track2/audit9_runid_cmd.py` (the finding-5 hand step).
- `track2/audit9_cmpwin.py` (window-file comparison), `track2/audit9_collect.py` (records in the machine).

---

# Part 2: re-run `audit10-` on the fixed pipeline (21 November 2026, 09:25 to 12:55 UTC)

**Purpose.** This part re-runs the rehearsal above on the pipeline after the Mac's R86 fixes (commits `ceb4b04` and `d840fbb`). It plays the auditor more strictly than part 1 did:
- the clone was made inside the machine with `git clone --depth 1` from GitHub;
- nothing was put in place by hand: no window file and no shipped ZIP;
- only `docs/track2/SUBMISSION.md` ("Set-up for a rebuild from a fresh clone", steps 1 to 4) was followed.

Numbers are in [`chain-v34-rebuild2.json`](chain-v34-rebuild2.json).

**Result in one paragraph.**
- Five of the six earlier failures are fixed.
- `reproduce all` still ends with **exit 1**, in stage `compare`, because of one new step that part 1 could not see (finding A below). With one `PATH` line the stage ran.
- An auditor's Linux machine re-extracts the window file. The extraction again differs from the pinned file in the last float bit: sha256 `93fb1a58…b710`, the same file as in part 1. Stage `data` now accepts it with a NOTE, and every stage trains on it.
- As a result, **nothing comes back bit for bit any more**:
  - `night.pt` differs (sha256 `98774d2a…`, against the shipped `3189dab2…`);
  - InceptionMI, REVE-LoRA, FBCNet and the run-identity encoder differ too, and they were identical in part 1.
- **Decisions are still unaffected**: 0 of 2,655 released windows differ in both orders, for both packages. The stress test passes 27 of 27 for both.
- The probabilities move about three times as much as in part 1: a mean of 0.0013 against 0.00046 in recording order, and 0.0022 against 0.00059 under the permutation. That is above the "at most twice the faithful line" bar of the v31 rebuild. This rebuild therefore counts as retraining noise, not as a faithful rebuild.

## 2.0 What ran

| Item | Value |
|---|---|
| Code | `origin/main` at `d840fbbc779dd9032170b9101b1b3fd9e9c6d9e7`, cloned in the machine with `git clone --depth 1 --branch main` over HTTPS (the same HEAD as the VM clone `/tmp/t2-audit10/clone`). Clean tree, no `data/`, no `vendor/`, no `.venv*` |
| Machine | Modal CPU container `pnpl-track2-audit10`: 8 cores, 32 GB, Debian slim, Python 3.12, uv 0.13.8, driven as a remote shell (`track2/audit10_modal.py`, `track2/audit10_ctl.py`; logs on the volume `pnpl-track2-audit10:/logs`). `PATH` had **neither `.venv/bin` nor any `modal`** |
| Accounts (SUBMISSION.md steps 2 to 4) | Modal: `.venv-modal/bin/modal token set --token-id … --token-secret …` in the machine. Environment `pnpl-track2-audit10` created **empty** at 09:25:50 UTC (`modal environment create`) and named by `MODAL_ENVIRONMENT`. GitHub: `GH_TOKEN` set (the repository is private). Hugging Face: none |
| Command | `bash scripts/bootstrap.sh`, then `.venv/bin/python -m track2.reproduce all --prefix audit10- --only pnpl-proteus-gated-v34b,pnpl-proteus-gated-v34t4 --gpu` |
| Rebuilt ZIPs | `pnpl-track2-timing:/audit10-pnpl-proteus-gated-v34b.zip`, sha256 `b8e5dc27b43d1779405e6bf937fd10250306aefe98eb5b12950cea94d8c13e3c` (556,985,184 bytes). `/audit10-pnpl-proteus-gated-v34t4.zip`, sha256 `8a03eb8a0aa399105f5c1e2f1d753161c0789245c185be6c9a1dfbb5de9a0ebf` (556,985,868 bytes). Each has a `.sha256` next to it. No shipped file was written |

| Stage | UTC | Wall time | Notes |
|---|---|---|---|
| `bootstrap.sh` | 09:28:26–09:29:57 | 1.5 min | **exit 0**. `.venv`, `.venv-official2`, `.venv-modal` (Modal 1.6.4) and both `vendor/` checkouts were made |
| `data` | 09:32:30–09:34:28 | 2 min | `.venv/bin/hf` was called by path. The release was downloaded and checked, then the windows were extracted on Linux: sha256 `93fb1a58…b710`. The stage printed a **NOTE** and went on (largest relative change of a window sum 1.16e-10, tolerance 1e-6) |
| `corpus` | 09:34:28–10:01:40 | 27 min | 402 people, 90,419 windows. physionet.org timed out, and Modal pre-empted two containers and restarted them on its own |
| `deep` | 10:01:40–10:35:31 | 34 min | five jobs |
| `v15` | 10:35:39–11:15:58 | 40 min | 24 jobs, then export and check |
| `pop` | 11:15:58–11:41:16 | 25 min | four fits, then the read-out |
| `runid` | 11:41:16–11:45:35 | **4 min, no hand step** | "external corpus folder for the launcher's cache: pnpl-track2-pretrain:/audit10-corpus" |
| `night` | 11:45:35–12:02:57 | 17 min | The stage printed a NOTE: the window file is not the pinned one. Seeds 0 to 2 landed on "NVIDIA A10G" and were trained again by the stage itself: 0 and 2 on A10, then seed 1 on A10 in a third launch. The check then ran (2.3) |
| `package` | 12:02:57–12:09:00 | 6 min | v34b, then v34t4 |
| `compare --gpu` | 12:09:00–12:09:19 | | **The shipped ZIPs were fetched from the releases over HTTPS, sha256 as committed** (10 s and 6 s). Then the stage **stopped**: `FileNotFoundError: 'modal'` (finding A), so `all` exited 1 |
| `compare --gpu` by hand | 12:10–12:19 | 9 min | `PATH=.venv-modal/bin:$PATH` and the stage's own command; exit 0 |

After the run, the clone differs from Git only in the three report files the pipeline writes itself: `deep-modal-ledger.json`, `proteus-download.json` and `reproduce-compare.json`. A second `reproduce data` on the existing Linux file printed "exists with another sha256 than the pinned one; extraction skipped". It then checked the fingerprint and repeated the NOTE, with exit 0.

## 2.1 The six earlier failures

| # | Earlier failure (part 1, section 1) | Now |
|---|---|---|
| 1 | `bootstrap.sh` exits 2 (uv status line in the official2 lock) | **Fixed.** Exit 0, and `.venv-official2` is complete |
| 2 | `hf` called from `PATH` | **Fixed.** `/work/repo/.venv/bin/hf download …` is called by its path, with `.venv/bin` not on `PATH` |
| 3 | The Modal tool and login are not documented | **Fixed for `reproduce.py`.** `bootstrap.sh` installs `.venv-modal`, the documented `modal token set` worked, and every stage found `.venv-modal/bin/modal`. **Not fixed for one launcher**: finding A |
| 4 | Stage `data` stops at the window-file checksum on Linux | **Fixed in the sense of R86**: the Linux file passes the tolerance with a NOTE, and stage `night` accepts it ("data_sha256" of every seed equals the local file). The pinned file cannot be used, because it is not in Git or in a release (2.2) |
| 5 | Stage `runid` reads the fixed folder `/corpus` | **Fixed.** The stage chose `/audit10-corpus`; the job ran without a hand step and the stage finished in 4 min |
| 6 | Stage `compare` needs the shipped ZIPs | **Fixed for the ZIPs**: both were downloaded from the releases `track2-v34b` / `track2-v34t4` (HTTPS with `GH_TOKEN`; no `gh` in the machine) and checked against the committed `.sha256`. The stage then stopped at finding A |

**Still a manual step (what would need changing; I changed nothing):**

A. **`track2/modal_compare.py` line 78 calls `modal` from `PATH`:**
```
subprocess.run(["modal", "volume", "put", "--force", "pnpl-track2-timing", z, f"/compare/{key}.zip"], check=True)
```
`reproduce.py` starts it as `.venv-modal/bin/modal run track2/modal_compare.py …`, but this nested call needs a `modal` on `PATH`. On a machine set up as SUBMISSION.md says, there is none, so `reproduce all` ends with exit 1 after the ZIPs are built. Part 1 did not see this, because its hand step had put `modal` into `~/.local/bin`, which is on `PATH`. By hand: `PATH=.venv-modal/bin:$PATH` for the stage `compare`.
- **Fix (any one):**
  - call `str(Path(sys.executable).parent / "modal")` there; the local entrypoint runs under `.venv-modal/bin/python`;
  - or have `reproduce.run()` put `Path(MODAL).parent` first on the children's `PATH`;
  - or upload with the Python API (`modal.Volume.from_name(...).batch_upload()`).
- The same pattern is in two documented check commands that are not part of `all`: `track2/modal_stress_test.py` line 42 and `track2/modal_package_timing.py` line 86. They fail the same way when run with `.venv-modal/bin/modal run …` and no `modal` on `PATH`.

Not a manual step, but still open:
- B. The window file is not published (2.2).
- C. Part 1's finding 7 (cross-build blobs not in Git) was not in R86 and is unchanged.

## 2.2 The window file on Linux (question b)

- **What happens.** The fresh Linux extraction has sha256 `93fb1a583d9eeb90b7116a765c04df1d643fc1688698141c96a8bc1d5002b710`. That is byte for byte the file of part 1, so the Linux extraction is deterministic, but not the Mac's `6030e45a…`. So the extraction **still differs in the last float bit**.
- **What the pipeline does with it.** Stage `data` prints:
  > `[data] NOTE: proteus_windows_uv.npz has sha256 93fb1a58…, not the pinned 6030e45a… (the Mac extraction every shipped model was trained on); metadata identical, X within the tolerance (largest relative change of a window sum 1.16e-10 <= 1e-06). … Every network trained on it is another draw of its recipe, so night.pt and the other trained files will not come back bit for bit`

  and goes on. Stage `night` prints a second NOTE ("night.pt cannot come back bit for bit"). Every GPU stage uploads this file, and all networks are trained on it.
- **Why the pinned-file path cannot help an auditor.** The new branch "use the file if its sha256 is the pinned one" works only if the file is already there. It is not in Git (`data/` is ignored) and not in any release, so a fresh clone always takes the tolerance path.
- **Fix.** Publish `proteus_windows_uv.npz` (210 MB, derived from CC-BY-4.0 data) as a release asset, and let stage `data` fetch it and check it against `WINDOWS_SHA256` before it extracts. The Mac offered this in R86 and left the decision open. It is the only way an auditor gets `night.pt` and the other parts bit for bit.

## 2.3 Rebuilt against shipped (question c)

`track2/audit10_chk_modal.py::zipdiff_job` (the audit9 job unchanged). The v34t4 pair gives exactly the same table as the v34b pair. Rebuilt v34t4 against rebuilt v34b: all 141 arrays and every network file are equal, and the configuration differs in `sched.teach` alone.

| Part (`gated-v34b`, rebuilt against shipped) | Part 1 (pinned file) | Part 2 (Linux file) |
|---|---|---|
| `submission.py`, licence files | byte-identical | byte-identical |
| **`night.pt`** | **byte-identical** (`3189dab2…`) | **differs**: sha256 `98774d2a…`. Tensors: 11 of 61 equal. The stage's own check: 50 of 67 records differ, all four encoders differ (largest 3.8), read-out heads to 0.011, statics to 4e-9. The night branch alone gives a different answer on 64 of 10,620 windows (56 streams, four orders). It is correct on 10,157 against the shipped file's 10,146. Largest shift of a package log-probability: 0.20 at w 0.04 |
| `inceptionmi.pt` | 733 of 733 tensors equal | **0 of 733** |
| `reve_lora.pt` | 1,094 of 1,094 | **1 of 1,094** (largest 0.13) |
| `fbcnet.pt` (exported) | 129 of 137 (last bit in the export) | **72 of 137** (largest 0.15) |
| Run-identity encoder (`rid_*`) | 8 of 8 | **2 of 8** (largest 1.8) |
| Classical part (`le*`, `tsg*`, `erp*`, `aug`, `router`, `state`, `rec`, `wm`) | 121 of 123 differ, last bits | **111 of 113 differ** (one `rec` and one `wm` array equal): 99 by under 1e-6, all under 1e-3; `erp` up to 5e-4, `le` up to 1e-4 |
| `wmap_*` | 5 of 10 differ by up to 0.41 (eigenvector signs) | 10 of 10 differ, up to 0.41 |
| ShallowNet (`deep_*`), `pcond.pt`, `pop.pt` | retraining noise | retraining noise: `pcond.pt` 288 of 4,239 tensors equal (part 1: 1,711); `pop.pt` 6 of 19 |
| Configuration | provenance keys, 3 fitted floats | the same keys plus `fit.night_sha256` and `fit.wm_prior_rel_diff_to_teacher`. `rec_R` is 70.29016182427 against 70.29016182993 |

Against part 1's rebuild (pinned file, same commit except the R86 fixes, same card policy), the arrays and networks give the same picture: 4 of 141 arrays equal, and none of the 62 rebuilt files that both runs wrote is equal. So the window file's last bits change every trained part, as SUBMISSION.md now says. The networks that were bit-identical before were bit-identical only because they saw identical input bytes.

## 2.4 Decisions, stress test

**Released windows: the review's probs suite**, unchanged (`chain_v31rb_modal.probs_job`). One A100-SXM4-40GB container ran shipped, then rebuilt, then shipped again: all 2,655 windows, every session a stream, one window at a time.

| Pair | Order | Decisions that differ | Mean / largest change of a probability | Windows above 0.01 |
|---|---|---|---|---|
| **rebuilt v34b against shipped v34b** | recording / permutation | **0 / 0** of 2,655 | 0.00127 / 0.036; 0.00224 / 0.044 | 1.2% / 4.4% |
| **rebuilt v34t4 against shipped v34t4** | recording / permutation | **0 / 0** of 2,655 | 0.00113 / 0.030; 0.00208 / 0.047 | 1.0% / 4.1% |
| shipped against shipped again (same container) | both | 0 | 0.0 | |
| part 2 rebuild against part 1 rebuild, v34b (two containers; the shipped runs of the two are identical) | recording / permutation | 0 / 0 | 0.00126 / 0.037; 0.00222 / 0.045 | |
| part 1 rebuild against shipped (for reference) | recording / permutation | 0 / 0 | 0.00046 / 0.0060; 0.00059 / 0.0084 | 0% / 0% |

- In-sample accuracy is equal for rebuilt and shipped: 99.96% in recording order and 100% under the permutation.
- The pipeline's own `compare --gpu` (A10G, recording order) agrees: agreement 1.0 for both, largest difference 0.036 (v34b) and 0.030 (v34t4), mean 0.00085 and 0.00075.
- No decision differs. But the mean change is 2.6 to 3.8 times part 1's, which is above the bar "at most twice the faithful line" (0.00049 / 0.00059). This is the size of a retraining, and it sits exactly where part 2 against part 1 sits.
- One small finding for the yardstick: the shipped v34t4 ran almost but not exactly identically in the two containers (mean 1e-6, largest 0.016 under the permutation). The shipped v34b ran identically.

**Stress test** (27 cases, A100-40GB, `stress_job` unchanged).
- v34b: **27 of 27** ok and valid, lowest agreement 0.938 ("opens with 25 repeats of window 19"). All 27 cases equal the shipped v34b's run.
- v34t4: **27 of 27** ok and valid, lowest 0.938. 26 cases equal the shipped run. The one that differs is "opens with 15 repeats of one window": 1.000 against 0.988, the same case as in part 1.

What this cannot show is the same as in part 1: the released windows are training data, so equal decisions there cannot fail. On new people, a retraining moves decisions more.

## 2.5 Compute, spend and leftovers

- **Training to the two ZIPs**: 09:32 to 12:09 UTC, **2 h 37 min**. That is within part 1's 2 h 42 min, without the hand steps.
- **The night stage cost more than in part 1.** It retrained four seeds, against one in part 1, because three of the four first landed on A10G cards: USD 0.98 for the night training.
- **Billed to 12:00 UTC: USD 28.4** (the 12:00–13:00 interval was not posted when this was written; the estimate is about USD 32 in all, under the cap of USD 40):
  - rebuild in the audit environment USD 18.3: corpus 2.4, deep 1.9, v15 9.9, pop 2.2, runid 0.1, night 1.0, compare 0.9;
  - driving machine USD 5.8;
  - checks USD 4.3 (`pnpl-track2-audit10-chk`: four ZIP comparisons, two probs suites, two stress tests; no full-scale rehearsal this time).
- **All apps have stopped.**

What is left:
- Environment `pnpl-track2-audit10`, with the volumes the stages made (`pnpl-track2-pretrain` with `/audit10-corpus` and `/audit10-aligned`, `-deep`, `-known`, `-pop`, `-v34`, `-timing`). Remove it with `modal environment delete pnpl-track2-audit10` once no one needs it.
- Volume `pnpl-track2-audit10` (main): logs and `/out/audit10-artifacts.tar` (every rebuilt blob), plus `/out/collect.json`.
- On `pnpl-track2-timing` (main): the two `audit10-` ZIPs with `.sha256`, and `/audit10/` (check results).
- Scratch `/tmp/t2-audit10/` has been deleted.

Tools:
- `track2/audit10_modal.py` (machine: clones from GitHub, documented Modal login, `GH_TOKEN`) and `track2/audit10_ctl.py`;
- `track2/audit10_chk_modal.py` and `track2/audit10_report.py` (checks and collector, with the part 1 comparison);
- `track2/audit10_collect.py` and `track2/audit10_cmpwin.py` (copies of the audit9 tools).
