# Track 2: gated-v34b (gated-v34 with night weight 0.04), build and light chain (18 November 2026)

VM subagent of the coordinator. Numbers: [`chain-v34b.json`](chain-v34b.json). Run `b1`, 07:37 to 08:16 UTC, 64 of 64 jobs, none failed.

## What was built

`gated-v34b` = `gated-v34` (`b291afc2…`, [`chain-v34.md`](chain-v34.md)) with `night.w` 0.04 instead of 0.05. Nothing else changed:
same code, same `night.pt`, same arrays.

- **Definition**: `pnpl-proteus-gated-v34b` in `track2/reproduce.py`. It is v34's definition with `night = dict(V34_NIGHT, w=0.04)` and
  its own card entry `V34B_SELECTION`: v34's entry plus `weight` (why 0.04) and `evidence`. No other definition was touched.
- **Build**: `track2/build_v34b.py` calls `build_v34.build` by import. The inputs are the shipped gated-v32sa ZIP (`9781ec87…`),
  code commit `917ccc0`, which is v34's, and the v34b definition.
- **ZIP**: `pnpl-proteus-gated-v34b.zip`, sha256 **`71ea0de5a617d094306cafb42d90b9a577e63c1772de085891f31b0b67797d0d`**. It is on
  `pnpl-track2-timing` (`/pnpl-proteus-gated-v34b.zip` and `.sha256`; a download hashes the same) and the `.sha256` is in Git
  (`artifacts/track2/`).
- **Against gated-v34**, member by member (`build_v34b.check`, `.cache/track2/v34b/zipcheck.json`):
  - Unchanged: the member list, the order, the time stamps and the compression.
  - Byte-identical: every member except `weights.npz` and `model_card.json`. Inside `weights.npz`, every npz member except
    `config_json.npy`.
  - The configuration differs only in `night`: `{"w": 0.04, "file": "night.pt"}` against `{"w": 0.05, …}`.
  - The card differs in `config`, `night_pipeline` (its text now reads "fixed weight 0.04") and `selection` (new `weight`
    entry). `code_commit` is `917ccc0`, as in v34.

## Light chain (`track2/chain34b_modal.py`, app `pnpl-track2-v34b-chain`; collector `track2/chain34b_run.py`)

| Check | Result |
|---|---|
| Checksums: local = volume `.sha256` = Git | **pass** (`71ea0de5…`) |
| Equivalence: 15 folds × 4 orders, 60 streams, 22,812 windows. Same fold packages, instrument, night arrays and reference as chain-v34 bar 4. The package copy uses v34b's file and night block, which the job asserted is w = 0.04 | **pass**. Night port vs `night_ref.py`: **bit for bit in 60 of 60** (largest difference 0.0). Final posteriors vs key-off × reference^0.04, renormalised: **largest difference 0.0, bit for bit in 60 of 60, 0 of 22,812 decisions differ**. All values finite |
| Cross-check with chain-v34's run on `b291afc2` | The key-off accuracy and the key-off × ref^0.05 accuracy equal chain-v34's in all 60 files (A10 / A10G) |
| Stress test, 27 cases (A100) | **pass**: 27 / 27 ok and valid. Lowest 0.938 ("opens with 25 repeats of window 19"), as v34; v28 0.963 |
| Plumbing, causality (prefix runs), isolation (several streams in one call), degenerate input: claims (a) to (i) of `chain-v31-package.md` 2.9 on the v34b ZIP | **pass**: 9 of 9 |
| Not run again | Rehearsals, the null run through `predict_streams`, the long stream and the timing pairs. The code is byte-identical to v34's and only the exponent changes, so run time and the key-off path are v34's (rehearsals 2,008 / 2,247 s extrapolated; null 36 / 36 bit for bit) |

## Addendum for the reviewer: what changed and the numbers

**What changed.** Only `night.w`, from 0.05 to 0.04 (`config_json.npy` in `weights.npz`, and the card).
- Why: REVIEW-v34 sections 4.2, 4.3 and 5.
  - A nested grid in steps of 0.01 picks 0.04 in 7 of 10 folds.
  - At 0.04 every stage-2 side × order cell is better than at 0.05.
  - 0.04 is further from the calibration cliff.
- It is a post-hoc choice, and the card says so.

**Scores on the stored streams.**
- Units: local person points. Ten strangers are units by person; sixteen recognised held-out sessions are units by session.
- Each order is one pass: the permutation and runs shuffled use draw 0 only. Not ten draws as in stage 2.
- v32sa = the key-off copy (= v32sa's file bit for bit, chain-v34 4a). v34 = key-off × ref^0.05 (= v34's output with
  difference 0.0, chain-v34 4c). v34b = the port as run.

| Side, order | v32sa | v34 | v34b | v34b − v32sa (s.e.) | v34b − v34 (s.e.) | v34 − v32sa |
|---|---|---|---|---|---|---|
| strangers, recording | 84.36 | 84.62 | 84.85 | +0.49 (0.30) | +0.23 (0.15) | +0.26 |
| strangers, by task | 84.01 | 84.44 | 84.66 | +0.64 (0.30) | +0.21 (0.14) | +0.43 |
| strangers, permutation (draw 0) | 84.65 | 84.30 | 84.78 | +0.13 (0.33) | +0.48 (0.18) | −0.35 |
| strangers, runs shuffled (draw 0) | 83.25 | 83.64 | 83.51 | +0.26 (0.48) | −0.12 (0.19) | +0.39 |
| recognised, recording | 85.78 | 85.60 | 85.86 | +0.08 (0.54) | +0.26 (0.17) | −0.18 |
| recognised, by task | 85.50 | 85.34 | 85.54 | +0.04 (0.29) | +0.19 (0.13) | −0.16 |
| recognised, permutation (draw 0) | 84.39 | 84.95 | 85.22 | +0.83 (0.26) | +0.27 (0.17) | +0.56 |
| recognised, runs shuffled (draw 0) | 83.59 | 84.98 | 85.01 | +1.42 (0.56) | +0.03 (0.16) | +1.39 |

- **v34b against v34**: better in 7 of 8 cells, mean +0.19. Runs shuffled on the strangers is −0.12.
- **Decisions**: 185 of 22,812 differ between v34b and v34, and 1,078 differ between v34b and v32sa.
- **Recognised single-pass orders**: v34 is negative here (−0.18 / −0.16) and v34b is about zero (+0.08 / +0.04). This
  agrees with the review's simulation (−0.08 / −0.12 at 0.05 against +0.22 / +0.07 at 0.04).
- **Strangers, permutation draw 0**: v34 is −0.35 against v32sa on this single draw. Stage 2 measured +0.49 over ten draws,
  so this is one draw's noise and says nothing new against v34.
- **Selection**: these streams are the same people the 0.04 was chosen on. The table is not out-of-sample evidence for 0.04
  over 0.05. It confirms that the built ZIP does what the review's simulation assumed.

## Spend

About USD 11.9 under `pnpl-track2-v34b-chain` (Modal billing report for 18 Nov, read 08:20 UTC: smoke run USD 0.09, chain
USD 11.85). Cap USD 40. Both apps have stopped.
