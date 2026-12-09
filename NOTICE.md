# Notices: licences and attributions

This repository holds team PNPL's Track 2 submission 1060839 to the EEG Foundation Challenge 2026, as exported for the
reproducibility audit.

## Our own work

- **Code and documents:** MIT licence, [`LICENSE`](LICENSE).
- **Trained weights:** CC BY-NC 4.0, with the REVE-derived parts under the REVE Responsible Use License v1.0:
  [`LICENSE-WEIGHTS.md`](LICENSE-WEIGHTS.md).

These two files replace the statement in `AUDIT.md`, section 12, that no open licence is declared. That statement was
written for the audit, when the repository was private.

## Data

- **PROTEUS** (training data; the release asset `proteus_windows_uv.npz` of `track2-data-windows` is an extraction of it,
  unchanged except for windowing): *PROTEUS BCI Bordeaux, EEG/EMG Foundation Challenge 2026, Track 02*, NEMAR nm000290
  v1.0.0, <https://nemar.org/dataset/nm000290>, DOI 10.82901/nemar.nm000290, by Pauline Dreyer, Manon Bourdil, Loic Bechon,
  Simon Kojima, Sebastien Velut, Sebastien Rimbert, Raphaëlle Roy and Fabien Lotte. Licence CC-BY-4.0,
  <https://creativecommons.org/licenses/by/4.0/>. Redistributed under that licence with this attribution; the original
  authors do not endorse the extraction.
- **External datasets of the teacher network.** They are not in this repository and not in any release. Stage `corpus`
  downloads them from their publishers. Licences as read from the source pages on 10 November 2026:

  | Dataset | Source | Licence |
  |---|---|---|
  | Dreyer2023 | Zenodo 8089820 | CC BY 4.0 |
  | Lee2019 MI | GigaDB 100542 | CC0 |
  | PhysionetMI | PhysioNet eegmmidb 1.0.0 | ODC-By 1.0 |
  | Shin2017 A and B | TU Berlin hBCI page | GNU GPL (v3 per MOABB and NEMAR) |
  | Shin 2018 word generation | DepositOnce 10.14279/depositonce-5830 | CC0 |
  | Wang2022 | OpenNeuro ds004148 | CC0 |
  | BNCI2015004 (Scherer 2015) | BNCI Horizon 2020, entry 004-2015 | CC BY-NC-ND 4.0 |

  BNCI2015004 is listed for Track 02 in the organizers' dataset directory. Required citation: Scherer et al. 2015, PLoS
  ONE, doi:10.1371/journal.pone.0123727 (licensor: Graz University of Technology).

## Pretrained model

- **REVE** (`brain-bzh/reve-base`, Hugging Face snapshot `dc2a075c287bb2f6c04ee5875bd79535a0f7dba6`; arXiv 2510.21585;
  Copyright (c) 2026 IMT Atlantique) is under the **REVE Responsible Use License v1.0**. The base weights are not in this
  repository or in the submission ZIP.
- The submission ZIP (release `track2-v34b`) contains a **modified, derivative model of REVE**: LoRA adapters of rank 16 and
  classification heads trained by team PNPL, in `reve_lora.pt` and `pcond.pt`. The licence text and the notice ship inside
  the ZIP and are in [`track2/licenses/`](track2/licenses/): `REVE_LICENSE.txt`, `REVE_NOTICE.txt`.
- `brain-bzh/reve-positions` (snapshot `befa5b57a455b77cf302daf610c2e9ed8140bace`) is the electrode position table that
  belongs to REVE. Its snapshot states no licence. The 41 positions we use are embedded in `reve_lora.pt`.

## Software

- The organizers' harness, <https://github.com/neural-interfaces26/2026-competition>, is cloned by `scripts/bootstrap.sh` at
  two pinned commits into `vendor/` (not part of this repository).
- Python packages are installed from the two lock files at pinned versions. ShallowFBCSPNet, FBCNet and EEGInceptionMI
  are trained as the classes of braindecode 1.8.1 (`track2/deep_cnn.py`). `track2/proteus_submission.py` runs them, and
  REVE, with plain-PyTorch forward passes written after braindecode 1.8.1, as its comments say.
