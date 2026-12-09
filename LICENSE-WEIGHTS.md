# Licence of the trained weights and of the data file

The MIT licence in [`LICENSE`](LICENSE) covers the code and the documents of this repository. It does not cover the
files below.

## Trained weights

The trained weights are the files inside `pnpl-proteus-gated-v34b.zip` (release `track2-v34b`, also inside the archive of
release `audit-bundle`) and `artifacts/track2/night-v34-all.pt` in this repository.

- **Our own weights** are licensed under the Creative Commons Attribution-NonCommercial 4.0 International licence
  (CC BY-NC 4.0, <https://creativecommons.org/licenses/by-nc/4.0/legalcode>). Copyright (c) 2026 Gereon Elvers, Tasha Kim
  and Oiwi Parker Jones. They are non-commercial because one of the datasets the teacher network was trained on
  (BNCI2015004, Scherer et al. 2015) is itself licensed for non-commercial use.
- **The REVE-derived weights** (`reve_lora.pt`, and the REVE-LoRA networks inside `pcond.pt`) are a modified, derivative
  model of REVE (`brain-bzh/reve-base`, snapshot `dc2a075c287bb2f6c04ee5875bd79535a0f7dba6`): LoRA adapters of rank 16
  and classification heads trained by us. They are subject to the **REVE Responsible Use License v1.0**
  ([`track2/licenses/REVE_LICENSE.txt`](track2/licenses/REVE_LICENSE.txt), notice in
  [`track2/licenses/REVE_NOTICE.txt`](track2/licenses/REVE_NOTICE.txt); both files are also inside the ZIP). They are not
  an official REVE model and are not endorsed by its licensor. Because `pcond.pt` holds REVE-derived and other networks
  in one file, use that file as a whole under both sets of terms.

## Data file

`proteus_windows_uv.npz` (release `track2-data-windows`, also inside the archive of release `audit-bundle`) is an
extraction of the PROTEUS dataset and stays under its licence, **CC-BY-4.0**, with the attribution given in
[`NOTICE.md`](NOTICE.md). It is not ours to relicense.
