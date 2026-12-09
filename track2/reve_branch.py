"""REVE-LoRA branch for Track 2 (torch + numpy; safetensors/huggingface_hub only to read the staged
base weights). No braindecode import. The inference code lives in track2/proteus_submission.py
(the submission contract allows no Python module besides submission.py) and is re-exported here
under its old names; this file keeps the offline tools.

Vendors the braindecode 1.8.1 REVE forward pass used in training (track2/deep_reve.py):
patching (200 samples, overlap 20), 4D Fourier + MLP position embedding, 22 pre-norm
(RMSNorm) transformer blocks with SDPA attention and GEGLU feed-forward, features
(B, C, P, 512). On top: LoRA deltas on to_qkv / to_out / FF linears (unmerged, base
weights shared across seeds) and the spatial head (per-channel mean over patches ->
LayerNorm -> Linear 512->16 -> GELU -> flatten -> Linear -> 3).

The seeds run as one batched pass (features_multi: shared base matmuls, per-seed LoRA via bmm),
equal to the per-seed loop up to float rounding. Per window (streaming, ReveBranch.step):
  demean channels -> causal per-session EA (running mean covariance, prior weight k0, prior
  from the blob) -> linear resample 480 -> 800 samples (120 -> 200 Hz, align_corners=False)
  -> per-channel z-score (population std, floor 1e-6), clamp +-15 -> crops of 740 samples
  at offsets (0, 30, 60) [n_crops=3] or (30,) [n_crops=1] -> mean logits over crops and
  seeds -> softmax.

Base weights ("brain-bzh/reve-base" model.safetensors) are resolved, in order, from:
  base_path argument / $REVE_BASE_WEIGHTS -> huggingface_hub cache (local_files_only, works
  with HF_HUB_OFFLINE=1, honours HF_HOME / HF_HUB_CACHE) -> manual scan of the hub cache dir.
Channel positions: blob["positions"] (41 x 3, embedded by `embed_positions`), else the REVE
position bank json from $REVE_POSITIONS_PATH (organizer Dockerfile), $MNE_DATA, ~/mne_data,
or the hub cache of "brain-bzh/reve-positions". No network access is attempted.

  python -m track2.reve_branch embed <blob.pt>   # add the 41 positions to a blob (once)
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _h in ("vendor/competition-main", "vendor/competition"):  # benchmark_utils for proteus_submission
    if (_ROOT / _h).is_dir() and str(_ROOT / _h) not in sys.path:
        sys.path.append(str(_ROOT / _h))

import torch

from track2.proteus_submission import (  # noqa: E402,F401  (inference code, re-exported)
    EMBED, LORA_KEYS, MLP_DIM, PATCH, OVERLAP, REVE_CROP as CROP, REVE_OFFSETS as OFFSETS, SF_REVE_N,
    ReveBase, ReveBranch, RMSNorm, _inv_sqrt as inv_sqrt, add_time_patch, find_base_weights, fourier4d,
    load_position_bank, positions_for, reve_features as features, reve_features_multi as features_multi,
    reve_head_forward as head_forward, reve_head_forward_multi as head_forward_multi, stack_loras, to_reve)


def embed_positions(blob_path):
    blob = torch.load(blob_path, map_location="cpu", weights_only=False)
    blob["positions"] = positions_for(list(blob["ch_names"])).numpy()
    torch.save(blob, blob_path)
    return blob["positions"].shape


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "embed":
        for p in sys.argv[2:]:
            print(p, embed_positions(p))
