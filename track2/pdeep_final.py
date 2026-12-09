"""v13 final per-person ShallowNet / FBCNet / InceptionMI / REVE-LoRA weights (reports/track2/personal-deep-v13.md).

Start from the shipped general all-10 blob (final-shallow-ea.pt, final-fbcnet-ea.pt, final-inceptionmi-ea.pt,
final-reve-lora16-s6.pt); personal seed i starts from general seed i and is fine-tuned with track2/pdeep.py's
recipe (FINAL_FT: the full 60-epoch cosine, i.e. the "@60" checkpoint of the evaluated "+IR@60 mix 0.5" row)
on all of the person's released windows (every session). Input: the general blob's causal
EA (its prior, k0 2) in the worker's run order, so the personal models see exactly the aligned windows of the
general branch they replace. Output: the general blob's format with the person's states (plus people/person).

  Modal: ~/.local/bin/modal run --detach track2/modal_pdeep.py::final
  local export: python -m track2.pdeep_final export <final dir>   (InceptionMI -> plain, REVE -> positions)
"""

import sys

import numpy as np
import torch

from track2.pdeep import FT, reve_finetune

FINAL_FT = dict(FT, epochs=60, ckpts=(60,))  # = "@60" of the evaluation (pnpl-proteus-gated-personal-v13-mix)
CNNS = ("shallow", "fbcnet", "inceptionmi")


def finetune_blob(model, gen, person, X, meta, ch, device="cuda", fcfg=FINAL_FT):
    from track2.deep_cnn import CROP, DEFAULTS, make_model, prepare
    from track2.personal_deep import finetune
    k0 = float(gen["cfg"].get("k0", 2.))
    A, prior = prepare(X, meta, np.arange(len(X)), k0, False, False, "run")
    assert np.allclose(prior, gen["prior"], rtol=1e-6, atol=1e-6), "EA prior differs from the general blob"
    rows = meta["subject"] == person
    states = []
    if model in CNNS:
        cfg = {**DEFAULTS, **gen["cfg"]}
        for seed, st in zip(gen["seeds"], gen["states"]):
            m = make_model(cfg["model"], A.shape[1], CROP)
            m.load_state_dict(st)
            m_s, _ = finetune(m, cfg, fcfg, A[rows], meta["y"][rows], A[:2], int(seed), device)
            states.append({k: v.detach().cpu().clone() for k, v in m_s.state_dict().items()})
    elif model == "reve":
        from track2.deep_reve import DEFAULTS as RD, ReveClf, to_reve
        cfg = {**RD, **gen["cfg"]}
        R = to_reve(A[rows])
        for seed, st in zip(gen["seeds"], gen["states"]):
            m = ReveClf(list(gen["ch_names"]), cfg)
            missing, unexpected = m.load_state_dict(st, strict=False)
            assert not unexpected and all(k in st for k, v in m.named_parameters() if v.requires_grad)
            m_s, _ = reve_finetune(m.to(device), cfg, fcfg, R, meta["y"][rows], None, int(seed), device)
            states.append(m_s.trainable_state())
            del m, m_s
    else:
        raise ValueError(model)
    out = {k: v for k, v in gen.items() if k != "states"}
    out.update(states=states, people=[person], person=person, ft=dict(fcfg), n_windows=int(rows.sum()),
               sessions=sorted(set(meta["session"][rows].astype(str).tolist())))
    return out


def export(train_dir, out_dir):
    """Training blobs in train_dir -> the files the package reads, in out_dir:
    shallow-<P>.pt (training format, as artifacts/track2/personal/final), fbcnet-<P>.pt (plain),
    inceptionmi-<P>-plain.pt (plain, stored as float16: upcast to float32 at load; halves the ZIP),
    reve-<P>.pt (LoRA/head states as float16, upcast at load; general prior and positions kept)."""
    import shutil
    from pathlib import Path
    from track2.deep_fbcnet_branch import export as fbc_export
    from track2.deep_inception_branch import export as inc_export
    src, d = Path(train_dir), Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    half = lambda v: v.half() if torch.is_tensor(v) and v.dtype == torch.float32 else v
    for p in [f"P{i:02d}" for i in range(1, 11)]:
        shutil.copy(src / f"shallow-{p}.pt", d / f"shallow-{p}.pt")
        fbc_export(str(src / f"fbcnet-{p}.pt"), str(d / f"fbcnet-{p}.pt"))
        inc_export(str(src / f"inceptionmi-{p}.pt"), str(d / f"inceptionmi-{p}-plain.pt"))
        b = torch.load(d / f"inceptionmi-{p}-plain.pt", map_location="cpu", weights_only=False)

        def conv(x):
            if isinstance(x, dict):
                return {k: conv(v) for k, v in x.items()}
            if isinstance(x, list):
                return [conv(v) for v in x]
            return half(x)
        b["plain"] = conv(b["plain"])
        torch.save(b, d / f"inceptionmi-{p}-plain.pt")
        r = torch.load(src / f"reve-{p}.pt", map_location="cpu", weights_only=False)
        assert "positions" in r, "general REVE blob without embedded positions"
        r["states"] = [{k: half(v) for k, v in st.items()} for st in r["states"]]
        torch.save(r, d / f"reve-{p}.pt")


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3])
