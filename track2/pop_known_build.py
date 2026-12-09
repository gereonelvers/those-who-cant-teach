"""Honest known-person packages (job G): the shipped package designs fitted on a known split's training rows.

  .venv/bin/python -m track2.pop_known_build S1k2 [--no-fetch] [--only a-v15,d-v12cal]

Inputs: the deep components trained on the split's training rows by track2/pop_known_modal.py::train (volume
pnpl-track2-known /<split>/general, /<split>/v15) and the split's tri3 teacher (volume pnpl-track2-pop,
/runs/tri3-<split>-s{0,3,6,9}/SPLIT_<split>.pt; default recipe, 12 seeds). They are exported with the shipped
tools (track2/reproduce.py stage_deep / stage_v15 / stage_pop), the classical part is fitted with
proteus_package.fit on the split's training indices, and the packages are written with
proteus_package.write_package in the usual layout (submission.py, weights.npz, model_card.json, extras) under
artifacts/track2/known/<split>/ (git-ignored), then uploaded to the volume (/<split>/pkg/<variant>.zip).

Variants = the configurations of track2/reproduce.py with every weight file replaced by the split's own:
  a-v15     pnpl-proteus-gated-v15-cal   (person-conditioned branches, the uploaded design)
  b-v21     pnpl-proteus-gated-v21       (a + order-robust in-session heads with the detector)
  c-v22     pnpl-proteus-gated-v22       (b + head_perm 2)
  d-v12cal  pnpl-proteus-gated-v12-cal   (general deep branches instead of the person-conditioned ones)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["PNPL_PROTEUS_UV"] = "1"     # neuroai 0.4.0 windows (microvolts), as every shipped package
ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
MODAL = os.path.expanduser("~/.local/bin/modal")
VOL = "pnpl-track2-known"
DESIGN = {"a-v15": "pnpl-proteus-gated-v15-cal", "b-v21": "pnpl-proteus-gated-v21", "c-v22": "pnpl-proteus-gated-v22",
          "d-v12cal": "pnpl-proteus-gated-v12-cal",
          "g-v24": "pnpl-proteus-gated-v24", "h-v24pe": "pnpl-proteus-gated-v24",
          "i-v26": "pnpl-proteus-gated-v26",
          "j-v27": "pnpl-proteus-gated-v27", "k-v27m": "pnpl-proteus-gated-v27m", "l-v27s": "pnpl-proteus-gated-v27s",
          "m-v27r": "pnpl-proteus-gated-v27r", "n-v27rs": "pnpl-proteus-gated-v27rs",
          # v29 (14 Nov): o-v29 = v28 + run identity + product schedule + re-coloured teacher; o-v29k = + either-or
          # recogniser; o-v29t = o-v29 with the fold's v28 teacher (attribution of the teacher). "...pe": the fold's
          # permuted-alignment networks, as n-v27rspe. Fold assets: v29_files below. The fast route to the same
          # packages (no refit: the fold's existing v28-composition package + the new parts) is track2/v29_fold_modal.py.
          "o-v29": "pnpl-proteus-gated-v29", "o-v29k": "pnpl-proteus-gated-v29k", "o-v29t": "pnpl-proteus-gated-v29t",
          "o-v29pe": "pnpl-proteus-gated-v29", "o-v29kpe": "pnpl-proteus-gated-v29k", "o-v29tpe": "pnpl-proteus-gated-v29t",
          # v30 piece 1 (15 Nov): o-v30a = o-v29k + window-mean multiplier (key "wm", fitted by proteus_package.fit on the fold's
          # training rows). The fast route without a refit (the fold's o-v29k package + wm arrays) is track2/v30_fold_modal.py.
          "o-v30a": "pnpl-proteus-gated-v30a", "o-v30ape": "pnpl-proteus-gated-v30a",
          # v30 piece 2: o-v30b = o-v30a + REVE-feature head (key "rvh"; nothing to fit)
          "o-v30b": "pnpl-proteus-gated-v30", "o-v30bpe": "pnpl-proteus-gated-v30"}        # v26 design on the fold's own networks (round 11; 13 Nov)      # v24 design on the fold's own networks (round-10 heads; 13 Nov)
V15_SEEDS = {"shallow": 4, "fbcnet": 8, "inceptionmi": 6, "reve": 6}      # files per model (sets A + B)
POP_SETS = (0, 3, 6, 9)


def fold_key(fold):
    """Name of a fold's v29 assets on the volume pnpl-track2-pop: "LOSO-P03" -> "P03", "S1k2" -> "SPLIT_S1k2"."""
    return fold[5:] if fold.startswith("LOSO-") else "SPLIT_" + fold


def v29_files(fold, design_cfg, pop_root):
    """The fold's own v29 assets for a design that uses them (keys "rid", "pop" of a fit configuration), trained
    without the fold's test person / test sessions. pop_root: a folder that mirrors the volume pnpl-track2-pop (the
    mount of a cloud build, or a local download):
      rid   <pop_root>/runs/runid-q-spd1-t05/<key>.pt     run-identity encoder (track2/runid_modal.py)
      pop   <pop_root>/runs/rt-recol-pkg/<key>.pt         re-coloured teacher, read-out refitted on the fold's training
                                                           rows' acquisition windows, plain export (track2/runtype_final.py)
    The recogniser needs no file: proteus_package.fit fits it on the fold's training rows (cfg "rec")."""
    key, out = fold_key(fold), {}
    if design_cfg.get("rid"):
        out["rid"] = f"{pop_root}/runs/runid-q-spd1-t05/{key}.pt"
    if "pop-recol" in str(design_cfg.get("pop", "")):
        out["pop"] = f"{pop_root}/runs/rt-recol-pkg/{key}.pt"
    for k, f in out.items():
        assert os.path.exists(f), f"{fold}: {k} asset missing: {f}"
    return out


def run(cmd, **kw):
    print("[known]", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1"}, **kw)


def fetch(split, out):
    """Volume -> <out>/general/*.pt, <out>/v15/*.pt, <out>/pop-raw/s<k>.pt"""
    for sub in ("general", "v15"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        run([MODAL, "volume", "get", "--force", VOL, f"/{split}/{sub}/", out])
    (out / "pop-raw").mkdir(exist_ok=True)
    for s in POP_SETS:
        run([MODAL, "volume", "get", "--force", "pnpl-track2-pop", f"/runs/tri3-{split}-s{s}/SPLIT_{split}.pt",
             out / "pop-raw" / f"s{s}.pt"])
    import zipfile
    for sub in ("general", "v15"):        # a download can arrive damaged: test every archive, fetch bad ones again
        for f in sorted((out / sub).glob("*.pt")):
            for _ in range(3):
                try:
                    if zipfile.ZipFile(f).testzip() is None:
                        break
                except zipfile.BadZipFile:
                    pass
                run([MODAL, "volume", "get", "--force", VOL, f"/{split}/{sub}/{f.name}", f])
            else:
                raise RuntimeError(f"{f}: damaged after three downloads")


def exports(split, out):
    """The shipped export tools on the split's blobs -> the files a package configuration points to."""
    import torch
    from track2 import reproduce as rp
    g = out / "general"
    fb, inc = g / "final-fbcnet-ea", g / "final-inceptionmi-ea"
    if not Path(f"{fb}-plain.pt").exists():
        run([PY, "-m", "track2.deep_fbcnet_branch", "export", f"{fb}.pt", f"{fb}-plain.pt"])
        run([PY, "-m", "track2.deep_fbcnet_branch", "verify", f"{fb}.pt", f"{fb}-plain.pt"])
    if not Path(f"{inc}-plain.pt").exists():
        run([PY, "-m", "track2.deep_inception_branch", "export", f"{inc}.pt", f"{inc}-plain.pt"])
        run([PY, "-m", "track2.deep_inception_branch", "verify", f"{inc}.pt", f"{inc}-plain.pt"])
    r6 = g / "final-reve-lora16-s6.pt"
    if not r6.exists():
        for n in ("final-reve-lora16", "final-reve-lora16-s345"):
            run([PY, "-m", "track2.reve_branch", "embed", g / f"{n}.pt"])
        rp.merge_reve([g / "final-reve-lora16.pt", g / "final-reve-lora16-s345.pt"], r6)
    pc = out / "pcond.pt"
    if not pc.exists():
        for m, n in V15_SEEDS.items():
            assert len(list((out / "v15").glob(f"{m}-s*.pt"))) == n, f"v15 {m}: files missing"
        run([PY, "-m", "track2.v15_final", "export", out / "v15", pc, rp.V15_SPEC])
        run([PY, "-m", "track2.v15_final", "verify", out / "v15", pc])
    pop = out / "pop-tri3-plain.pt"
    if not pop.exists():
        from track2 import pop_plain
        print("[known] pop export", pop_plain.export(str(out / "pop-raw"), str(pop)), flush=True)
    # every blob must have been trained on the split's training rows only
    n_tr = None
    for f in sorted(g.glob("final-*.pt")) + sorted((out / "v15").glob("*.pt")):
        if f.name.endswith("-plain.pt") or f.name.endswith("-s6.pt"):
            continue
        b = torch.load(f, map_location="cpu", weights_only=False)
        assert b["split"] == split, f
        n_tr = b["n_train"] if n_tr is None else n_tr
        assert b["n_train"] == n_tr, f
    return dict(deep=g / "final-shallow-ea.pt", fbc=Path(f"{fb}-plain.pt"), reve=r6, inc=Path(f"{inc}-plain.pt"),
                pcond2=pc, pop=pop, n_train=n_tr)


def build(split, out, files, only=None):
    import numpy as np
    from track2 import proteus_package as pk
    from track2 import reproduce as rp
    from track2.proteus_eval import splits
    X, meta, ch, sfreq = pk.load()
    (_, tr, te), = [s for s in splits(meta, split) if s[0].endswith("+pool")]
    assert int(tr.sum()) == files["n_train"] and not (tr & te).any(), (tr.sum(), files["n_train"])
    idx = np.flatnonzero(tr)
    designs = rp.packages("")
    pk.ART = out                                   # packages of this study live under artifacts/track2/known/<split>/
    built = {}
    for variant, design in DESIGN.items():
        if only and variant not in only:
            continue
        cfg = dict(designs[design])
        assert "exclude" not in cfg
        for k in ("deep", "fbc", "reve", "inc", "pcond2", "pop"):
            if k in cfg:
                cfg[k] = str(files[k])
        if cfg.get("rid") or "pop-recol" in str(designs[design].get("pop", "")):      # v29: the split's encoder and teacher
            root = out / "pop-vol"
            for sub in (f"runs/runid-q-spd1-t05/{fold_key(split)}.pt", f"runs/rt-recol-pkg/{fold_key(split)}.pt"):
                (root / sub).parent.mkdir(parents=True, exist_ok=True)
                if not (root / sub).exists():
                    run([MODAL, "volume", "get", "--force", "pnpl-track2-pop", "/" + sub, root / sub])
            cfg.update(v29_files(split, designs[design], root))
        assert not [k for k, v in cfg.items() if isinstance(v, str) and v.startswith("artifacts/")], cfg
        W = pk.fit(X, meta, idx, sfreq, ch, cfg)
        card = dict(track="bci_decoding", note=f"known-person study build ({split} training rows only), not for upload",
                    design=design, split=split, n_train=int(len(idx)), config=json.loads(str(W["config_json"])))
        extras = {"reve_lora.pt": cfg["reve"], "fbcnet.pt": cfg["fbc"], "inceptionmi.pt": cfg["inc"],
                  "REVE_LICENSE.txt": ROOT / "track2/licenses/REVE_LICENSE.txt",
                  "REVE_NOTICE.txt": ROOT / "track2/licenses/REVE_NOTICE.txt"}
        if cfg.get("pcond2"):
            extras["pcond.pt"] = cfg["pcond2"]
        if cfg.get("pop"):
            extras["pop.pt"] = cfg["pop"]
        built[variant] = pk.write_package(W, variant, card, extras)
    return built


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = ROOT / "artifacts/track2/known" / a.split
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_fetch:
        fetch(a.split, out)
    files = exports(a.split, out)
    built = build(a.split, out, files, [v for v in a.only.split(",") if v])
    if not a.no_upload:
        for variant, z in built.items():
            run([MODAL, "volume", "put", "--force", VOL, z, f"/{a.split}/pkg/{variant}.zip"])
    print(json.dumps({k: str(v) for k, v in built.items()}, indent=1))


if __name__ == "__main__":
    main()
