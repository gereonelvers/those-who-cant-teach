"""Modal jobs for Track 2 pretraining: align the corpus, pretrain (one A10G per seed), fine-tune
LOSO on PROTEUS (one A10G per fold), and train the final all-10 / no-P04P09 models.

  modal run track2/modal_pretrain.py --mode build --tag sup1 --datasets dreyer2023,lee2019,...
  modal run track2/modal_pretrain.py --mode pretrain --tag sup1 --name pt-shallow-sup1 \
      --cfg '{"model":"shallow"}' --seeds 0,1,2,3,4,5,6,7
  modal run track2/modal_pretrain.py --mode finetune --name pretrain-shallow-sup1 \
      --pre pt-shallow-sup1 --cfg '{"model":"shallow","lr":6e-4}' --seeds 0,1,2 [--folds ALL,EXCL:P04+P09]

Fine-tune results go to /tmp/deep_raw_<name>.json; `.venv/bin/python -m track2.deep_run --collect
<name>` turns them into reports/track2/deep-probs-<name>.json. Final weights (folds ALL / EXCL:..)
go to artifacts/track2/pretrain/<name>[-noP04P09].pt in the deep-pilot blob format.
GPU seconds are logged to reports/track2/pretrain-modal-ledger.json.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA_REMOTE = "/data/proteus_windows_uv.npz"
vol = modal.Volume.from_name("pnpl-track2-pretrain", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.0", "braindecode==1.8.1", "numpy==2.5.4", "scipy==1.18.1", "scikit-learn==1.9.1", "mne==1.13.2")
    .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", DATA_REMOTE)
    .add_local_python_source("track2")
)
app = modal.App("pnpl-track2-pretrain", image=image)
PRICE = {"A10G": 1.10, "L4": 0.80, "T4": 0.59}


@app.function(cpu=8, memory=98304, timeout=3 * 3600, volumes={"/vol": vol})
def build(tag, datasets, k0=2., root="corpus", out="aligned"):
    """root / out: folders of the volume ("corpus" / "aligned" = the shipped corpus; a rebuild uses "<prefix>corpus" /
    "<prefix>aligned"). The window count of every dataset is checked against the shipped corpus before anything is
    written: a person or block lost in the download stops the build."""
    import hashlib
    import os
    import numpy as np
    from track2.pretrain_train import align_corpus
    t0 = time.time()
    logs = []
    vol.reload()
    c = align_corpus(f"/vol/{root}", datasets, k0, log=lambda s: (print(s), logs.append(s)))
    bad = {d["name"]: (d["n"], d["people"]) for d in c["info"] if d["name"] in EXPECTED and (d["n"], d["people"]) != EXPECTED[d["name"]]}
    if bad:
        raise RuntimeError(f"corpus differs from the shipped one (windows, people): {bad}; expected {EXPECTED}")
    os.makedirs(f"/vol/{out}", exist_ok=True)
    np.save(f"/vol/{out}/{tag}_X.npy", c["X"])
    np.savez(f"/vol/{out}/{tag}_meta.npz", y=c["y"], ds=c["ds"], subj=c["subj"])
    json.dump(dict(info=c["info"], n_out=c["n_out"], datasets=datasets, k0=k0, log=logs),
              open(f"/vol/{out}/{tag}_info.json", "w"))
    vol.commit()
    sha = {k: hashlib.sha256(np.ascontiguousarray(c[k]).tobytes()).hexdigest() for k in ("X", "y", "ds", "subj")}   # array contents
    return dict(tag=tag, n=int(len(c["y"])), info=c["info"], log=logs, seconds=time.time() - t0, root=root, out=out, sha256_arrays=sha)


# (windows, people) per dataset of the shipped corpus "sup1" (reports/track2/pop-search.json "corpus")
EXPECTED = {"dreyer2023": (20607, 87), "lee2019": (10790, 54), "physionet": (19021, 109), "shin2017a": (5213, 29),
            "shin2017b": (5211, 29), "bnci2015004": (7100, 9), "wang2022": (17979, 60), "shin2018wg": (4498, 25)}


def _corpus(tag):
    import numpy as np
    m = np.load(f"/vol/aligned/{tag}_meta.npz")
    info = json.load(open(f"/vol/aligned/{tag}_info.json"))
    return dict(X=np.load(f"/vol/aligned/{tag}_X.npy"), y=m["y"], ds=m["ds"], subj=m["subj"],
                info=info["info"], n_out=info["n_out"])


@app.function(gpu="A10G", cpu=4, memory=65536, timeout=4 * 3600, volumes={"/vol": vol})
def pretrain_seed(tag, name, cfg, seed):
    import io
    import os
    import torch
    from track2.pretrain_train import pretrain
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    c = _corpus(tag)
    logs = []
    model, acc = pretrain(cfg, c, seed, "cuda", log=lambda s: (print(s), logs.append(s)))
    os.makedirs(f"/vol/weights/{name}", exist_ok=True)
    blob = dict(cfg=cfg, tag=tag, seed=seed, info=c["info"], n_out=c["n_out"], state=model.state_dict(),
                heldout_balacc={c["info"][int(k)]["name"]: v for k, v in acc.items()})
    torch.save(blob, f"/vol/weights/{name}/s{seed}.pt")
    vol.commit()
    buf = io.BytesIO()
    torch.save(blob, buf)
    return dict(seed=seed, log=logs, acc=blob["heldout_balacc"], seconds=time.time() - t0, blob=buf.getvalue().hex())


@app.function(gpu="A10G", cpu=4, memory=32768, timeout=3 * 3600, volumes={"/vol": vol}, retries=1)
def ft_fold(cfg, fold, seeds, pre, head="new", name=""):
    """Writes its result to /vol/ft/<name>/<fold>.json as well (resumable; see --mode collect)."""
    import io
    import os
    import numpy as np
    import torch
    path = f"/vol/ft/{name}/{fold.replace(':', '_').replace('+', '_')}.json"
    if name and os.path.exists(path):
        return json.load(open(path))
    from track2.deep_common import load
    from track2.pretrain_train import run_fold_pretrained
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    X, meta, _, _ = load(DATA_REMOTE)
    final = fold == "ALL" or fold.startswith("EXCL:")
    if fold.startswith("EXCL:"):
        keep = ~np.isin(meta["subject"], fold[5:].split("+"))
        X, meta = X[keep], {k: v[keep] for k, v in meta.items()}
    states, head_rows = {}, None
    if cfg.get("cotrain"):  # joint training with the external corpus (pre = corpus tag)
        from track2.pretrain_train import run_fold_cotrain
        r = run_fold_cotrain(cfg, None if final else fold, seeds, _corpus(pre), "cuda", X, meta, log=lambda s: None)
    for s in ([] if cfg.get("cotrain") else seeds):
        b = torch.load(f"/vol/weights/{pre}/s{s}.pt", map_location="cpu", weights_only=False)
        states[s] = b["state"]
        if head == "map":
            d = next(i for i in b["info"] if i["name"] == "bnci2015004")
            head_rows = [d["offset"] + 0, d["offset"] + 1, d["offset"] + 2]  # HAND, SUB, WORD
        if head == "shared":
            head_rows = [b["n_out"] + 0, b["n_out"] + 1, b["n_out"] + 2]  # shared MI-hand, SUB, WORD
    if not cfg.get("cotrain"):
        r = run_fold_pretrained(cfg, None if final else fold, seeds, states, "cuda", X, meta, head_rows,
                                log=lambda s: None)
    out = dict(fold=fold, idx=r["idx"].tolist(), P={k: v.tolist() for k, v in r["P"].items()},
               seconds=time.time() - t0, missing=r["missing"])
    if final:
        buf = io.BytesIO()
        torch.save(dict(cfg=cfg, seeds=seeds, prior=r["prior"], people=sorted(set(meta["subject"].tolist())),
                        states=[m.state_dict() for m in r["models"]], pretrained=pre, head=head), buf)
        out = dict(fold=fold, seconds=time.time() - t0, blob=buf.getvalue().hex())
    if name:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(out, open(path, "w"))
        vol.commit()
    return out


@app.function(cpu=1, memory=8192, timeout=1800, volumes={"/vol": vol})
def fetch(name):
    import glob
    return [json.load(open(f)) for f in sorted(glob.glob(f"/vol/ft/{name}/*.json"))]


def ledger(name, gpu, seconds, kind):
    p = ROOT / "reports/track2/pretrain-modal-ledger.json"
    L = json.load(open(p)) if p.exists() else []
    L.append(dict(name=name, kind=kind, gpu=gpu, gpu_seconds=seconds, est_usd=seconds / 3600 * PRICE.get(gpu, 1.1),
                  when=time.strftime("%Y-%m-%d %H:%M")))
    json.dump(L, open(p, "w"), indent=1)
    return sum(x["est_usd"] for x in L)


PEOPLE = [f"P{i:02d}" for i in range(1, 11)]


@app.local_entrypoint()
def main(mode: str, tag: str = "", datasets: str = "", name: str = "", cfg: str = "{}", seeds: str = "0",
         pre: str = "", folds: str = "", head: str = "new", root: str = "corpus", out: str = "aligned", report: str = ""):
    cfg_d = json.loads(cfg)
    seed_l = [int(s) for s in seeds.split(",")]
    t0 = time.time()
    if mode == "build":
        r = build.remote(tag, datasets.split(","), 2., root, out)
        print("\n".join(r["log"]), f"\n{r['n']} windows in {r['seconds']:.0f}s")
        json.dump(r, open(report or ROOT / f"reports/track2/pretrain-corpus-{tag}.json", "w"), indent=1)
        return
    if mode == "pretrain":
        res = list(pretrain_seed.starmap([(tag, name, cfg_d, s) for s in seed_l], return_exceptions=True))
        ok = [r for r in res if not isinstance(r, Exception)]
        for r in res:
            if isinstance(r, Exception):
                print("ERROR", repr(r)[:3000])
        wdir = ROOT / "artifacts/track2/pretrain" / name
        wdir.mkdir(parents=True, exist_ok=True)
        for r in ok:
            (wdir / f"s{r['seed']}.pt").write_bytes(bytes.fromhex(r.pop("blob")))
            print("\n".join(r["log"]))
        secs = sum(r["seconds"] for r in ok)
        total = ledger(name, "A10G", secs, "pretrain")
        json.dump(dict(name=name, tag=tag, cfg=cfg_d, results=ok, gpu_seconds=secs),
                  open(ROOT / f"reports/track2/pretrain-run-{name}.json", "w"), indent=1)
        print(f"{name}: {len(ok)}/{len(res)} seeds, {secs / 3600:.2f} GPU-h, ledger ${total:.2f}, wall {time.time() - t0:.0f}s")
        return
    fold_list = folds.split(",") if folds else PEOPLE
    if mode == "collect":  # results of a (possibly disconnected / detached) finetune run
        res = [r for r in fetch.remote(name) if r["fold"] in fold_list]
        prev = json.load(open(f"/tmp/deep_raw_{name}.json")) if Path(f"/tmp/deep_raw_{name}.json").exists() else {}
        cfg_d = prev.get("cfg", {**cfg_d, "seeds": seed_l, "gpu": "A10G", "pretrained": pre, "head": head})
    else:
        args = [(cfg_d, f, seed_l, pre, head, name) for f in fold_list]
        res = list(ft_fold.starmap(args, return_exceptions=True))
    ok = [r for r in res if not isinstance(r, Exception)]
    for r in res:
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:3000])
    secs = sum(r["seconds"] for r in ok)
    total = ledger(name, "A10G", secs, mode)
    for r in ok:
        if "blob" in r:
            wdir = ROOT / "artifacts/track2/pretrain"
            wdir.mkdir(parents=True, exist_ok=True)
            suffix = "" if r["fold"] == "ALL" else "-no" + r["fold"][5:].replace("+", "")
            (wdir / f"final-{name}{suffix}.pt").write_bytes(bytes.fromhex(r.pop("blob")))
            print("saved", wdir / f"final-{name}{suffix}.pt")
    if any("P" in r for r in ok):
        print("newly initialised layers:", ok[0].get("missing"))
        cfg_out = cfg_d if mode == "collect" else {**cfg_d, "seeds": seed_l, "gpu": "A10G", "pretrained": pre, "head": head}
        json.dump(dict(name=name, cfg=cfg_out, results=[r for r in ok if "P" in r], gpu_seconds=secs),
                  open(f"/tmp/deep_raw_{name}.json", "w"))
    print(f"{name}: {len(ok)}/{len(res)} folds, {secs / 3600:.2f} GPU-h; ledger ${total:.2f}; wall {time.time() - t0:.0f}s")
