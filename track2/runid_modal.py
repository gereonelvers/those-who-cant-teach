"""Run-identity encoder on Modal: corpus assembly, leave-one-person-out training, downstream replay.  A cloud-side orchestrator runs everything
(nothing depends on the client).  Results: volume pnpl-track2-pop /runs/runid-data (corpus), /runs/runid-<variant>/ (per fold: <fold>.pt
weights of the PROTEUS device, <fold>.npz embedding of all released windows + quick measures), /runs/runid-replay/ (downstream results).

  modal run --detach track2/runid_modal.py::main --jobs '[{"name":"ts-all","cfg":{"kind":"ts"}}]' [--folds P01,P02 | ALL] [--prefix repro-] [--corpus repro-corpus]
Folds: a person (left out), ALL (nobody), SPLIT:<name> (test sessions of deep_common.KNOWN_SPLITS / known3_modal.SPLITS left out) and
EXCL:P04+P09 (those people left out); file key as track2/pop_modal._key (SPLIT_S1k2.pt, EXCL_P04_P09.pt).  --prefix: every job trains
under the run name <prefix><name> (a from-scratch rebuild next to the shipped run).  cfg "deterministic": true = bit-reproducible
training on one GPU type.  Every <fold>.pt records the rows it was trained on (blob["trained_on"]) and its recipe (blob["train"]).
--corpus: the folder of the volume pnpl-track2-pretrain the job `prep` builds the external-corpus cache from (default corpus, the
shipped /corpus, cache /runs/runid-data; another folder <f> gets its own cache /runs/runid-data-<f>).  A recipe with "ext": [] never
reads the cache (runid_train.Fold selects no external rows), so the folder only has to exist.
  modal run --detach track2/runid_modal.py::replay_main --names <variant group>,... [--embs ts-all,lv-all]
  .venv/bin/python -m track2.runid_modal fetch <variant> ...        # -> .cache/track2/runid/<variant>/"""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PEOPLE = [f"P{i:02d}" for i in range(1, 11)]
OUT = "/vol/runs"
CORPUS = "corpus"       # folder of pnpl-track2-pretrain with the external corpus (/corpus: the shipped one, track2/modal_pretrain_data.py)


def data_dir(corpus=CORPUS):
    """Folder under /runs of the corpus cache built from pnpl-track2-pretrain:/<corpus> (the shipped one keeps its old name)."""
    return "runid-data" if corpus == CORPUS else f"runid-data-{corpus}"
try:
    import modal
except ModuleNotFoundError:
    modal = None

if modal is not None:
    image = (modal.Image.debian_slim(python_version="3.13").pip_install("torch==2.14.0", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1")
             .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", "/data/proteus_windows_uv.npz").add_local_python_source("track2"))
    app = modal.App("pnpl-track2-runid", image=image)
    vol = modal.Volume.from_name("pnpl-track2-pop"); ext_vol = modal.Volume.from_name("pnpl-track2-pretrain"); known_vol = modal.Volume.from_name("pnpl-track2-known")

    @app.function(cpu=8, memory=49152, timeout=3600, volumes={"/vol": vol, "/ext": ext_vol})
    def prep(force=False, corpus=CORPUS):
        from track2 import runid_train as rt
        vol.reload(); data = data_dir(corpus)
        if os.path.exists(f"{OUT}/{data}/ext_info.json") and not force: return json.load(open(f"{OUT}/{data}/ext_info.json"))["info"]
        info = rt.build_ext(f"/ext/{corpus}", f"{OUT}/{data}"); vol.commit(); return info

    @app.function(gpu="A10G", cpu=4, memory=32768, timeout=3 * 3600, volumes={"/vol": vol}, retries=1, max_containers=24)
    def fold(name, cfg, held, data="runid-data"):
        """one fold of one job.  cfg may hold "sweep": {suffix: overrides of the head / training keys}; every entry is its own variant
        <name><suffix> (kind 'ts' shares the precomputed features).  -> {variant: info}"""
        if cfg.get("deterministic"): os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # before the first cuBLAS call
        import numpy as np, torch
        from track2 import runid_train as rt
        from track2.deep_common import load
        from track2.runid_net import export
        vol.reload(); cfg = dict(cfg); sweep = cfg.pop("sweep", None) or {"": {}}; out = {}; fd = None; key = rt.fold_key(held)
        for suf, over in sweep.items():
            d = f"{OUT}/runid-{name}{suf}"; os.makedirs(d, exist_ok=True)
            if os.path.exists(f"{d}/{key}.npz"): out[name + suf] = json.loads(str(np.load(f"{d}/{key}.npz")["info"])); continue
            if fd is None:
                PX, PM, ch, sf = load("/data/proteus_windows_uv.npz"); EX = np.load(f"{OUT}/{data}/ext_X.npy", mmap_mode="r"); EM = dict(np.load(f"{OUT}/{data}/ext_meta.npz")); fd = rt.Fold(cfg, held, PX, PM, EX, EM)
            enc, emb, info = fd.fit(over)
            info.update(held=rt.quick_eval(emb, fd.PM, None, mask=fd.pheld), train=rt.quick_eval(emb, fd.PM, None, mask=fd.ptrain)); out[name + suf] = info
            blob = export(enc); blob["trained_on"] = info["trained_on"]      # people / sessions / number of windows the encoder, its whitening reference and its scale saw
            blob["train"] = dict(run=name + suf, fold=str(held), cfg=json.loads(json.dumps(dict(cfg, **over))), deterministic=info["deterministic"], gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__))
            torch.save(blob, f"{d}/{key}.pt"); np.savez(f"{d}/{key}.npz", emb=emb.astype(np.float32), info=json.dumps(info), cfg=json.dumps(dict(cfg, **over)))
            vol.commit()
        return out

    @app.function(timeout=12 * 3600, cpu=1, retries=1, volumes={"/vol": vol})
    def orchestrate(jobs, folds, corpus=CORPUS):
        import numpy as np
        print("corpus", corpus, prep.remote(corpus=corpus), flush=True)
        calls = [(j["name"], f, fold.spawn(j["name"], j.get("cfg", {}), f, data=data_dir(corpus))) for j in jobs for f in folds]; res = {}
        for name, f, c in calls:
            try:
                for vn, r in c.get().items():
                    res.setdefault(vn, {})[f] = r; cv = " ".join("%d:%.3f/%.3f" % (e["step"], e["held_late"], e["val_ext"]) for e in r["curve"])
                    print(vn, f, "held late %.3f all %.3f | train late %.3f | curve (step:held/ext-val) %s | %.0fs" % (r["held"]["run"]["late"], r["held"]["run"]["all"], r["train"]["run"]["late"], cv, r["seconds"]), flush=True)
            except Exception as e: print(name, f, "FAILED", repr(e)[:300], flush=True)
        vol.reload()
        for name, rr in res.items():
            ff = [f for f in folds if f in rr and f in PEOPLE]      # the summary is the leave-one-person-out mean; ALL / SPLIT / EXCL folds do not touch it
            if ff:
                steps = [e["step"] for e in rr[ff[0]]["curve"]]
                summ = dict(late=float(np.mean([rr[f]["held"]["run"]["late"] for f in ff])), all=float(np.mean([rr[f]["held"]["run"]["all"] for f in ff])), pos=np.mean([rr[f]["held"]["run"]["pos"] for f in ff], 0).tolist(),
                            iface=float(np.mean([rr[f]["held"]["iface"]["all"] for f in ff])), rtype=float(np.mean([rr[f]["held"]["rtype"]["all"] for f in ff])), train_late=float(np.mean([rr[f]["train"]["run"]["late"] for f in ff])), folds=ff, per=[rr[f]["held"]["run"]["late"] for f in ff],
                            curve={str(st): [float(np.mean([rr[f]["curve"][i]["held_late"] for f in ff])), float(np.mean([rr[f]["curve"][i]["val_ext"] for f in ff]))] for i, st in enumerate(steps)})
                json.dump(summ, open(f"{OUT}/runid-{name}/summary.json", "w")); print("SUMMARY", name, json.dumps(summ), flush=True)
        vol.commit(); return res

    @app.local_entrypoint()
    def main(jobs: str, folds: str = ",".join(PEOPLE), prefix: str = "", corpus: str = CORPUS):
        J = json.loads(open(jobs[1:]).read() if jobs.startswith("@") else jobs)
        for j in J: j["name"] = prefix + j["name"]
        call = orchestrate.spawn(J, folds.split(","), corpus.strip("/"))
        print("orchestrator call", call.object_id, [j["name"] for j in J], folds, "corpus", corpus, flush=True)

    # ------------------------------------------------------------ downstream replay (CPU): track2/runid_run.py on the round-11 recordings
    eval_image = (modal.Image.debian_slim(python_version="3.13").pip_install("numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1", "threadpoolctl")
                  .add_local_file(ROOT / "data/track2/official/proteus_windows_uv.npz", "/data/proteus_windows_uv.npz").add_local_python_source("track2"))

    @app.function(image=eval_image, cpu=32, memory=65536, timeout=4 * 3600, volumes={"/vol": vol, "/known": known_vol})
    def replay(names, part, nparts, tag="", embs=""):
        os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RUNID_CLOUD="1", RUNID_EMBS=embs)
        from track2 import runid_run as rr
        vol.reload(); n = rr.cloud_run(names, part, nparts, tag); vol.commit(); return n

    @app.function(image=eval_image, cpu=1, timeout=6 * 3600, volumes={"/vol": vol})
    def replay_orchestrate(names, nparts, tag, embs=""):
        cs = [replay.spawn(names, k, nparts, tag, embs) for k in range(nparts)]; out = []
        for c in cs:
            try: out.append(c.get())
            except Exception as e: out.append(repr(e)[:300])
        print("replay", names, out, flush=True); return out

    @app.local_entrypoint()
    def replay_main(names: str, nparts: int = 4, tag: str = "", embs: str = ""):
        call = replay_orchestrate.spawn(names.split(","), nparts, tag, embs); print("replay orchestrator call", call.object_id, names, embs, flush=True)


def fetch(names):
    """volume pnpl-track2-pop /runs/runid-<name>/ -> .cache/track2/runid/<name>/ (embeddings per fold, weights, summary)"""
    modal_bin = os.path.expanduser("~/.local/bin/modal"); out = {}; base = ROOT / ".cache/track2/runid"
    for n in names:
        tmp = base / "_dl"; tmp.mkdir(parents=True, exist_ok=True); d = base / n; d.mkdir(parents=True, exist_ok=True)
        subprocess.run([modal_bin, "volume", "get", "--force", "pnpl-track2-pop", f"/runs/runid-{n}", str(tmp) + "/"], capture_output=True, text=True)
        src = tmp / f"runid-{n}"
        if src.is_dir():
            for f in src.iterdir(): f.replace(d / f.name)
            src.rmdir()
        out[n] = sorted(p.name for p in d.iterdir())
    return out


if __name__ == "__main__":
    if sys.argv[1] == "fetch": print(fetch(sys.argv[2:]))
