"""Raw person-conditioned training files (stage v15) of a rebuild made WITHOUT Modal against the shipped ones, file by file: how
many tensors are bit-identical, the largest difference, the cards. Reads the rebuild from the rental volume pnpl-track2-local
(/ckpt/<run>/store/volumes/pnpl-track2-known/<prefix>ALL/v15pe, written by scripts/track2_local_rental.py runs) and the shipped
files from pnpl-track2-known:/ALL/v15pe. CPU only. Run with an interpreter that has the Modal client:

  python track2/local_chk_v15pe.py <run> <prefix> <out.json>      # e.g. real1 local1- reports/track2/local-rebuild-v15pe.json
"""
import json, sys
import modal
app = modal.App("pnpl-track2-local-chk-v15pe")
img = modal.Image.debian_slim(python_version="3.13").pip_install("torch==2.14.0", "numpy==2.5.3")
loc = modal.Volume.from_name("pnpl-track2-local")
known = modal.Volume.from_name("pnpl-track2-known")

@app.function(image=img, volumes={"/persist": loc, "/known": known}, cpu=4, memory=16384, timeout=3600, serialized=True)
def cmp(run, prefix):
    import glob, os, torch
    out = {}
    def flat(o, pre=""):
        if isinstance(o, torch.Tensor):
            yield pre, o
        elif isinstance(o, dict):
            for k, v in o.items():
                yield from flat(v, f"{pre}.{k}")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                yield from flat(v, f"{pre}[{i}]")
    for f in sorted(glob.glob(f"/persist/ckpt/{run}/store/volumes/pnpl-track2-known/{prefix}ALL/v15pe/*.pt")):
        n = os.path.basename(f)
        a = torch.load(f"/known/ALL/v15pe/{n}", map_location="cpu", weights_only=False)
        b = torch.load(f, map_location="cpu", weights_only=False)
        A, B = dict(flat(a)), dict(flat(b))
        same = sum(1 for k in A if k in B and A[k].shape == B[k].shape and torch.equal(A[k], B[k]))
        worst = max([float((A[k].double() - B[k].double()).abs().max()) for k in A if k in B and A[k].shape == B[k].shape] or [0.0])
        out[n] = dict(tensors=len(A), equal=same, worst=worst, gpu_shipped=a.get("gpu"), gpu_rebuilt=b.get("gpu"), seconds=[round(a.get("seconds", 0)), round(b.get("seconds", 0))])
    return out

if __name__ == "__main__":
    with modal.enable_output(), app.run():
        r = cmp.remote(sys.argv[1], sys.argv[2])
    old = json.load(open(sys.argv[3])) if __import__("os").path.exists(sys.argv[3]) else {}
    json.dump({**old, sys.argv[2]: r}, open(sys.argv[3], "w"), indent=1)
    for n, v in r.items():
        print(n, v["equal"], "/", v["tensors"], "worst", f"{v['worst']:.3g}", v["gpu_shipped"], "->", v["gpu_rebuilt"], v["seconds"])
