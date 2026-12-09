"""Summary of a local rebuild (scripts/reproduce_local.sh): what was built, on which card, how long, in which environments.

  .venv/bin/python -m track2.local_backend.report --prefix audit-local- --only pnpl-proteus-gated-v34b [--times <stages.tsv>]

Writes artifacts/track2/repro/<prefix>local-run.json and prints the lines an auditor needs: the rebuilt ZIP and its sha256, the
comparison with the shipped ZIP (stage compare), the card of every training job, wall time per stage. Standard library only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--only", default="pnpl-proteus-gated-v34b")
    ap.add_argument("--times", default="")
    ap.add_argument("--require", action="store_true", help="exit 1 if a rebuilt ZIP is missing (the script passes it when stage package ran)")
    a = ap.parse_args()
    store = Path(os.environ.get("PNPL_LOCAL_STORE") or ROOT / ".cache/track2/local-backend")
    out = dict(prefix=a.prefix, packages={}, stages=[], calls=[], gpus=[], environments={})
    try:
        out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
    except OSError:
        out["commit"] = None
    win = ROOT / "data/track2/official/proteus_windows_uv.npz"
    out["windows_sha256"] = sha256(win) if win.exists() else None
    cmp_path = ROOT / "reports/track2/reproduce-compare.json"
    cmp_all = json.loads(cmp_path.read_text()) if cmp_path.exists() else {}
    for name in a.only.split(","):
        z = ROOT / f"artifacts/track2/repro/{a.prefix}{name}.zip"
        pin = ROOT / f"artifacts/track2/{name}.sha256"
        out["packages"][name] = dict(zip=str(z.relative_to(ROOT)), exists=z.exists(), bytes=z.stat().st_size if z.exists() else None,
                                     sha256=sha256(z) if z.exists() else None,
                                     shipped_sha256=pin.read_text().split()[0] if pin.exists() else None,
                                     compare=cmp_all.get(name) if (ROOT / f"artifacts/track2/repro/{a.prefix}{name}-compare.npz").exists() else None)
    if a.times and Path(a.times).exists():
        rows = [ln.split("\t") for ln in Path(a.times).read_text().splitlines()[1:] if ln.strip()]
        out["stages"] = [dict(stage=r[0], start=r[1], end=r[2], seconds=int(r[3]), exit=int(r[4])) for r in rows]
    prov = store / "provenance.jsonl"
    if prov.exists():
        calls = [json.loads(ln) for ln in prov.read_text().splitlines() if ln.strip()]
        out["calls"] = [{k: c.get(k) for k in ("function", "launcher", "gpu", "gpu_request", "env", "python", "start", "seconds", "ok",
                                                "peak_rss_mb", "peak_rss_children_mb")} for c in calls]
        out["gpus"] = sorted({json.dumps(g, sort_keys=True) for c in calls for g in c.get("gpus") or []})
        out["gpus"] = [json.loads(g) for g in out["gpus"]]
    envs = ROOT / f"artifacts/track2/repro/logs/{a.prefix}local-envs.json"
    if envs.exists():
        try:
            out["environments"] = json.loads(envs.read_text())
        except json.JSONDecodeError:
            out["environments"] = {}
    night = ROOT / f"artifacts/track2/night/{a.prefix}v34"
    for f in ("train.json", "check.json"):
        if (night / f).exists():
            out[f"night_{f[:-5]}"] = json.loads((night / f).read_text())
    dst = ROOT / f"artifacts/track2/repro/{a.prefix}local-run.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))

    print(f"\n==== local rebuild {a.prefix!r} (no Modal) ====")
    print("commit:", out["commit"] or "(not a git checkout)", "| window file sha256:", out["windows_sha256"])
    for g in out["gpus"]:
        print(f"GPU: {g.get('name')} ({g.get('memory')}, driver {g.get('driver')})")
    gpu_s = sum(c["seconds"] or 0 for c in out["calls"] if c.get("gpu_request") and c.get("ok"))
    print(f"function calls: {len(out['calls'])} ({sum(1 for c in out['calls'] if not c.get('ok'))} failed attempts); "
          f"GPU jobs {gpu_s / 3600:.2f} h in the job bodies")
    for s in out["stages"]:
        print(f"  stage {s['stage']:<8} {s['seconds'] / 60:7.1f} min  exit {s['exit']}")
    if out["stages"]:
        print(f"  total    {sum(s['seconds'] for s in out['stages']) / 3600:7.2f} h")
    for name, p in out["packages"].items():
        print(f"{name}: {p['zip']} " + (f"sha256 {p['sha256']} ({p['bytes']:,} bytes)" if p["exists"] else "MISSING"))
        print(f"  shipped sha256 {p['shipped_sha256']} (a retrained package is not byte-identical; see the comparison)")
        if p["compare"]:
            c = p["compare"]
            print(f"  against the shipped ZIP on the released windows, recording order: decisions agree on {100 * c['agreement']:.2f} %, "
                  f"|dp| mean {c['mean_abs_dp']:.2e} max {c['max_abs_dp']:.2e}")
    print("wrote", dst.relative_to(ROOT))
    return 1 if a.require and not all(p["exists"] for p in out["packages"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
