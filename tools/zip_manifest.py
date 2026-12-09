"""Members (sha256), configuration and model card of a Track 2 submission ZIP.

    .venv/bin/python tools/zip_manifest.py <package.zip>                       # print members and the configuration
    .venv/bin/python tools/zip_manifest.py <package.zip> --write config/NAME   # write NAME.members.json, NAME.config.json, NAME.model_card.json
    .venv/bin/python tools/zip_manifest.py <rebuilt.zip> --against config/gated-v34b   # compare with the committed files of the shipped ZIP

The configuration is the entry `config_json` of weights.npz inside the ZIP (what `load_model` reads)."""
import argparse
import hashlib
import io
import json
import zipfile

import numpy as np


def read(path):
    z = zipfile.ZipFile(path)
    members = []
    for i in z.infolist():
        h = hashlib.sha256()
        with z.open(i) as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        members.append(dict(name=i.filename, bytes=i.file_size, sha256=h.hexdigest()))
    with np.load(io.BytesIO(z.read("weights.npz")), allow_pickle=False) as w:
        config = json.loads(str(w["config_json"]))
        n_arrays = len(w.files) - 1
    return members, config, json.loads(z.read("model_card.json")), n_arrays


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[pre + k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--write", default="")
    ap.add_argument("--against", default="")
    a = ap.parse_args()
    members, config, card, n_arrays = read(a.zip)
    h = hashlib.sha256()
    with open(a.zip, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    print(f"{a.zip}: sha256 {h.hexdigest()}, {len(members)} members, {n_arrays} arrays in weights.npz")
    for m in members:
        print(f"  {m['sha256']}  {m['bytes']:>11,}  {m['name']}")
    if a.write:
        json.dump(dict(zip_sha256=h.hexdigest(), members=members), open(a.write + ".members.json", "w"), indent=1)
        json.dump(config, open(a.write + ".config.json", "w"), indent=1)
        json.dump(card, open(a.write + ".model_card.json", "w"), indent=1)
        print("wrote", a.write + ".members.json, .config.json, .model_card.json")
    if a.against:
        ref_m = {m["name"]: m for m in json.load(open(a.against + ".members.json"))["members"]}
        for m in members:
            r = ref_m.get(m["name"])
            print(f"  member {m['name']}: " + ("not in the reference" if r is None else "byte-identical" if r["sha256"] == m["sha256"] else "differs"))
        fa, fb = flat(config), flat(json.load(open(a.against + ".config.json")))
        diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
        print(f"  configuration: {len(diff)} of {len(set(fa) | set(fb))} entries differ" + (":" if diff else ""))
        for k in diff:
            print(f"    {k}: {json.dumps(fa.get(k))[:110]}  |  reference {json.dumps(fb.get(k))[:110]}")
    elif not a.write:
        print(json.dumps(config, indent=1))


if __name__ == "__main__":
    main()
