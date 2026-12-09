"""Round 3: scaling the deep side. Scores every candidate against the fixed reference
classical + 0.25*ShallowNet8 + 0.25*REVE16(1 crop) (LOSO cell mean, causal balance 0.02).
Adoption rule: >= +1.0 over the reference with >= 7/10 people improved, branch weights in {0.25, 0.5}.

  .venv/bin/python -m track2.deep_round3   -> reports/track2/deep-round3.json + markdown table on stdout
"""

import itertools
import json

import numpy as np

from track2.deep_common import ROOT, PEOPLE, load, score, classical

W = (0.25, 0.5)


def P(name, ep):
    p = ROOT / f"reports/track2/deep-probs-{name}.json"
    if not p.exists():
        return None
    d = json.load(open(p))["P"]
    return np.array(d[ep]) if ep in d else None


def mean(*ps, w=None):
    ps = [p for p in ps if p is not None]
    w = w or [1] * len(ps)
    return sum(wi * p for wi, p in zip(w, ps)) / sum(w)


def main():
    X, meta, _, _ = load()
    Pc = classical()
    S8 = mean(P("shallow-ea", "120"), P("shallow-ea-s5", "120"), w=[3, 5])
    R3c1 = P("reve-lora16-e30-crops", "30c1")
    ref_P = Pc + 0.25 * S8 + 0.25 * R3c1
    ref, ref_per = score(meta, ref_P)
    rows = []

    def add(group, name, Pmix, weights):
        s, per = score(meta, Pmix)
        n_up = sum(per[k] > ref_per[k] for k in PEOPLE)
        rows.append(dict(group=group, candidate=name, weights=weights, score=round(s, 2),
                         delta=round(s - ref, 2), n_up=n_up, adopt=bool(s - ref >= 1.0 and n_up >= 7),
                         per={k: round(per[k], 1) for k in PEOPLE}))

    # 1. variance reduction
    S16 = mean(S8, P("shallow-ea-s8", "120"))
    R6c1 = mean(R3c1, P("reve-lora16-s345", "30c1"))
    R6c3 = mean(P("reve-lora16-e30-crops", "30"), P("reve-lora16-s345", "30"))
    S_opts = {"S8": S8, "S16": S16}
    R_opts = {"R16x3 1crop": R3c1, "R16x6 1crop": R6c1, "R16x6 3crop": R6c3}
    for (sn, Sx), (rn, Rx) in itertools.product(S_opts.items(), R_opts.items()):
        for ws, wr in itertools.product(W, W):
            add("1 variance", f"{sn} + {rn}", Pc + ws * Sx + wr * Rx, f"S {ws}, R {wr}")

    # 2. third branch on top of the current two (and as replacement for ShallowNet)
    third = {"ShallowNet-CAR x8": P("shallow-car", "120"), "EEGConformer": P("conformer-ea", "120"),
             "FBCNet": P("fbcnet-ea", "120"), "EEGInceptionMI": P("inceptionmi-ea", "120"),
             "TSception": P("tsception-ea", "120"), "IFNet": P("ifnet-ea", "120")}
    for tn, T in third.items():
        if T is None:
            continue
        a, _ = score(meta, T)
        add("2 third", f"{tn} alone", T, "-")
        for wt in W:
            add("2 third", f"ref + {tn}", ref_P + wt * T, f"S 0.25, R 0.25, T {wt}")
        for ws, wr, wt in itertools.product(W, W, W):
            if (ws, wr) != (0.25, 0.25):
                add("2 third", f"ref-grid + {tn}", Pc + ws * S8 + wr * R3c1 + wt * T, f"S {ws}, R {wr}, T {wt}")

    # 3. REVE variants replacing REVE16x3
    for vn, key in [("REVE LoRA32", "reve-lora32"), ("REVE-CAR LoRA16", "reve-car-lora16"),
                    ("REVE full FT", "reve-full")]:
        for crop, ep in (("1crop", "30c1"), ("3crop", "30")):
            V = P(key, ep)
            if V is None:
                continue
            add("3 reve", f"{vn} {crop} alone", V, "-")
            for ws, wr in itertools.product(W, W):
                add("3 reve", f"S8 + {vn} {crop}", Pc + ws * S8 + wr * V, f"S {ws}, R {wr}")
            for wv in W:
                add("3 reve", f"ref + {vn} {crop}", ref_P + wv * V, f"S 0.25, R 0.25, V {wv}")

    # 4. combined: FBCNet (all seeds) / InceptionMI on top of the variance-reduced pair
    FB = mean(P("fbcnet-ea", "120"), P("fbcnet-ea-s5", "120"),
              w=[3, 5] if P("fbcnet-ea-s5", "120") is not None else None)
    IM = mean(P("inceptionmi-ea", "120"), P("inceptionmi-ea-s345", "120"))
    n_fb = 8 if P("fbcnet-ea-s5", "120") is not None else 3
    n_im = 6 if P("inceptionmi-ea-s345", "120") is not None else 3
    if P("fbcnet-ea-s5", "120") is not None:
        add("4 combined", "FBCNet x5 (seeds 3-7) alone", P("fbcnet-ea-s5", "120"), "-")
        for wt in W:
            add("4 combined", "ref + FBCNet x5 (seeds 3-7)", ref_P + wt * P("fbcnet-ea-s5", "120"), f"S 0.25, R 0.25, T {wt}")
    add("4 combined", f"FBCNet x{n_fb} alone", FB, "-")
    bases = {"S8 + R16x3 1crop": (S8, R3c1), "S16 + R16x6 1crop": (S16, R6c1), "S16 + R16x6 3crop": (S16, R6c3)}
    for (bn, (Sx, Rx)), (ws, wr), wf in itertools.product(bases.items(), [(0.25, 0.25), (0.5, 0.5)], W):
        add("4 combined", f"{bn} + FBCNet x{n_fb}", Pc + ws * Sx + wr * Rx + wf * FB, f"S {ws}, R {wr}, FB {wf}")
        add("4 combined", f"{bn} + FBCNet x{n_fb} + InceptionMI x{n_im}", Pc + ws * Sx + wr * Rx + wf * FB + 0.25 * IM,
            f"S {ws}, R {wr}, FB {wf}, IM 0.25")

    out = dict(reference=dict(name="classical + 0.25 S8 + 0.25 R16x3(1 crop)", score=round(ref, 2),
                              per={k: round(ref_per[k], 1) for k in PEOPLE}),
               rule="adopt if delta >= +1.0 and >= 7/10 people improved over the reference",
               rows=rows)
    json.dump(out, open(ROOT / "reports/track2/deep-round3.json", "w"), indent=1)
    print(f"reference {ref:.2f} " + " ".join(f"{k}:{ref_per[k]:.0f}" for k in PEOPLE))
    print("| group | candidate | weights | LOSO | delta | up | " + " | ".join(PEOPLE) + " |")
    for r in rows:
        print(f"| {r['group']} | {r['candidate']} | {r['weights']} | {r['score']:.1f} | {r['delta']:+.1f} | "
              f"{r['n_up']}/10{' **adopt**' if r['adopt'] else ''} | " + " | ".join(f"{r['per'][k]:.0f}" for k in PEOPLE) + " |")


if __name__ == "__main__":
    main()
