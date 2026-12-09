"""The v7 leave-one-person-out reference every new Track 2 idea is scored against.

v7 = classical (10 views, v4 settings) + 0.25 * ShallowNet (8 seeds) + 0.25 * REVE-LoRA16 (3 seeds,
1 crop) + 0.25 * FBCNet (8 seeds), blended before causal class balancing (0.02 per session
stream), scored as the mean over subject x session x interface cells. LOSO = 66.6.

    from track2.v7_reference import v7_probs, evaluate
    P_ref = v7_probs()                       # (2655, 3), rows = proteus_windows_uv.npz
    evaluate(P_ref + 0.25 * P_new)           # -> dict(score, per_person, delta, n_up, adopt)

`evaluate` applies the fixed adoption rule: >= +1.0 over v7 with >= 7/10 people improved.
`evaluate(P, ref="v11")` scores against v11 instead (REVE-Base at 6 seeds x 3 crops; LOSO 66.83).
`v11_probs(prefix)` / `v12_probs(prefix)` read deep-probs-<prefix><name>.json instead (a rebuilt
LOSO run, `track2.reproduce loso --prefix <prefix>`), and `classical_npz` a rebuilt classical part.
Run as a script to print the reference.
"""

import numpy as np

from track2.deep_common import PEOPLE, classical, load, score
from track2.deep_round3 import P as _P, mean


def P(name, ep):
    p = _P(name, ep)
    assert p is not None, f"reports/track2/deep-probs-{name}.json (checkpoint {ep}) missing"
    return p


def _classical(classical_npz=None):
    return classical() if classical_npz is None else np.load(classical_npz)["P"]


def v7_probs():
    S8 = mean(P("shallow-ea", "120"), P("shallow-ea-s5", "120"), w=[3, 5])
    R = P("reve-lora16-e30-crops", "30c1")
    F8 = mean(P("fbcnet-ea", "120"), P("fbcnet-ea-s5", "120"), w=[3, 5])
    return classical() + 0.25 * S8 + 0.25 * R + 0.25 * F8


def v11_probs(prefix="", classical_npz=None):
    """v7 with REVE-Base at 6 seeds x 3 crops (the v11 packages)."""
    S8 = mean(P(prefix + "shallow-ea", "120"), P(prefix + "shallow-ea-s5", "120"), w=[3, 5])
    R6 = mean(P(prefix + "reve-lora16-e30-crops", "30"), P(prefix + "reve-lora16-s345", "30"))
    F8 = mean(P(prefix + "fbcnet-ea", "120"), P(prefix + "fbcnet-ea-s5", "120"), w=[3, 5])
    return _classical(classical_npz) + 0.25 * S8 + 0.25 * R6 + 0.25 * F8


def v12_probs(prefix="", classical_npz=None):
    """v11 + 0.25 x InceptionMI (6 seeds x 3 crops; the v12 packages). LOSO +0.54 over v11, 6/10 people up."""
    I6 = mean(P(prefix + "inceptionmi-ea", "120"), P(prefix + "inceptionmi-ea-s345", "120"))
    return v11_probs(prefix, classical_npz) + 0.25 * I6


_REF = {}


def evaluate(P_mix, ref="v7"):
    meta = load()[1]
    if ref not in _REF:
        _REF[ref] = score(meta, {"v7": v7_probs, "v11": v11_probs}[ref]())
    base, base_per = _REF[ref]
    s, per = score(meta, P_mix)
    n_up = sum(per[k] > base_per[k] for k in PEOPLE)
    return dict(score=round(s, 2), delta=round(s - base, 2), n_up=n_up,
                adopt=bool(s - base >= 1.0 and n_up >= 7),
                per_person={k: round(per[k], 1) for k in PEOPLE})


if __name__ == "__main__":
    meta = load()[1]
    s, per = score(meta, v7_probs())
    print(f"v7 LOSO {s:.2f}", {k: round(v, 1) for k, v in per.items()})
