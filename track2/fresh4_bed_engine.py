"""Learner bed (Dreyer 2023): the real replay engine of v28 / v29 for any number of classes.

The engine (track2/stack_v29_lib.engine = track2/insession_r18_engine.py with the v29 patches) writes the class count as the literal 3 in
array shapes, in the pseudo-count K0 = 3 (one per class) and in the uniform prior.  make_engine(nc) builds the same source with the same
v29 patches and replaces those literals by nc; nothing else changes.  For nc = 3 the result is the shipped engine (check(): identical
output on random inputs).  Not generalised: the teacher-coherence guard (it is left out on the bed).

    from track2 import cloud_replay as cr; cr.use_root(<a writable directory>)      # the replay modules address the repository by a fixed path
    from track2.fresh4_bed_engine import make_engine
"""
import inspect

import numpy as np

SUBS = [  # (old, new, number of occurrences in the patched source)
    ("K0 = 3.0\n", "K0 = float(NC)\n", 1),
    ("* (n / 3)", "* (n / NC)", 1),
    ("(n, 3)", "(n, NC)", None),
    ("len(CN), 3)", "len(CN), NC)", 1),
    ("K0 / 3 ", "K0 / NC ", None),
    ("np.full(3, 1 / 3)", "np.full(NC, 1 / NC)", 1),
    ("1.0 / (3.0 + t + 1)", "1.0 / (K0 + t + 1)", 1),
    ("np.full(3, np.log(1 / 3))", "np.full(NC, np.log(1 / NC))", 1),
    ("else np.zeros(3)", "else np.zeros(NC)", 1),
]
_CACHE = {}


def source():
    import track2.stack_v29_lib as L
    src = inspect.getsource(L._e18)
    for a, b in L._PATCHES:
        assert src.count(a) == 1, a[:60]
        src = src.replace(a, b)
    return src, L


def make_engine(nc=3):
    if nc not in _CACHE:
        src, L = source(); src = f"NC = {int(nc)}\n" + src
        for a, b, k in SUBS:
            assert src.count(a) >= 1 and (k is None or src.count(a) == k), (a, src.count(a))
            src = src.replace(a, b)
        import re
        left = [m.group(0) for m in re.finditer(r".{0,25}(?<![\w.\[\-])3(?![\w.\]]).{0,15}", src[src.index("K0 = "):]) if "t >= 3" not in m.group(0)]
        assert not left, left                                  # no class-count literal left in the engine body
        ns = {"_Guard": L._Guard, "_extra": L._extra, "_lamsel": L._lamsel, "__name__": f"track2.fresh4_bed_engine_nc{nc}"}
        exec(compile(src, f"insession_r18_engine(v29 patches, {nc} classes)", "exec"), ns); _CACHE[nc] = ns["engine"]
    return _CACHE[nc]


def random_input(n=70, nc=3, seed=0):
    r = np.random.default_rng(seed); y = r.integers(0, nc, n); G = {}
    for v, d in (("O", 60), ("D", 12), ("A", 40), ("E", 30), ("S", 20), ("osc", 50), ("sh", 30), ("slow", 20), ("Ok", 60), ("Dk", 12)):
        Z = r.normal(size=(n, d)) + 0.7 * np.eye(nc)[y] @ r.normal(size=(nc, d)); G[v] = Z @ Z.T
    sm = lambda a: np.exp(a) / np.exp(a).sum(1, keepdims=True)
    T = {k: sm(1.0 * np.eye(nc)[y] + r.normal(size=(n, nc))) for k in ("t3", "osc", "sh", "slow")}
    return dict(G=G, Galt={"O": G["O"] * 0.9, "D": G["D"] * 0.9, "E": G["E"] * 0.9}, nS=20, nD=12, p=sm(0.8 * np.eye(nc)[y] + r.normal(size=(n, nc))), gate=np.zeros(n), y=y, run=np.repeat(np.arange(n // 10 + 1), 10)[:n], teachers=T)


def v28_options():
    from track2.insession_r11_engine import V22
    from track2.insession_r16_lib import V27
    return dict(V27, spec={**V22, "O": (0.1, 0.375), "D": (0.3, 0.15), "Ok": (0.1, 0.375), "Dk": (0.3, 0.15)}, keep=("O", "D", "Ok", "Dk"))


def check():
    import track2.stack_v29_lib as L
    kw = v28_options(); worst = 0.0
    for seed in range(3):
        inp = random_input(seed=seed)
        for extra in ({}, {"sched": L.SCHED_B}, {"teachers": ["oracle"]}):
            a = L.engine(inp, **kw, **extra); b = make_engine(3)(inp, **kw, **extra)
            a = a[0] if isinstance(a, tuple) else a; b = b[0] if isinstance(b, tuple) else b; worst = max(worst, float(np.abs(np.asarray(a) - np.asarray(b)).max()))
    inp2 = random_input(nc=2, seed=5); o = make_engine(2)(inp2, **kw, sched=L.SCHED_B); o = o[0] if isinstance(o, tuple) else o
    return dict(max_abs_diff_nc3=worst, nc2_shape=list(np.asarray(o).shape), nc2_finite=bool(np.isfinite(o).all()), nc2_acc=float((np.asarray(o).argmax(1) == inp2["y"]).mean()), nc2_base_acc=float((inp2["p"].argmax(1) == inp2["y"]).mean()))


if __name__ == "__main__":
    import sys
    from track2 import cloud_replay as cr
    cr.use_root(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fresh4/root")
    print(check())
