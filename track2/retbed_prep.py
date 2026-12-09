"""Returning-person bed, follow-up 2: the ADAPTIVE recognition gate as a hook of the cloud replay (track2/cloud_replay.py, option "prep").

    {"prep": "track2.retbed_prep:A=<lo>,<hi>,<gmin>,<t_min>[,<c>];F=new;P=new.fused;E=1;S=1"}

Everything after the A term is handed to track2/fresh4_hard_prep (the full v29k composition); then, per session of the pass,
    g_t   = clip((running mean of the recorded raw gate - gate_lo) / gate_width, 0, 1)        the heads' gate as the engine forms it
    d_t   = running agreement of the (substituted, i.e. v29k's) teacher's three streams          track2/retbed_lib.coherence
    g'_t  = g_t (1 - (1 - gmin) clip((d_t - c / sqrt(t + 1) - lo) / (hi - lo), 0, 1)),  the clip term 0 for t < t_min
and the session's raw gate is replaced by the sequence whose running mean is g' (gate_lo 0, gate_width 1), so that the unchanged engine
uses g' wherever it used g.  A stream with g = 0 throughout (every unrecognised stream) keeps g' = 0: nothing changes for it."""
import numpy as np


def make(spec):
    terms = spec.split(";"); a = [x for x in terms if x.startswith("A=")]; rest = ";".join(x for x in terms if not x.startswith("A="))
    from track2 import fresh4_hard_prep as H
    inner = H.make(rest); form = None
    if a:
        v = [float(x) for x in a[0][2:].split(",")]; form = dict(lo=v[0], hi=v[1], gmin=v[2], t_min=int(v[3]), c=v[4] if len(v) > 4 else 0.0)

    def prep(sessions, kw, fold, mode, seed):
        sessions, kw = inner(sessions, kw, fold, mode, seed)
        if form is None: return sessions, kw
        from track2.retbed_lib import adaptive_gate, coherence
        lo, wd = float(kw["gate_lo"]), float(kw["gate_width"]); out = []
        for s in sessions:
            gate = np.asarray(s["gate"], float); n = len(gate); g = np.clip((np.cumsum(gate) / np.arange(1, n + 1) - lo) / wd, 0, 1)
            d = coherence(np.stack([np.asarray(s["teachers"][k], float) for k in ("osc", "sh", "slow")], 1), 3); g2, raw = adaptive_gate(d, g, form); out.append(dict(s, gate=raw))
        return out, dict(kw, gate_lo=0.0, gate_width=1.0)
    return prep


def __getattr__(name):
    if name.startswith("__"): raise AttributeError(name)
    return make(name)
