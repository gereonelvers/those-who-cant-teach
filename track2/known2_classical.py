"""The classical part of the package (StreamModel.step up to the blend's classical term) on cached raw features, in
numpy, with switches for the recognised-people experiments (track2/known2_*.py).

With every switch off, classical_stream() reproduces the classical term of the recorded package runs
(blend - 0.25 * (S + F + I + R) of .cache/track2/known/<split>/stream/*.json) to the 5 decimals stored there:
`.venv/bin/python -m track2.known2_classical check`.
"""

import json
import sys

import numpy as np


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


class Classical:
    """Fitted classical part of one package (weights.npz)."""

    def __init__(self, W):
        self.W = {k: np.asarray(v) for k, v in W.items() if k != "config_json"}
        self.cfg = json.loads(str(W["config_json"]))
        self.views = list(self.cfg["views"])
        self.people = [str(p).split("/")[-1] for p in self.cfg["people"]]
        self.S = len(self.people)

    def lin(self, prefix, F):
        W = self.W
        Z = (F - W[f"{prefix}_mu"]) / W[f"{prefix}_sd"]
        return softmax(np.einsum("hd,hkd->hk", Z, W[f"{prefix}_coef"]) + W[f"{prefix}_b"])

    def stream(self, F, rows, sf_top=None, prior=None, person_prior=None, pp_gate=0.5, pp_mode="swap", group=None,
               heads_override=None, mean_hook=None, ret_extra=False, g_sf=None, sfrec=None, pp_src="router"):
        """One stream. F {view: (N, d)} raw features of all windows; rows: delivered order.
        sf_top: the deep person classifier's top person per window (pcond2_agree), None = no agreement gate.
        prior {view: (d,)}: start value of the running means (default: the package's population prior).
        person_prior {view: (S, d)}: per-person start values; once the router posterior of its top person exceeds
          pp_gate (and it agrees with sf_top if given), the population prior's remaining share in the running mean is
          replaced by that person's prior (pp_mode "swap"), in proportion to the posterior (pp_mode "soft": every
          window, share = posterior).
        group (n,) labels: ORACLE diagnostic, one running mean per group (e.g. the interface).
        heads_override {view: dict(mu, sd, coef, b)} with leading person axis: replaces the per-person heads.
        g_sf (n,): the deep person classifier's gate per window (recorded).
        sfrec dict(thr, nmin, route, known): recognition by the deep person classifier alone. Triggered at window t
          when the running mean of g_sf over the delivered windows exceeds thr and t >= nmin. Then (route) the
          classical part mixes in the head of the deep classifier's top person with g = w_max * max(router gate
          [if the router agrees], g_sf); (known) the gate handed to the in-session heads is max(router gate, g_sf)
          whether or not the router agrees.
        pp_src "router" | "sf": who names the person whose prior is swapped in ("sf": the deep classifier's top
          person once sfrec has triggered; needs sfrec).
        Returns p (n, K) classical term [, dict(post, g, known, trig)]."""
        c, W = self.cfg, self.W
        n_ = len(rows)
        out = np.empty((n_, 3))
        E = np.zeros(self.S)
        st = {}
        posts, gs = np.empty((n_, self.S)), np.empty(n_)
        known, trig = np.zeros(n_), np.zeros(n_, bool)
        gsum = 0.
        rb = None if c.get("router_bias") is None else np.asarray(c["router_bias"], np.float64)
        rv = c.get("router_view", "le")
        for i, r in enumerate(rows):
            key = None if group is None else group[i]
            if key not in st:
                st[key] = dict(n=0, mean={b: (W[f"{b}_prior"] if prior is None else prior[b]).astype(np.float64).copy()
                                          for b in self.views}, share=1., swapped=np.zeros(self.S))
            s = st[key]
            feats = {b: F[b][r].astype(np.float64) for b in self.views}
            x0 = (feats[rv] - W["router_mu"]) / W["router_sd"]
            lp = log_softmax(W["router_coef"] @ x0 + W["router_b"])
            if rb is not None:
                lp = lp + rb
            E = c["decay"] * E + lp
            post = softmax(E)
            top = int(post.argmax())
            tr = False
            if sfrec is not None:
                gsum += float(g_sf[i])
                tr = (gsum / (i + 1) > sfrec["thr"]) and i >= sfrec["nmin"]
            trig[i] = tr
            s["n"] += 1
            a = max(1. / (c["k0"] + s["n"]), c["min_step"])
            if person_prior is not None:
                # share of the start value still in the running mean BEFORE this window's update
                agree = sf_top is None or int(sf_top[i]) == top
                if pp_mode == "swap":
                    tgt = np.zeros(self.S)
                    if pp_src == "sf":
                        if tr:
                            tgt[int(sf_top[i])] = 1.
                    elif post[top] > pp_gate and agree:
                        tgt[top] = 1.
                else:
                    tgt = post * float(agree)
                d = tgt - s["swapped"]
                if np.abs(d).max() > 1e-12:
                    for b in self.views:
                        s["mean"][b] += s["share"] * (d @ (person_prior[b] - W[f"{b}_prior"]))
                    s["swapped"] = tgt
            heads = 0.
            for b in self.views:
                s["mean"][b] += a * (feats[b] - s["mean"][b])
                x = feats[b] - s["mean"][b]
                if mean_hook is not None:
                    x = mean_hook(b, i, r, x, feats[b], s)
                if heads_override is not None and b in heads_override:
                    H = heads_override[b]
                    Z = (x[None] - H["mu"]) / H["sd"]
                    heads = heads + softmax(np.einsum("hd,hkd->hk", Z, H["coef"]) + H["b"])
                else:
                    heads = heads + self.lin(f"{b}_head", np.broadcast_to(x, (self.S, x.size)))
            s["share"] *= (1. - a)
            heads = heads / len(self.views)
            g = c["w_max"] * np.clip((post.max() - c["g0"]) / (1. - c["g0"]), 0., 1.) ** c["g_pow"]
            kn = g / c["w_max"]
            ag = sf_top is None or int(sf_top[i]) == top
            if g_sf is not None:
                kn = max(kn, float(g_sf[i])) * float(ag)        # StreamModel._step_pcond2
            if c.get("pcond2_agree") and not ag:
                g = 0.
            mix = post @ heads
            if tr:
                if sfrec.get("route"):
                    g = c["w_max"] * max(g / c["w_max"], float(g_sf[i]))
                    if not ag:
                        mix = heads[int(sf_top[i])]
                if sfrec.get("known"):
                    kn = max(kn, float(g_sf[i]))
            out[i] = (1. - g) * heads.mean(0) + g * mix
            posts[i], gs[i], known[i] = post, g, kn
        return (out, dict(post=posts, g=gs, known=known, trig=trig)) if ret_extra else out


def check():
    from track2.known2_feats import load, weights
    from track2.known2_lib import branches, meta, seg_of, stream
    for split, variant in (("S1k2", "i-v26pe"), ("S1k3", "i-v26")):
        C = Classical(weights(split, variant))
        assert not C.cfg.get("w_pool"), "w_pool > 0 is not implemented here"
        F = load(split)
        for mode in ("chrono", "shuffle"):
            r = stream(split, variant, mode)
            p = r["passes"][0]
            rows = np.asarray(p["rows"])
            seg = seg_of(rows)
            ref = branches(p)["classical"]
            dmax = 0.
            for s in np.unique(seg):
                k = np.flatnonzero(seg == s)
                out = C.stream(F, rows[k], np.asarray(p["sf_top"])[k])
                dmax = max(dmax, float(np.abs(out - ref[k]).max()))
            print(split, variant, mode, "max |classical - recorded|", f"{dmax:.2e}")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
