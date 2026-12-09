"""Standalone night pipeline: streaming reference implementation (the thing a port is tested against).

    ref = NightRef(blob, prm, device)      blob: see build_blob(); prm: the learner's settings (PORT_PRM or FULL_PRM)
    ref.reset()                            start of a stream
    p = ref.step(x)                        x: one window, float array (41, 480), microvolts, PROTEUS channel order;
                                           returns the three class probabilities (hand MI, subtraction, word) at once

step() never sees a later window: the answer for window t is a function of windows 0..t only. The learner inside is the
same generator as the stored-stream simulation (track2/night_stream._h_gen); only its inputs are computed live here:
  1. x - channel means; C_t = x x' / 480; R_t = (k0 * prior + sum_{i<=t} C_i) / (k0 + t + 1); W_t = (R_t + eps * tr(R_t)/41 * I)^(-1/2)
  2. every encoder embeds W_t x  -> e1[t];  when the buffer reaches a size in CK the whole buffer is re-embedded with W_t
  3. classical views of the window (track2/night_feats.views), only those the settings name
  4. one step of the learner.
Launcher side: modal run track2/night_modal.py::ref_main (equivalence with the stored simulation, and ms per window).
"""
import json
import os
import time

import numpy as np

CK = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160]
# settings: track2/night_port_cfg.json (full_prm = the full stage-1 pipeline F; port_prm = encoders + the in-session
# read-out on their embeddings, the port candidate M3)
_CFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "night_port_cfg.json")))
FULL_PRM, PORT_PRM, ENC_CFG = _CFG["full_prm"], _CFG["port_prm"], _CFG["enc_cfg"]


def _mods():
    try:
        import night_core as NC
        import night_feats as NF
        import night_stream as NS
    except ImportError:
        from track2 import night_core as NC, night_feats as NF, night_stream as NS
    return NC, NF, NS


def build_blob(run_dir, static_path, fold, seeds, enc_cfg):
    """Everything the stream needs for one fold, as plain arrays: encoder weights, heads, alignment prior, linear read-outs."""
    import torch
    blob = dict(fold=fold, enc_cfg=dict(enc_cfg), enc=[], head_w=[], head_b=[], eps=float(enc_cfg.get("eps", 1e-3)), k0=float(enc_cfg.get("k0", 1.0)))
    for s in seeds:
        sd = torch.load(f"{run_dir}/{fold}_s{s}.pt", map_location="cpu")
        z = np.load(f"{run_dir}/{fold}_s{s}.npz")
        blob["enc"].append({k: v.numpy() for k, v in sd.items()})
        blob["head_w"].append(z["head_w"])
        blob["head_b"].append(z["head_b"])
        blob["prior"] = z["prior"]
    st = np.load(static_path)
    blob["statics"] = {k: st[k] for k in st.files if k.split("/")[1] == fold and k.split("/")[0] in ("dc", "bpt_1")}
    return blob


class NightRef:
    def __init__(self, blob, prm, device="cpu", tmax=400):
        import torch
        NC, NF, NS = _mods()
        self.NF, self.NS, self.torch = NF, NS, torch
        self.dev, self.tmax, self.blob = device, tmax, blob
        self.prm = dict(prm, _fold=blob["fold"])
        self.nets = []
        for sd in blob["enc"]:
            net = NC.build_net(blob["enc_cfg"])
            net.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items()})
            self.nets.append(net.to(device).eval())
        self.prior = torch.as_tensor(blob["prior"], dtype=torch.float64, device=device)
        self.inv_sqrt = NC.inv_sqrt
        p = self.prm
        names = set(p.get("views", [])) | set(p.get("gviews", []) if p.get("gw", 0) else []) | {k[:-2] if k.endswith("_1") else k for k in p.get("cviews", [])}
        self.vnames = {k for k in names if k not in ("emb", "pemb")} | ({"state"} if p.get("gb", 0) else set())
        self.t_feat = self.t_enc = self.t_learn = 0.0

    def reset(self):
        torch = self.torch
        T, D = self.tmax, self.nets[0].head.in_features
        self.t = 0
        self.X = torch.zeros((T, 41, 480), dtype=torch.float32, device=self.dev)
        self.cum = torch.zeros((41, 41), dtype=torch.float64, device=self.dev)
        self.views = [{"live/e1": np.zeros((T, D), np.float32), "head_w": w, "head_b": b} for w, b in zip(self.blob["head_w"], self.blob["head_b"])]
        self.F = {}
        self.live = dict(T=T, F=self.F, statics=self.blob["statics"], Pst=np.zeros((T, 3)), Pad=np.zeros((T, 3)))
        self.gen = self.NS._h_gen(self.views, "live", self.prm, live=self.live)

    def step(self, x):
        torch = self.torch
        t, n = self.t, self.t + 1
        t0 = time.perf_counter()
        if self.vnames:
            f = self.NF.views(np.asarray(x, np.float64)[None], extras=False, only=self.vnames)
            for k in self.vnames:
                if k not in self.F:
                    self.F[k] = np.zeros((self.tmax, f[k].shape[1]), np.float64 if k == "state" else np.float32)
                self.F[k][t] = f[k][0]
        t1 = time.perf_counter()
        with torch.inference_mode():
            xt = torch.as_tensor(np.asarray(x, np.float32), device=self.dev)
            xt = xt - xt.mean(-1, keepdim=True)
            self.X[t] = xt
            self.cum += (xt @ xt.T / xt.shape[-1]).double()
            W = self.inv_sqrt((self.blob["k0"] * self.prior + self.cum) / (self.blob["k0"] + n), self.blob["eps"]).float()
            for net, v in zip(self.nets, self.views):
                v["live/e1"][t] = net((W @ xt)[None])[0][0].cpu().numpy()
                if n in CK:
                    v[f"live/ck{n}"] = net(W @ self.X[:n])[0].cpu().numpy()
            if self.dev != "cpu":
                torch.cuda.synchronize()
        t2 = time.perf_counter()
        next(self.gen)
        t3 = time.perf_counter()
        self.t_feat += t1 - t0
        self.t_enc += t2 - t1
        self.t_learn += t3 - t2
        self.t = n
        return self.live["Pad"][t].copy()


def run_stream(blob, prm, X, device="cpu"):
    """Fixed inputs -> fixed outputs: X (T, 41, 480) in delivery order -> probabilities (T, 3) and seconds per window."""
    ref = NightRef(blob, prm, device)
    ref.reset()
    P, dt = np.zeros((len(X), 3)), np.zeros(len(X))
    for t in range(len(X)):
        t0 = time.perf_counter()
        P[t] = ref.step(X[t])
        dt[t] = time.perf_counter() - t0
    return P, dt, dict(feat=ref.t_feat, enc=ref.t_enc, learn=ref.t_learn)
