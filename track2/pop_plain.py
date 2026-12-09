"""Plain-torch inference of the population decoder "tri3" (track2/pop_net.py): numpy + torch only.

  export(src_dir, dst_path)   final-fit blobs (track2/pop_modal.py, fold "ALL" or "EXCL:..": cfg, seeds, EA prior,
                              one state dict per seed) -> one file holding only tensors
  PopBranch(path, device)     .reset_state(); .step(x_aligned) -> {"osc", "sh", "slow", "fused"}: class
                              probabilities (3,) of ONE window, mean over the seeds
  verify(...)                 streams real windows through PopBranch and through the training modules
  timing(...)                 ms per window

Input convention. x_aligned is the (41, 480) microvolt window multiplied by the causal per-session
EA whitener, with its channel means NOT removed:

    xd = x - x.mean(-1); S += xd xd' / 480; n += 1; x_aligned = inv_sqrt(S / n) @ x        (S, n start at k0 * prior, k0)

i.e. the matrix of the package's StreamModel.deep_align applied to the raw window instead of the
demeaned one (deep_align(x) = x_aligned - x_aligned.mean(-1)). CausalEA below is that computation;
PopBranch.step_raw(x) runs it with the exported prior ("ea_prior": mean covariance of the demeaned
training windows of the final fit, float64; "ea_k0").

What the network does with one window (all seeds in one pass; S seeds):
  osc   rfft -> nine band masks -> irfft (9, 41, 480); per band and seed 32 spatial filters (BatchNorm
        folded in) -> SiLU -> crops [o, o + 440), o = 0, 20, 40 -> variance over 4 segments of 110 ->
        log(clamp(1e-6, 1e6)) -> linear head; logits averaged over the crops.
  sh    window minus its channel means -> one 13-tap convolution 41 -> 40 per seed (the temporal and
        the spatial convolution of training merged, BatchNorm folded in) on the full window; per crop
        the outputs [o, o + 428) -> square -> mean pooling 36 / stride 7 -> log(clamp min 1e-6) ->
        linear head; logits averaged over the crops.
  slow  rfft -> low-pass mask (DC kept) -> irfft -> every 6th sample (80) -> 16 spatial filters per
        seed (BatchNorm folded in) -> mean pooling 2 -> linear head.
  fused per seed (p_osc + p_sh + 0.5 p_slow) / 2.5 with p = softmax(logits); then the mean over seeds.

File format (torch.save of a dict of tensors, fp32 unless noted; loads with weights_only=True):
  fb (9, 241), lp (241,)                     band-pass and low-pass magnitudes on the rfft grid of 480 samples
  osc_w (9, S*32, 41), osc_b (S, 288)        filters of band b, seed s in rows s*32 .. s*32+31
  osc_head_w (S, 3, 1152), osc_head_b (S, 3) features ordered [filter (band-major), segment]
  sh_w (S*40, 41, 13), sh_b (S*40,), sh_head_w (S, 3, 2280), sh_head_b (S, 3)      features [filter, time]
  slow_w (S, 16, 41), slow_b (S, 16), slow_head_w (S, 3, 640), slow_head_b (S, 3)  features [filter, time]
  stream_w (3,) = weights of osc, sh, slow in the fusion; offsets (3,) int64; seeds (S,) int64
  ea_prior (41, 41) float64; ea_k0 () float64

  .venv/bin/python -m track2.pop_plain export artifacts/track2/pop/final artifacts/track2/pop/pop-tri3-plain.pt
  .venv/bin/python -m track2.pop_plain verify artifacts/track2/pop/pop-tri3-plain.pt artifacts/track2/pop/final
  .venv/bin/python -m track2.pop_plain timing artifacts/track2/pop/pop-tri3-plain.pt
  modal run track2/pop_modal.py::plain            # the same on an A10G and on one CPU thread
"""

import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

T, CROP, SEG, STEP = 480, 440, 4, 6
BN_EPS = 1e-5


# ------------------------------------------------------------------ causal EA (the package's arithmetic)
def _inv_sqrt(R, eps=1e-3):
    R = R + eps * np.trace(R) / len(R) * np.eye(len(R))
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


class CausalEA:
    """Running Euclidean alignment of one session stream, as StreamModel.deep_align / reset_state in
    track2/proteus_submission.py, but returning the whitened window WITH its channel means."""

    def __init__(self, prior, k0=2.0):
        self.prior, self.k0 = np.asarray(prior, np.float64), float(k0)
        self.reset()

    def reset(self):
        self.S, self.n = self.k0 * self.prior, self.k0

    def whitener(self, x):
        """Update the state with the raw window x (41, 480) and return the whitening matrix."""
        xd = x - x.mean(-1, keepdims=True)
        self.S = self.S + xd @ xd.T / xd.shape[-1]
        self.n += 1
        return _inv_sqrt(self.S / self.n)

    def step(self, x):
        return (self.whitener(x) @ x).astype(np.float32)


# ------------------------------------------------------------------ export
def export(src_dir, dst_path):
    """Final-fit blobs <src_dir>/*.pt -> one plain file; seeds sorted. Returns a small summary."""
    blobs = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(glob.glob(os.path.join(src_dir, "*.pt")))]
    assert blobs, f"no blobs in {src_dir}"
    cfg, prior = blobs[0]["cfg"], np.asarray(blobs[0]["prior"], np.float64)
    pairs = []
    for b in blobs:
        assert b["cfg"] == cfg and b["fold"] == blobs[0]["fold"] and np.allclose(b["prior"], prior, rtol=0, atol=1e-12)
        pairs += list(zip(b["seeds"], b["states"]))
    pairs.sort(key=lambda t: t[0])
    seeds = [s for s, _ in pairs]
    assert len(set(seeds)) == len(seeds)
    assert cfg["streams"] == "osc+sh+slow" and cfg["fusion"] == "mean" and cfg["dc"] and cfg["slow_d"] == 0 \
        and cfg["slow_jit"] == 0 and cfg["slow_pool"] == 2, "export is written for the tri3 architecture"
    st = [{k: v.double() for k, v in s.items()} for _, s in pairs]

    def bn(s, name):  # eval BatchNorm as y = scale * x + shift
        scale = s[f"{name}.weight"] / torch.sqrt(s[f"{name}.running_var"] + BN_EPS)
        return scale, s[f"{name}.bias"] - s[f"{name}.running_mean"] * scale

    osc_w, osc_b, sh_w, sh_b, slow_w, slow_b = [], [], [], [], [], []
    for s in st:
        a, c = bn(s, "o_bn")
        osc_w.append(s["o_spat.weight"][:, 0, :, 0] * a[:, None])                    # (288, 41)
        osc_b.append(s["o_spat.bias"] * a + c)
        a, c = bn(s, "h_bn")
        wt, bt, ws = s["h_time.weight"][:, 0, 0, :], s["h_time.bias"], s["h_spat.weight"][:, :, :, 0]  # (40,13) (40,) (40,40,41)
        sh_w.append(torch.einsum("ofc,fk->ock", ws, wt) * a[:, None, None])        # (40, 41, 13)
        sh_b.append(torch.einsum("ofc,f->o", ws, bt) * a + c)
        a, c = bn(s, "s_bn1")
        slow_w.append(s["s_spat.weight"][:, :, 0] * a[:, None])                      # (16, 41)
        slow_b.append(c)
    S, nb = len(st), st[0]["fb"].shape[0]
    m = osc_w[0].shape[0] // nb
    ow = torch.stack(osc_w).reshape(S, nb, m, -1).permute(1, 0, 2, 3).reshape(nb, S * m, -1)  # (9, S*32, 41)
    w = cfg.get("stream_w") or {}
    out = dict(
        fb=st[0]["fb"], lp=st[0]["lp"], osc_w=ow, osc_b=torch.stack(osc_b),
        osc_head_w=torch.stack([s["heads.osc.weight"][:3] for s in st]), osc_head_b=torch.stack([s["heads.osc.bias"][:3] for s in st]),
        sh_w=torch.cat(sh_w), sh_b=torch.cat(sh_b),
        sh_head_w=torch.stack([s["heads.sh.weight"][:3] for s in st]), sh_head_b=torch.stack([s["heads.sh.bias"][:3] for s in st]),
        slow_w=torch.stack(slow_w), slow_b=torch.stack(slow_b),
        slow_head_w=torch.stack([s["heads.slow.weight"][:3] for s in st]), slow_head_b=torch.stack([s["heads.slow.bias"][:3] for s in st]),
        stream_w=torch.tensor([w.get("osc", 1.0), w.get("sh", 1.0), w.get("slow", 1.0)]),
    )
    out = {k: v.float().contiguous() for k, v in out.items()}
    out.update(offsets=torch.tensor([0, 20, 40]), seeds=torch.tensor(seeds), ea_prior=torch.tensor(prior),
               ea_k0=torch.tensor(float(blobs[0]["k0"]), dtype=torch.float64))
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    torch.save(out, dst_path)
    return dict(seeds=seeds, people=blobs[0]["people"], fold=blobs[0]["fold"], bytes=os.path.getsize(dst_path),
                tensors={k: list(v.shape) for k, v in out.items()})


# ------------------------------------------------------------------ inference
class PopBranch:
    """tri3 seed ensemble on one window at a time. step(x_aligned) expects the EA-whitened window with
    its channel means kept (see the module docstring); step_raw(x) does the causal EA itself."""

    def __init__(self, path, device="cpu"):
        b = torch.load(path, map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.seeds = b["seeds"].tolist()
        self.offsets = b["offsets"].tolist()
        self.ea = CausalEA(b["ea_prior"].numpy(), float(b["ea_k0"]))
        for k, v in b.items():
            if v.dtype == torch.float32:
                setattr(self, k, v.to(self.device))
        self.S = len(self.seeds)
        self.wsum = float(self.stream_w.sum())

    def reset_state(self):
        """New session stream: resets the causal EA used by step_raw (step itself is stateless)."""
        self.ea.reset()

    def step_raw(self, x):
        """x: raw (41, 480) microvolt window of the current stream."""
        return self.step(self.ea.step(np.asarray(x)))

    def step_features(self, x_aligned):
        """step() plus the inputs of the stream heads (crop means), seeds concatenated in seed order:
        feats = {"osc": (S * 1152,), "sh": (S * 2280,), "slow": (S * 640,)} float32. These are the views a
        teacher-side in-session head needs (track2/pop_teacher.self_refine); per seed they equal the dumps
        of track2/pop_net.stream_features, with the BatchNorm folded into the filters."""
        return self.step(x_aligned, _feats=True)

    @torch.inference_mode()
    def step(self, x_aligned, _feats=False):
        S = self.S
        x = torch.as_tensor(np.asarray(x_aligned, np.float32), device=self.device)       # (41, 480)
        Xf = torch.fft.rfft(x, dim=-1)
        # osc
        xb = torch.fft.irfft(Xf[None] * self.fb[:, None, :], n=T, dim=-1)                 # (9, 41, 480)
        h = torch.bmm(self.osc_w, xb)                                                     # (9, S*32, 480)
        nb, m = h.shape[0], h.shape[1] // S
        h = h.reshape(nb, S, m, T).permute(1, 0, 2, 3).reshape(S, nb * m, T) + self.osc_b[:, :, None]
        h = F.silu(h)
        hc = torch.stack([h[:, :, o:o + CROP] for o in self.offsets])                     # (3, S, 288, 440)
        f = torch.log(torch.clamp(hc.reshape(len(self.offsets), S, nb * m, SEG, CROP // SEG).var(-1), 1e-6, 1e6))
        f_osc = f.reshape(len(self.offsets), S, -1).mean(0)
        z_osc = (torch.einsum("csf,skf->csk", f.reshape(len(self.offsets), S, -1), self.osc_head_w)).mean(0) + self.osc_head_b
        # sh
        x0 = x - x.mean(-1, keepdim=True)
        g = F.conv1d(x0[None], self.sh_w, self.sh_b)[0]                                   # (S*40, 468)
        L = CROP - self.sh_w.shape[-1] + 1
        gc = torch.stack([g[:, o:o + L] for o in self.offsets])                           # (3, S*40, 428)
        f = torch.log(torch.clamp(F.avg_pool1d(gc * gc, 36, 7), min=1e-6))                # (3, S*40, 57)
        f_sh = f.reshape(len(self.offsets), S, -1).mean(0)
        z_sh = torch.einsum("csf,skf->csk", f.reshape(len(self.offsets), S, -1), self.sh_head_w).mean(0) + self.sh_head_b
        # slow
        xs = torch.fft.irfft(Xf * self.lp, n=T, dim=-1)[:, ::STEP]                        # (41, 80)
        f = F.avg_pool1d(torch.matmul(self.slow_w, xs) + self.slow_b[:, :, None], 2)      # (S, 16, 40)
        z_slow = torch.einsum("sf,skf->sk", f.reshape(S, -1), self.slow_head_w) + self.slow_head_b
        p = [torch.softmax(z, -1) for z in (z_osc, z_sh, z_slow)]
        fused = sum(w * q for w, q in zip(self.stream_w, p)) / self.wsum
        out = torch.stack([q.mean(0) for q in p] + [fused.mean(0)]).cpu().numpy()
        probs = dict(osc=out[0], sh=out[1], slow=out[2], fused=out[3])
        if _feats:
            return probs, dict(osc=f_osc.flatten().cpu().numpy(), sh=f_sh.flatten().cpu().numpy(), slow=f.reshape(S, -1).flatten().cpu().numpy())
        return probs


# ------------------------------------------------------------------ verification against the training modules
def verify(plain_path, src_dir, data_path=None, device="cpu", streams=(("P04", "2"), ("P09", "1")), n_max=None):
    """Each stream is replayed one window at a time (worker order): CausalEA -> PopBranch.step, against
    track2.pop_net.PopNet with the trained state dicts and pop_net.predict on the same aligned windows.
    Also compares CausalEA with the training-time alignment (pop_net.prepare_full with the prior of the
    fit's training people, which is how the fit was aligned), and the probabilities end to end against
    that alignment."""
    from track2.deep_common import load, order_key, seg_session
    from track2.pop_net import PopNet, predict, prepare_full
    X, meta, _, _ = load(data_path) if data_path else load()
    blobs = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(glob.glob(os.path.join(src_dir, "*.pt")))]
    pairs = sorted(((s, st) for b in blobs for s, st in zip(b["seeds"], b["states"])), key=lambda t: t[0])
    cfg = blobs[0]["cfg"]
    nets = []
    for _, st in pairs:
        net = PopNet(cfg, X.shape[1], st["heads.osc.weight"].shape[0])
        net.load_state_dict(st)
        nets.append(net.to(device).eval())
    br = PopBranch(plain_path, device)
    assert br.seeds == [s for s, _ in pairs]
    train_rows = np.flatnonzero(np.isin(meta["subject"], blobs[0]["people"]))   # all rows for the all-people fit
    A_train, prior = prepare_full(X, meta, train_rows, float(blobs[0]["k0"]))
    o, seg = order_key(meta), seg_session(meta)
    res = dict(device=device, seeds=br.seeds, prior_max_abs_diff_file_vs_recomputed=float(np.abs(prior - br.ea.prior).max()),
               streams={})
    keys = ("osc", "sh", "slow", "fused")
    for subj, ses in streams:
        rows = o[seg[o] == f"{subj}|{ses}"][:n_max]
        br.reset_state()
        ea32 = CausalEA(br.ea.prior, br.ea.k0)   # the same with float32 window covariances, as a float32 caller would get
        A, P, d32, dp32 = [], [], 0.0, 0.0
        for r in rows:
            xa = br.ea.step(X[r].astype(np.float64))   # float64 window, as the package casts it
            x32 = ea32.step(X[r])
            d32 = max(d32, float(np.abs(x32 - xa).max()))
            A.append(xa)
            P.append(br.step(xa))
            dp32 = max(dp32, float(np.abs(br.step(x32)["fused"] - P[-1]["fused"]).max()))
        A = np.stack(A)
        ref = {k: 0.0 for k in keys}
        ref_train = {k: 0.0 for k in keys}
        for net in nets:
            for src, acc in ((A, ref), (A_train[rows], ref_train)):
                p = predict(net, src, device)
                for k in keys:
                    acc[k] = acc[k] + p["all" if k == "fused" else k] / len(nets)
        mine = {k: np.stack([q[k] for q in P]) for k in keys}
        res["streams"][f"{subj}|{ses}"] = dict(
            n=len(rows),
            max_abs_dprob={k: float(np.abs(mine[k] - ref[k]).max()) for k in keys},
            argmax_agreement={k: float((mine[k].argmax(1) == ref[k].argmax(1)).mean()) for k in keys},
            ea_max_abs_diff_vs_training_alignment=float(np.abs(A - A_train[rows]).max()),
            ea_max_abs_diff_float32_covariance=d32, fused_max_abs_dprob_float32_covariance=dp32,
            aligned_rms=float(np.sqrt((A ** 2).mean())),
            max_abs_dprob_vs_training_alignment={k: float(np.abs(mine[k] - ref_train[k]).max()) for k in keys},
            accuracy_in_sample=float((mine["fused"].argmax(1) == meta["y"][rows]).mean()))
    return res


def timing(plain_path, device="cpu", n=100):
    """ms per window for the whole seed ensemble: step (aligned input) and step_raw (with the causal EA)."""
    br = PopBranch(plain_path, device)
    rng = np.random.default_rng(0)
    X = (rng.standard_normal((n + 10, 41, T)) * 20).astype(np.float32)
    out = dict(device=device, n_seeds=br.S, threads=torch.get_num_threads())
    for name, fn, pre in (("step_ms", br.step, lambda x: br.ea.step(x)), ("step_raw_ms", br.step_raw, lambda x: x)):
        br.reset_state()
        xs = [pre(x) for x in X]
        for x in xs[:10]:
            fn(x)
        if br.device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for x in xs[10:]:
            fn(x)   # returns numpy: the GPU work is finished when it returns
        out[name] = round((time.perf_counter() - t) / n * 1e3, 3)
    return out


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "verify", "timing"))
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.cmd == "export":
        r = export(args.a, args.b)
    elif args.cmd == "verify":
        r = verify(args.a, args.b, device=args.device)
    else:
        r = timing(args.a, args.device)
    print(json.dumps(r, indent=1))
