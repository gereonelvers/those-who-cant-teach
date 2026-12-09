"""Run-type study, candidate teacher for the package: the re-coloured tri3 trained on ALL ten people with a refitted read-out folded into
the head layers, as one plain export that the package's PopBranch reads unchanged.

  1. fetch     the all-people fits (cfg rt = {recol: 0.5}, seeds 0-11; track2/runtype_modal.py::main --folds ALL) from the volume
               pnpl-track2-pop /runs/rt-recol-s{0,3,6,9}/ALL.pt  -> artifacts/track2/pop-recol/raw/
  2. features  the plain export of those fits (network read-out) run over every released window, each session in recording order with the
               export's own causal alignment: the inputs of the three read-out layers per seed
  3. refit     per seed and stream a linear read-out on the standardised features (cross-entropy, label smoothing 0.1, people weighted equally,
               L2 0.1 / 0.01 / 1.0 for osc / sh / slow: _fit below (the lines of track2/pop_t2_heads._fit), as track2/runtype_heads.fit_fold but with no person held
               out), on the windows of `rows` ('acq' = acquisition windows, 'all', 'onl')
  4. fold      W' = W / sd, b' = b - W' mu0 written into heads.<stream>.weight[:3] / .bias[:3] of every seed's state dict
               -> artifacts/track2/pop-recol/folded/*.pt (torch blobs, the format of track2/pop_modal.fold) and their plain export
               artifacts/track2/pop-recol.pt
  5. check     (a) PopBranch on the plain export against track2.pop_net.PopNet with the folded state dicts on real windows
               (track2/pop_plain.verify); (b) PopBranch on the plain export against the refitted read-out applied to the features (the folding)
  python -m track2.runtype_final [rows=acq]     -> artifacts/track2/pop-recol.pt and artifacts/track2/pop-recol.json (summary, checks, sha256)

Any fold and any run names (per-fold teachers of the honest tests, the hold-out build, a from-scratch rebuild):
  python -m track2.runtype_final rows=acq runs=<name1,name2,name3,name4> fold=<ALL|Pxx|SPLIT:<name>|EXCL:P04+P09> out=<path.pt> [work=<dir>] [cache=<file.npz>] [threads=4]
  fold   the fits /runs/<name>/<key>.pt (key as track2/pop_modal._key) are fetched; the read-out refit (step 3) sees the fold's TRAINING rows
         only (track2/runtype_net.fold_mask): standardisation statistics from all training rows, the fit on their `rows` windows, people
         weighted equally among the training people (weight 1 / the person's number of training rows, as track2/runtype_heads.fit_fold).
         The features of a session (step 2) are still computed over the whole session in recording order with the export's causal alignment.
  out    the plain export; <out minus .pt>.json next to it (fold, runs, sources, training people / sessions, numbers of training and of
         acquisition windows used, checks, sha256); work (default <out minus .pt>/) holds raw/, folded/ and net.pt.
With no arguments the files, paths and numbers are those of the candidate file above."""
import hashlib, json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = ("rt-recol-s0", "rt-recol-s3", "rt-recol-s6", "rt-recol-s9")
FIN = ROOT + "/artifacts/track2/pop-recol"; OUT = ROOT + "/artifacts/track2/pop-recol.pt"
L2 = dict(osc=0.1, sh=0.01, slow=1.0); XV = ("osc", "sh", "slow")


def _key(fold):
    return fold.replace(":", "_").replace("+", "_")       # track2/pop_modal._key (that module needs the modal package)


def fetch(runs=RUNS, fold="ALL", work=FIN):
    os.makedirs(work + "/raw", exist_ok=True)
    for r in runs:
        dst = f"{work}/raw/{r}.pt"
        if not os.path.exists(dst):
            subprocess.run([os.path.expanduser("~/.local/bin/modal"), "volume", "get", "--force", "pnpl-track2-pop", f"/runs/{r}/{_key(fold)}.pt", dst], cwd=ROOT, capture_output=True, text=True)
        assert os.path.exists(dst), f"missing fit {r} of fold {fold}"
    return [f"{work}/raw/{r}.pt" for r in runs]


def train_rows(fold="ALL"):
    """training rows (bool over the released windows) of a fold: track2/runtype_net.fold_mask, the mask the fits were trained with"""
    from track2.deep_common import load
    from track2.runtype_net import fold_mask
    return fold_mask(load()[1], None if fold == "ALL" else fold)


def features(plain_path, cache=None):
    """head inputs (n, S, d) per stream and fused posterior (n, 3) of every released window (sessions in recording order, causal alignment)."""
    if cache and os.path.exists(cache):
        z = np.load(cache); return {v: z[v] for v in XV}, z["p"]
    import torch
    from track2.deep_common import load, order_key, seg_session
    from track2.pop_plain import PopBranch
    X, M, _, _ = load(); br = PopBranch(plain_path); o, seg = order_key(M), seg_session(M); F = {}; P = np.zeros((len(X), 3)); last = None
    for i in o:
        if seg[i] != last: br.reset_state(); last = seg[i]
        pr, f = br.step_features(br.ea.step(np.asarray(X[i], np.float64)))
        P[i] = pr["fused"]
        for v in XV: F.setdefault(v, np.zeros((len(X), br.S, f[v].size // br.S), np.float32))[i] = f[v].reshape(br.S, -1)
    if cache: np.savez(cache, p=P, **F)
    return F, P


def _fit(Xs, y, w, l2, iters=250):
    """Xs (S, n, d) standardised features, y (n,), w (n,) sample weights -> W (S, 3, d), b (S, 3).  Multinomial logistic read-out, label
    smoothing 0.1, L-BFGS in float32 from zero.  The same lines as track2/pop_t2_heads._fit (the study's fit), kept here so that the build
    of a package's teacher imports nothing of the study's replay libraries (they address caches by absolute paths of the development machine)."""
    import torch
    X_ = torch.as_tensor(Xs, dtype=torch.float32)
    S, n, d = X_.shape
    Y = torch.nn.functional.one_hot(torch.as_tensor(y), 3).float() * 0.9 + 0.1 / 3
    wt = torch.as_tensor(w / w.sum(), dtype=torch.float32)
    W = torch.zeros(S, 3, d, requires_grad=True)
    b = torch.zeros(S, 3, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = torch.einsum("snd,skd->snk", X_, W) + b[:, None]
        loss = -(torch.log_softmax(z, -1) * Y[None] * wt[None, :, None]).sum() + l2 * (W * W).sum() / 2
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def refit(F, rows="acq", tr=None):
    """-> {stream: (W (S, 3, d), b (S, 3), mu0 (S, d), sd (S, d))} float64.  tr: boolean mask of the fold's training rows (None: every released
    row): mean and sd from the training rows, the fit on their `rows` windows, a person's weight = 1 / its number of training rows."""
    from track2.deep_common import load
    _, M, _, _ = load(); y = M["y"]; subj = M["subject"]; onl = np.char.startswith(np.asarray(M["task"]).astype(str), "Online")
    tr = np.ones(len(y), bool) if tr is None else np.asarray(tr, bool); full = bool(tr.all())
    use = {"all": np.ones(len(y), bool), "acq": ~onl, "onl": onl}[rows] & tr; cnt = {p: int(((subj == p) & tr).sum()) for p in np.unique(subj)}
    wp = 1.0 / np.array([max(cnt[p], 1) for p in subj], float); out = {}      # rows outside the training part never enter (use is a subset of tr)
    for v in XV:
        Fv = F[v].astype(np.float64); mu0 = (Fv if full else Fv[tr]).mean(0); C = Fv - mu0; sd = np.maximum((C if full else C[tr]).std(0), 1e-6)
        W, b = _fit(np.transpose(C / sd, (1, 0, 2)).astype(np.float32)[:, use], y[use], wp[use], L2[v]); out[v] = (W.astype(np.float64), b.astype(np.float64), mu0, sd)
    return out


def fold(raw_paths, R, work=FIN):
    """the read-out written into the head layers of every seed's state dict; blobs -> <work>/folded/ (same file names)."""
    import torch
    blobs = [torch.load(p, map_location="cpu", weights_only=False) for p in raw_paths]; seeds = sorted(s for b in blobs for s in b["seeds"]); os.makedirs(work + "/folded", exist_ok=True)
    for p, b in zip(raw_paths, blobs):
        for s, st in zip(b["seeds"], b["states"]):
            i = seeds.index(s)
            for v in XV:
                W, bb, mu0, sd = R[v]; Wf = W[i] / sd[i]; bf = bb[i] - Wf @ mu0[i]
                st[f"heads.{v}.weight"] = st[f"heads.{v}.weight"].clone(); st[f"heads.{v}.bias"] = st[f"heads.{v}.bias"].clone()
                st[f"heads.{v}.weight"][:3] = torch.as_tensor(Wf, dtype=torch.float32); st[f"heads.{v}.bias"][:3] = torch.as_tensor(bf, dtype=torch.float32)
        b["readout"] = "refitted read-out folded into the head layers (track2/runtype_final.py)"
        torch.save(b, f"{work}/folded/{os.path.basename(p)}")
    return seeds


def check_fold(F, R, n=400, out=OUT):
    """PopBranch on the folded export against the read-out formula on the stored features (float64), the first n released windows."""
    from track2.deep_common import load, order_key, seg_session
    from track2.pop_plain import PopBranch
    X, M, _, _ = load(); br = PopBranch(out); o, seg = order_key(M), seg_session(M); sw = np.array([1.0, 1.0, 0.5]); worst = 0.0; last = None; k = 0
    for i in o:
        if seg[i] != last: br.reset_state(); last = seg[i]
        if k >= n: break
        p = br.step(br.ea.step(np.asarray(X[i], np.float64)))["fused"]; q = 0.0
        for w, v in zip(sw, XV):
            W, b, mu0, sd = R[v]; z = np.einsum("skd,sd->sk", W, (F[v][i].astype(np.float64) - mu0) / sd) + b; e = np.exp(z - z.max(1, keepdims=True)); q = q + w * (e / e.sum(1, keepdims=True)).mean(0)
        worst = max(worst, float(np.abs(p - q / sw.sum()).max())); k += 1
    return worst


def verify(streams=(("P04", "2"), ("P09", "1")), n_max=None, out=OUT, work=FIN):
    """PopBranch(artifacts/track2/pop-recol.pt) against PopNet with the folded state dicts, one window at a time (track2/pop_plain.verify)."""
    from track2 import pop_plain
    r = pop_plain.verify(out, work + "/folded", streams=streams, n_max=n_max)
    return dict(max_abs_dprob={k: max(s["max_abs_dprob"][k] for s in r["streams"].values()) for k in ("osc", "sh", "slow", "fused")},
                argmax_agreement=min(s["argmax_agreement"]["fused"] for s in r["streams"].values()), windows=sum(s["n"] for s in r["streams"].values()), seeds=r["seeds"])


def build(rows="acq", runs=RUNS, fold_name="ALL", out=OUT, work=None, cache=None, threads=4):
    """steps 1 to 5 for one fold -> the summary written to <out minus .pt>.json.  The defaults are the candidate file."""
    import torch
    from track2 import pop_plain
    from track2.deep_common import covs, load, seg_session
    default = tuple(runs) == RUNS and fold_name == "ALL" and os.path.abspath(out) == os.path.abspath(OUT)
    torch.set_num_threads(threads); out = os.path.abspath(out); assert out.endswith(".pt"), out
    work = os.path.abspath(work) if work else (FIN if default else out[:-3]); net = work + ("/pop-recol-net.pt" if default else "/net.pt")
    if default and cache is None: cache = ROOT + "/.cache/track2/runtype/final-feat.npz"; os.makedirs(os.path.dirname(cache), exist_ok=True)
    X, M, _, _ = load(); tr = train_rows(fold_name); onl = np.char.startswith(np.asarray(M["task"]).astype(str), "Online"); raw = fetch(runs, fold_name, work)
    s0 = pop_plain.export(work + "/raw", net); print("fits:", s0["seeds"], s0["fold"], len(s0["people"]), "people", flush=True)
    assert s0["fold"] == fold_name and s0["people"] == sorted(set(M["subject"][tr].tolist())), (s0["fold"], s0["people"], fold_name)
    b0 = torch.load(raw[0], map_location="cpu", weights_only=False)
    pr = covs(X - X.mean(-1, keepdims=True))[tr].mean(0); d_prior = float(np.abs(pr - np.asarray(b0["prior"], np.float64)).max() / np.abs(pr).max())      # the fits' alignment prior = mean covariance of the fold's training rows
    assert d_prior < 1e-6, f"the fits of {runs} were not aligned on the training rows of fold {fold_name}: relative difference of the prior {d_prior}"
    if b0.get("sessions") is not None: assert b0["sessions"] == sorted(set(seg_session(M)[tr].tolist())) and b0["n_train"] == int(tr.sum())
    F, P = features(net, cache); R = refit(F, rows, None if tr.all() else tr); seeds = fold(raw, R, work)
    s1 = pop_plain.export(work + "/folded", out); v = verify(out=out, work=work); cf = check_fold(F, R, out=out)
    F2, P2 = features(out); acc = lambda p, m: float((p[m].argmax(1) == M["y"][m]).mean()) if m.any() else None
    use = {"all": np.ones(len(tr), bool), "acq": ~onl, "onl": onl}[rows] & tr; rel = os.path.relpath(out, ROOT)
    info = dict(file=out if rel.startswith("..") else rel, sha256=hashlib.sha256(open(out, "rb").read()).hexdigest(), bytes=os.path.getsize(out), seeds=seeds, trained_on=s0["people"], cfg_rt=dict(b0.get("rt") or {}), readout_rows=rows,
                sources=[f"pnpl-track2-pop:/runs/{r}/{_key(fold_name)}.pt" for r in runs], plain_export_vs_torch_model=v, folded_heads_vs_readout_formula_max_abs_dprob=cf,
                in_sample_accuracy=dict(network_readout=acc(P, tr), refitted_readout=acc(P2, tr)), tensors=s1["tensors"],
                fold=fold_name, runs=list(runs), deterministic=bool(b0["cfg"].get("deterministic")), training_people=s0["people"], training_sessions=sorted(set(seg_session(M)[tr].tolist())),
                held_out_sessions=sorted(set(seg_session(M)[~tr].tolist())), n_training_windows=int(tr.sum()), n_acquisition_windows_used=int(use.sum()) if rows == "acq" else None, n_readout_windows_used=int(use.sum()),
                ea_prior_rel_diff_vs_training_rows=d_prior, held_out_accuracy=dict(network_readout=acc(P, ~tr), refitted_readout=acc(P2, ~tr)))
    json.dump(info, open(out[:-3] + ".json", "w"), indent=1); print(json.dumps({k: v_ for k, v_ in info.items() if k != "tensors"}, indent=1))
    return info


if __name__ == "__main__":
    a = dict(x.split("=", 1) if "=" in x else ("rows", x) for x in sys.argv[1:]); assert set(a) <= {"rows", "runs", "fold", "out", "work", "cache", "threads"}, a
    build(a.get("rows", "acq"), tuple(a["runs"].split(",")) if "runs" in a else RUNS, a.get("fold", "ALL"), a.get("out", OUT), a.get("work"), a.get("cache"), int(a.get("threads", 4)))
