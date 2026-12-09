"""Run-identity encoder: data assembly and fold training (runs inside the Modal containers of track2/runid_modal.py).

Sessions with several runs:
  PROTEUS (domain 0)  the released windows, runs from the metadata (six per session); a fold leaves one person out entirely.
  external corpora    the UN-aligned per-person files of the teacher's corpus (volume pnpl-track2-pretrain /corpus/<dataset>/<person>.npz,
                      organizer preprocessing, 41-channel layout).  They carry `stream` (person | session) and `order` (time order in the
                      stream) but no run number; runs are rebuilt from the known designs (see RUN_RULES); streams whose length does not fit
                      the design are dropped (physionet) or split proportionally (a few windows next to a boundary may carry the wrong run).
One training batch = n_sess sessions (a share p_frac from PROTEUS), per session `per_run` windows of every run; loss = supcon_within.

Folds (`held`): a person id (that person left out), "ALL" (nobody), "SPLIT:<name>" (the test sessions of deep_common.KNOWN_SPLITS /
known3_modal.SPLITS left out) or "EXCL:P04+P09" (those people left out): train_rows().  The whitening reference, the training sessions
and the output scale use the training rows only.  cfg "deterministic": cuDNN / cuBLAS deterministic switches (as track2/pop_net.py)."""
import json, os, time
import numpy as np

EXT_ALL = ("physionet", "wang2022", "dreyer2023", "shin2017", "shin2018wg", "bnci2015004")
RUN_RULES = dict(
    physionet="6 imagery runs x 29 windows (task and rest windows); streams of 174 windows only; run = order // 29 (MOABB run order)",
    wang2022="5 task recordings x 20 windows per session (eyes closed, eyes open, mathematic, memory, music); run = the task label",
    dreyer2023="6 runs x 40 trials; run = floor(order x 240 / n / 40) (streams with at least 200 windows)",
    shin2017="datasets A (imagery) and B (arithmetic) of one person merged: six interleaved sessions of one day, 60 windows each; run = session",
    shin2018wg="3 runs x 60 windows; run = floor(order x 180 / n / 60)",
    bnci2015004="sessions of 400 windows; blocks of 50 consecutive windows used as runs (the run boundaries are not in the files)")


def build_ext(corpus="/ext/corpus", out="/vol/runs/runid-data"):
    """-> out/ext_X.npy (float16, n x 41 x 480 uV), out/ext_meta.npz (ds, sess, run, order), out/ext_info.json"""
    os.makedirs(out, exist_ok=True)
    Xs, ds, sess, run, order = [], [], [], [], []; info = {}; sid = 0; real = {}
    for di, name in enumerate(EXT_ALL):
        srcs = ["shin2017a", "shin2017b"] if name == "shin2017" else [name]
        people = sorted(set(f for s in srcs for f in os.listdir(f"{corpus}/{s}") if f.endswith(".npz")))
        n_s = n_w = 0
        for f in people:
            parts = [np.load(f"{corpus}/{s}/{f}", allow_pickle=False) for s in srcs if os.path.exists(f"{corpus}/{s}/{f}")]
            X = np.concatenate([p["X"] for p in parts]); stream = np.concatenate([p["stream"] for p in parts]); od = np.concatenate([p["order"] for p in parts]); y = np.concatenate([p["y"] for p in parts])
            real[name] = int(parts[0]["real"].sum())
            if name == "shin2017":      # one group per person; run = the session number in the stream name ("<person>|<k>imagery" / "<person>|<k>arithmetic")
                import re
                r = np.array([int(re.match(r".*\|(\d+)", s).group(1)) for s in stream]); groups = [(np.arange(len(X)), r)]
            else:
                groups = []
                for s in np.unique(stream):
                    ix = np.where(stream == s)[0]; ix = ix[np.argsort(od[ix])]; n = len(ix); o = np.arange(n)
                    if name == "physionet":
                        if n != 174: continue
                        r = o // 29
                    elif name == "wang2022": r = y[ix].astype(int)
                    elif name == "dreyer2023":
                        if n < 200: continue
                        r = np.minimum((o * 240 / n / 40).astype(int), 5)
                    elif name == "shin2018wg": r = np.minimum((o * 180 / n / 60).astype(int), 2)
                    else: r = o // 50
                    groups.append((ix, r))
            for ix, r in groups:
                keep = np.isin(r, [u for u in np.unique(r) if (r == u).sum() >= 8])
                if len(np.unique(r[keep])) < 2: continue
                Xs.append(X[ix][keep]); ds.append(np.full(keep.sum(), di)); sess.append(np.full(keep.sum(), sid)); run.append(r[keep]); order.append(np.arange(keep.sum())); sid += 1; n_s += 1; n_w += int(keep.sum())
        info[name] = dict(people=len(people), sessions=n_s, windows=n_w, measured_channels=real.get(name))
        print(name, info[name], flush=True)
    n = sum(len(x) for x in Xs); mm = np.lib.format.open_memmap(f"{out}/ext_X.npy", mode="w+", dtype=np.float16, shape=(n, 41, 480)); k = 0
    for x in Xs: mm[k:k + len(x)] = x; k += len(x)
    mm.flush(); del mm
    np.savez(f"{out}/ext_meta.npz", ds=np.concatenate(ds), sess=np.concatenate(sess), run=np.concatenate(run), order=np.concatenate(order))
    json.dump(dict(datasets=list(EXT_ALL), info=info, rules=RUN_RULES, n=n), open(f"{out}/ext_info.json", "w"), indent=1)
    return info


DEF = dict(kind="ts", ext=("physionet", "wang2022", "dreyer2023", "shin2017", "shin2018wg", "bnci2015004"), p_frac=0.34, n_sess=24, per_run=6, steps=3000, lr=1e-3, wd=1e-2, tau=0.1,
           d=64, hid=256, drop=0.2, in_drop=0.1, layers=2, bands=None, klen=65, m=32, shrink=0.002, norm_in=False, seed=0, refresh=250, front_lr=0.3, evals=(100, 300, 1000), val_frac=0.1, perm=0.0, head="res", metric="euclid", loss="nca", bimap=False, pairw=False, deterministic=False)
HEAD_KEYS = ("p_frac", "n_sess", "per_run", "steps", "lr", "wd", "tau", "d", "hid", "drop", "in_drop", "layers", "seed", "evals", "perm", "head", "metric", "loss")      # what a sweep entry may change (kind 'ts')


def fold_key(held):
    """file name of a fold on the volume (as track2/pop_modal._key): "SPLIT:S1k2" -> "SPLIT_S1k2", "EXCL:P04+P09" -> "EXCL_P04_P09"."""
    return str(held).replace(":", "_").replace("+", "_")


def k3_splits():
    """track2/known3_modal.SPLITS; where the modal package is missing (the Mac's project environment) the literal is read from the source."""
    try:
        from track2.known3_modal import SPLITS
        return SPLITS
    except ModuleNotFoundError:
        import ast
        tree = ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "known3_modal.py")).read())
        return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SPLITS" for t in n.targets))


def train_rows(PM, held):
    """training rows (bool) of a fold: "ALL" -> every row; "SPLIT:<name>" -> deep_common.train_mask (the K3 splits of
    track2/known3_modal.py are registered on demand, as track2/known4_modal._register does); "EXCL:P04+P09" -> without those people;
    else a person id.  A fold that holds nothing out (a mistyped name) is an error."""
    held = str(held); subj = np.asarray(PM["subject"])
    if held == "ALL": return np.ones(len(subj), bool)
    if held.startswith("EXCL:"): tr = ~np.isin(subj, held[5:].split("+"))
    elif held.startswith("SPLIT:"):
        from track2 import deep_common as dc
        if held[6:] not in dc.KNOWN_SPLITS: dc.KNOWN_SPLITS[held[6:]] = list(k3_splits()[held[6:]])
        tr = dc.train_mask(PM, held)
    else: tr = subj != held
    assert tr.any() and not tr.all(), f"fold {held!r} holds out {int((~tr).sum())} of {len(tr)} rows"
    return tr


def rows_info(PM, held):
    """what a fold was trained on (written into the weight file for audits)"""
    tr = train_rows(PM, held); psess = np.char.add(np.char.add(PM["subject"], "|"), PM["session"].astype(str))
    return dict(held=str(held), people=sorted(set(PM["subject"][tr].tolist())), sessions=sorted(set(psess[tr].tolist())), n_windows=int(tr.sum()),
                held_sessions=sorted(set(psess[~tr].tolist())), n_held_windows=int((~tr).sum()))


def set_deterministic(on=True):
    """on: bit-reproducible training on one GPU type, the switches of track2/pop_net._seed_worker (CUBLAS_WORKSPACE_CONFIG has to be in
    the environment before the first cuBLAS call; track2/runid_modal.fold sets it before torch is imported).  off: torch's defaults (what
    every run before the switch existed had; set explicitly because a container may serve several folds)."""
    import torch
    if on: os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = bool(on); torch.use_deterministic_algorithms(bool(on), warn_only=True)


class Fold:
    """data of one fold on the GPU.  held: person id left out | "ALL" (nobody) | "SPLIT:<name>" | "EXCL:P04+P09" (train_rows)."""
    def __init__(self, cfg, held, PX, PM, EX, EMeta):
        import torch
        self.c = c = dict(DEF, **cfg); self.dev = dev = "cuda"; self.held = held; self.PM = PM; self.EMeta = EMeta
        set_deterministic(c["deterministic"])
        self.dsel = dsel = [EXT_ALL.index(e) for e in c["ext"]]
        self.P = torch.as_tensor(np.asarray(PX, np.float32), device=dev); psess = np.char.add(np.char.add(PM["subject"], "|"), PM["session"].astype(str)); self.ptrain = train_rows(PM, held)
        self.pheld = ~self.ptrain if str(held) != "ALL" else np.ones(len(self.ptrain), bool)       # rows of the quick measures ("ALL": in-sample)
        em = np.isin(EMeta["ds"], dsel); self.eidx = eidx = np.where(em)[0]; self.e0 = e0 = int(eidx.min()) if len(eidx) else 0
        self.E = torch.as_tensor(np.array(EX[eidx.min():eidx.max() + 1]), device=dev) if len(eidx) else None
        self.S_p = [(0, [np.where((psess == s) & (PM["run"] == r))[0] for r in np.unique(PM["run"][psess == s])]) for s in np.unique(psess[self.ptrain])]
        S_e = []
        if len(eidx):
            es, er, ed = EMeta["sess"][eidx], EMeta["run"][eidx], EMeta["ds"][eidx]; o = np.argsort(es, kind="stable"); b = np.flatnonzero(np.diff(es[o])) + 1
            for g in np.split(o, b): S_e.append((1 + dsel.index(int(ed[g[0]])), [eidx[g[er[g] == r]] - e0 for r in np.unique(er[g])]))
        vr = np.random.default_rng(1234).permutation(len(S_e)); nv = int(round(c["val_frac"] * len(S_e))); self.S_v = [S_e[i] for i in vr[:nv]]; self.S_e = [S_e[i] for i in vr[nv:]]      # held-out external sessions
        self.pre = None

    def encoder(self, c):
        from track2.runid_net import RunEncoder
        return RunEncoder(kind=c["kind"], n_dom=1 + len(self.dsel), d=c["d"], hid=c["hid"], drop=c["drop"], in_drop=c["in_drop"], bands=c["bands"], klen=c["klen"], m=c["m"], shrink=c["shrink"], layers=c["layers"], norm_in=c["norm_in"], head=c["head"], metric=c["metric"], bimap=c["bimap"], pairw=c["pairw"]).to(self.dev)

    def refs(self, enc, rng, sub=4000):
        import torch
        enc.set_reference(0, self.P[torch.as_tensor(np.where(self.ptrain)[0], device=self.dev)])
        for k, d_ in enumerate(self.dsel):
            ix = self.eidx[self.EMeta["ds"][self.eidx] == d_] - self.e0; ix = np.sort(rng.choice(ix, min(sub, len(ix)), replace=False)); enc.set_reference(1 + k, self.E[torch.as_tensor(ix, device=self.dev)])

    def precompute(self, enc):
        """kind 'ts': nothing is learned before the head, so the centred features of every window are computed once."""
        import torch
        with torch.no_grad():
            def allf(X, dom):
                return torch.cat([((enc.features(X[i:i + 2048].float(), torch.full((len(X[i:i + 2048]),), dom, dtype=torch.long, device=self.dev)) - enc.mu[dom]) / enc.sd[dom]) for i in range(0, len(X), 2048)])
            pre = [allf(self.P, 0), None]
            if len(self.eidx):
                fe = torch.zeros((len(self.E), enc.nfeat), device=self.dev)
                for k, d_ in enumerate(self.dsel):
                    ix = torch.as_tensor(self.eidx[self.EMeta["ds"][self.eidx] == d_] - self.e0, device=self.dev); fe[ix] = allf(self.E[ix], 1 + k)
                pre[1] = fe
        self.pre = pre; self.ref_state = {k: getattr(enc, k).clone() for k in ("mu", "sd", "isq")}

    def embed(self, enc, src=0, ix=None):
        import torch
        enc.eval(); X = self.P if src == 0 else self.E
        with torch.no_grad():
            if self.pre is not None:
                f = self.pre[src] if ix is None else self.pre[src][torch.as_tensor(ix, device=self.dev)]; return enc.project(f).double().cpu().numpy()
            if ix is None: return torch.cat([enc(X[i:i + 1024].float()) for i in range(0, len(X), 1024)]).double().cpu().numpy()
            ixt = torch.as_tensor(ix, device=self.dev); return enc(X[ixt].float(), torch.full((len(ix),), 0, dtype=torch.long, device=self.dev)).double().cpu().numpy()

    def val_ext(self, enc, seed=0, K=10, max_sess=45):
        """held-out EXTERNAL sessions: same-run share among the K nearest earlier windows under a random permutation (positions >= 30), and chance."""
        import torch
        from track2.runid_lib import intrinsic, sqdist
        rng = np.random.default_rng(seed); out = []; enc.eval()
        for dom, runs in self.S_v[:max_sess]:
            ix = np.concatenate(runs); lab = np.concatenate([np.full(len(r), k) for k, r in enumerate(runs)]); o = rng.permutation(len(ix)); ix, lab = ix[o], lab[o]
            with torch.no_grad():
                ixt = torch.as_tensor(ix, device=self.dev)
                z = enc.project(self.pre[1][ixt]) if self.pre is not None else enc(self.E[ixt].float(), torch.full((len(ix),), dom, dtype=torch.long, device=self.dev))
            out.append(np.nanmean(intrinsic(sqdist(z.double().cpu().numpy()), dict(run=lab), K)["run"][30:]))
        return float(np.mean(out)) if out else float("nan")

    def fit(self, cfg, log=print):
        """-> (encoder, embedding of ALL PROTEUS windows, info: loss history, curve of the held-out measures at the evaluation steps)"""
        import torch
        from track2.runid_net import supcon_within
        c = dict(self.c, **cfg); dev = self.dev; torch.manual_seed(c["seed"]); rng = np.random.default_rng(c["seed"]); S_p, S_e = self.S_p, self.S_e
        enc = self.encoder(c)
        if c["kind"] == "ts":
            if self.pre is None: self.refs(enc, rng, sub=10 ** 9); self.precompute(enc)
            else:
                for k, v in self.ref_state.items(): getattr(enc, k).copy_(v)
        else: self.refs(enc, rng)
        pre = self.pre if c["kind"] == "ts" else None
        front = [p for n_, p in enc.named_parameters() if n_.startswith(("temp", "spat"))]; head = [p for n_, p in enc.named_parameters() if not n_.startswith(("temp", "spat"))]
        groups = [dict(params=head, lr=c["lr"])] + ([dict(params=front, lr=c["lr"] * c["front_lr"])] if front else [])
        opt = torch.optim.AdamW(groups, weight_decay=c["wd"]); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g_["lr"] for g_ in groups], total_steps=c["steps"], pct_start=0.1)
        n_p = int(round(c["n_sess"] * c["p_frac"])) if S_e else c["n_sess"]; n_e = c["n_sess"] - n_p; hist = []; curve = []; t0 = time.time()
        iu = np.triu_indices(41)
        def evaluate(step):
            if c["metric"] == "euclid":        # output scale: mean squared distance between two windows of a training PROTEUS session = 1
                enc.out_scale.fill_(1.0); e0_ = self.embed(enc); m2 = []
                for dom_, runs in S_p: ee = e0_[np.concatenate(runs)]; g_ = ee @ ee.T; dg_ = np.diag(g_); m2.append((dg_[:, None] + dg_[None] - 2 * g_).sum() / (len(ee) * (len(ee) - 1)))
                enc.out_scale.fill_(float(1.0 / np.sqrt(np.mean(m2))))
            emb = self.embed(enc); q = quick_eval(emb, self.PM, None, mask=self.pheld); curve.append(dict(step=step, held_late=q["run"]["late"], held_all=q["run"]["all"], val_ext=self.val_ext(enc)))
            log(f"  [{self.held}] step {step} loss {hist[-1][1] if hist else float('nan'):.3f} held late {q['run']['late']:.3f} all {q['run']['all']:.3f} ext-val {curve[-1]['val_ext']:.3f} {time.time() - t0:.0f}s"); return emb
        evaluate(0)                                   # before any training: the plain metric of the front end (head 'res' / 'eye')
        for step in range(c["steps"]):
            enc.train()
            picks = [(0, S_p[i]) for i in rng.choice(len(S_p), n_p, replace=n_p > len(S_p))] + ([(1, S_e[i]) for i in rng.choice(len(S_e), n_e, replace=False)] if n_e else [])
            ip, ie, meta_b = [], [], []
            for b, (src, (dom, runs)) in enumerate(picks):
                for r, ix in enumerate(runs):
                    take = rng.choice(ix, c["per_run"], replace=len(ix) < c["per_run"]); (ip if src == 0 else ie).append(take); meta_b.append((src, dom, b, r))
            parts = []
            for src, lst in ((0, ip), (1, ie)):
                if not lst: continue
                ix = torch.as_tensor(np.concatenate(lst), device=dev); mb = [(m_[1], m_[2], m_[3]) for m_ in meta_b if m_[0] == src]
                dom = torch.as_tensor(np.repeat([m_[0] for m_ in mb], c["per_run"]), device=dev); sb = torch.as_tensor(np.repeat([m_[1] for m_ in mb], c["per_run"]), device=dev); rb = torch.as_tensor(np.repeat([m_[2] for m_ in mb], c["per_run"]), device=dev)
                if pre is not None:
                    f = pre[src][ix]
                    if c["perm"] > 0:        # channel-permutation augmentation: a share of the sessions gets its channels permuted (the same permutation for all its windows and bands)
                        nb_ = f.shape[1] // 861; M_ = torch.zeros((len(f), nb_, 41, 41), device=dev); M_[:, :, iu[0], iu[1]] = f.view(len(f), nb_, 861); M_ = M_ + M_.transpose(-1, -2) - torch.diag_embed(torch.diagonal(M_, dim1=-2, dim2=-1))
                        for b_ in torch.unique(sb):
                            if rng.random() < c["perm"]:
                                pm = torch.as_tensor(rng.permutation(41), device=dev); mk = sb == b_; M_[mk] = M_[mk][:, :, pm][:, :, :, pm]
                        f = M_[:, :, iu[0], iu[1]].reshape(len(f), -1)
                    z = enc.project(f)
                else: z = enc((self.P if src == 0 else self.E)[ix].float(), dom)
                parts.append((z, sb, rb))
            z = torch.cat([p_[0] for p_ in parts]); sb = torch.cat([p_[1] for p_ in parts]); rb = torch.cat([p_[2] for p_ in parts])
            loss = supcon_within(z, sb, rb, c["tau"], c["metric"], nca=c["loss"] == "nca"); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt.step(); sched.step()
            if pre is None and (step + 1) % c["refresh"] == 0: self.refs(enc, rng)
            if step % 50 == 0 or step == c["steps"] - 1: hist.append((step, float(loss.detach())))
            if (step + 1) in c["evals"] and step + 1 < c["steps"]:
                if pre is None: self.refs(enc, rng)
                evaluate(step + 1)
        if pre is None: self.refs(enc, rng, sub=10 ** 9)
        emb = evaluate(c["steps"])
        return enc, emb, dict(hist=hist, curve=curve, seconds=time.time() - t0, n_params=int(sum(p.numel() for p in enc.parameters())), trained_on=rows_info(self.PM, self.held), deterministic=bool(c["deterministic"]))


def quick_eval(emb, PM, people, seed=0, K=10, mask=None):
    """same-run share among the K nearest EARLIER windows under one random permutation per session, mean over positions >= 60 and by position.
    Sessions: those of `people`, or (mask given) the sessions that hold a row of the boolean row mask."""
    from track2.runid_lib import intrinsic, sqdist, by_pos, run_labels
    psess = np.char.add(np.char.add(PM["subject"], "|"), PM["session"].astype(str)); rng = np.random.default_rng(seed); acc = {k: [] for k in ("run", "iface", "rtype")}
    for s in np.unique(psess[np.isin(PM["subject"], people) if mask is None else mask]):
        rows = rng.permutation(np.where(psess == s)[0]); L = run_labels(PM, rows); r = intrinsic(sqdist(emb[rows]), {k: L[k] for k in acc}, K)
        for k in acc: acc[k].append(np.pad(r[k], (0, 210 - len(rows)), constant_values=np.nan))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); return {k: dict(pos=by_pos(np.nanmean(np.array(v), 0)), late=float(np.nanmean(np.array(v)[:, 60:])), all=float(np.nanmean(np.array(v)))) for k, v in acc.items()}
