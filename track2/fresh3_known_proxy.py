"""Fresh-eyes 3 (lead 4): the recognised path of the package's CLASSICAL part on public two-session corpora.

Mirrors track2/proteus_package.py::fit and StreamModel.step with the settings "B" of the shipped packages
(ten views, router on le_car, k0 5, min_step 0.03, decay 0.8, w_max 0.5, g0 0.95, g_pow 3, C_head 0.01, C_router 0.001,
head_perm 2, router_calibrate, bal_step 0.05), using the package's own feature functions (track2/proteus_submission.py).
Train: session 1 of N people (router + one head per person and view). Test: session 2 (3) streamed in recording order
and under random permutations. No deep branches, no deep person classifier, no in-session heads.
Deviations from the package (all stated in the report): the tangent reference is the Riemannian mean of at most 1,200
random training windows; in groups of ten people the view priors and references come from the whole corpus' session 1.
Variant "rk": every covariance view (le*, tsg*) restricted to the top-k principal directions of the training reference.
  python -m track2.fresh3_known_proxy <corpus> [max_people]     -> .cache/track2/fresh3/proxy-<corpus>.json"""
import json, os, sys, time, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor/competition'))
from track2 import proteus_submission as sub  # noqa: E402
from track2 import fresh3_proxy_data as D

warnings.filterwarnings("ignore")
C3 = D.C3
CFG = dict(k0=5.0, min_step=0.03, decay=0.8, w_max=0.5, g0=0.95, g_pow=3.0, bal_step=0.05, C_head=0.01, C_router=0.001, head_perm=2)
VIEWS = ["le", "tsg", "erp", "le_car", "tsg_car", "erp_car", "le@0-2", "le@2-4", "le_car@0-2", "le_car@2-4"]
ROUTER_VIEW = "le_car"
SF = 120.0


# ---------------------------------------------------------------- features
def le_cov(Xv):
    """Normalised, shrunk band covariances and log powers exactly as sub.le_features forms them."""
    X = np.array(Xv, dtype=np.float64, copy=True)
    n, c, _ = X.shape
    X -= X.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(X * X, axis=-1, keepdims=True))
    floor = np.maximum(scale.max(axis=1, keepdims=True) * 1e-6, 1e-30)
    X /= np.maximum(scale, floor)
    X = np.clip(X, -12.0, 12.0)
    eye = np.eye(c)
    covs, pows = [], []
    for lo, hi in sub.LE_BANDS:
        f = sub.filtfilt(X, (lo, hi), SF)
        f -= f.mean(axis=-1, keepdims=True)
        cov = f @ f.swapaxes(-1, -2) / f.shape[-1]
        pows.append(np.log(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), 1e-12)))
        tr = np.trace(cov, axis1=-2, axis2=-1)[:, None, None]
        cov = cov * c / np.maximum(tr, 1e-30)
        covs.append(0.95 * cov + 0.05 * eye)
    return np.stack(covs, 1), np.stack(pows, 1)


def le_feat(covs, pows, U=None):
    out = []
    for b in range(covs.shape[1]):
        C = covs[:, b] if U is None else U[b].T @ covs[:, b] @ U[b]
        iu, wts = sub._upper(C.shape[-1])
        out += [sub.spd_fn(C, np.log)[:, iu[0], iu[1]] * wts, pows[:, b]]
    return np.concatenate(out, 1)


def ts_feat(covs, ref, k=None):
    out = []
    for b in range(covs.shape[1]):
        w, V = np.linalg.eigh(ref[b])
        kk = len(w) if k is None else k
        W = (V[:, -kk:] / np.sqrt(np.maximum(w[-kk:], 1e-12))).T if k is not None else (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T
        S = W @ covs[:, b] @ W.T
        iu, wts = sub._upper(S.shape[-1])
        out.append(sub.spd_fn(S, np.log)[:, iu[0], iu[1]] * wts)
    return np.concatenate(out, 1)


def riemann_ref(covs, rng, nmax=1200):
    from pyriemann.utils.mean import mean_riemann
    idx = rng.choice(len(covs), min(nmax, len(covs)), replace=False)
    return np.stack([mean_riemann(covs[idx, b].astype(np.float64), maxiter=50) for b in range(covs.shape[1])])


def features(c, train_rows, tag):
    """{variant: {view: memmap (n, d) float32}} for variants 'full' and 'rk'; cached on disk."""
    X, k = c["X"], c["rank"]
    out = {"full": {}, "rk": {}}
    rng = np.random.default_rng(0)
    for v in VIEWS:
        base, ref, crop = sub.parse_view(v)
        fps = {var: f"{C3}/feat-{tag}-{var}-{v}.npy" for var in out}
        if not all(os.path.exists(f) for f in fps.values()):
            if base == "erp":
                F = np.concatenate([sub.view_features(X[i:i + 256], SF, v) for i in range(0, len(X), 256)]).astype(np.float32)
                Fs = {"full": F, "rk": F}
            else:
                parts = [sub.view_input(X[i:i + 256], SF, v)[1] for i in range(0, len(X), 256)]
                if base == "le":
                    cp = [le_cov(p) for p in parts]
                    covs = np.concatenate([a for a, _ in cp]); pows = np.concatenate([b for _, b in cp])
                    U = [np.linalg.eigh(covs[train_rows, b].mean(0))[1][:, -k:] for b in range(covs.shape[1])]
                    Fs = {"full": le_feat(covs, pows), "rk": le_feat(covs, pows, U)}
                else:
                    covs = np.concatenate([sub.band_covs(p, SF) for p in parts])
                    refm = riemann_ref(covs[train_rows], rng)
                    Fs = {"full": ts_feat(covs, refm), "rk": ts_feat(covs, refm, k)}
            for var in out:
                np.save(fps[var], Fs[var].astype(np.float32))
        for var in out:
            out[var][v] = np.load(fps[var], mmap_mode="r")
    return out


# ---------------------------------------------------------------- fit
def causal_center(F, prior, k0, min_step):
    out = np.empty_like(F)
    m = prior.astype(np.float64).copy()
    for i in range(len(F)):
        m += max(1.0 / (k0 + i + 1), min_step) * (F[i] - m)
        out[i] = F[i] - m
    return out


def fit_lr(F, y, C, K):
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit((F - mu) / sd, y)
    assert list(clf.classes_) == list(range(K))
    coef, b = clf.coef_, clf.intercept_
    if K == 2:  # same parameterisation as a softmax over two classes
        coef, b = np.stack([-coef[0] / 2, coef[0] / 2]), np.array([-b[0] / 2, b[0] / 2])
    return mu, sd, coef, b


def fit_head(F, y, prior, K, seed):
    rng = np.random.default_rng(12345 + seed)
    Fc = np.concatenate([causal_center(F[p], prior, CFG["k0"], CFG["min_step"]) for p in (rng.permutation(len(F)) for _ in range(CFG["head_perm"]))])
    rng = np.random.default_rng(12345 + seed)
    yy = np.concatenate([y[rng.permutation(len(F))] for _ in range(CFG["head_perm"])])
    return fit_lr(Fc, yy, CFG["C_head"], K)


def fit_router(F, lab, people, calibrate=True):
    def one(Fr, lr):
        mu, sd = Fr.mean(0), Fr.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        return mu, sd, LogisticRegression(C=CFG["C_router"], max_iter=3000).fit((Fr - mu) / sd, lr)
    mu, sd, clf = one(F, lab)
    assert list(clf.classes_) == list(people)
    bias = np.zeros(len(people))
    if calibrate:  # proteus_package.router_prior: the training people, seen as strangers, route uniformly on average
        mass = {s: [] for s in people}
        for q in people:
            m2, s2, c2 = one(F[lab != q], lab[lab != q])
            pm = np.exp(c2.predict_log_proba((F[lab == q] - m2) / s2)).mean(0)
            for j, s in enumerate([s for s in people if s != q]):
                mass[s].append(pm[j])
        m = np.array([np.mean(mass[s]) for s in people])
        bias = -np.log(m / m.mean())
    return dict(mu=mu, sd=sd, coef=clf.coef_, b=clf.intercept_, bias=bias)


# ---------------------------------------------------------------- stream
def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def balance(P, step):
    out = np.empty_like(P)
    q = np.full(P.shape[1], 1.0 / P.shape[1])
    for i in range(len(P)):
        q = q + max(1.0 / (3.0 + i + 1), step) * (P[i] - q)
        r = P[i] / np.maximum(q, 1e-6)
        out[i] = r / r.sum()
    return out


def bal_acc(y, P, K):
    pred = balance(P, CFG["bal_step"]).argmax(1)
    return float(100 * np.mean([np.mean(pred[y == c] == c) for c in range(K) if np.any(y == c)]))


def stream(Fte, y, heads, priors, router, people, true, K):
    """Fte {view: (T, d)} in delivered order. Returns the scores of one later session."""
    T, S = len(y), len(people)
    H = np.zeros((T, S, K))
    for v in VIEWS:
        Xc = causal_center(np.asarray(Fte[v], np.float64), priors[v], CFG["k0"], CFG["min_step"])
        for j, p in enumerate(people):
            mu, sd, coef, b = heads[v][p]
            H[:, j] += softmax(((Xc - mu) / sd) @ coef.T + b)
    H /= len(VIEWS)
    r = (np.asarray(Fte[ROUTER_VIEW], np.float64) - router["mu"]) / router["sd"]
    z = r @ router["coef"].T + router["b"]
    lp = z - z.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True)) + router["bias"]
    E = np.zeros(S); post = np.zeros((T, S))
    for t in range(T):
        E = CFG["decay"] * E + lp[t]
        post[t] = softmax(E)
    g = np.clip((post.max(1) - CFG["g0"]) / (1 - CFG["g0"]), 0, 1) ** CFG["g_pow"]
    experts = H.mean(1)
    routed = np.einsum("ts,tsk->tk", post, H)
    j = people.index(true)
    own = H[:, j]
    others = (H.sum(1) - own) / (S - 1)
    w = CFG["w_max"]
    pk = (1 - w * g[:, None]) * experts + w * g[:, None] * routed
    named = post.argmax(1)
    wrong = named != j
    late = slice(20, None)
    return dict(experts=bal_acc(y, experts, K), others=bal_acc(y, others, K), own=bal_acc(y, own, K), package=bal_acc(y, pk, K),
                oracle_routed=bal_acc(y, (1 - w) * experts + w * own, K),
                right_frac=float(1 - wrong.mean()), right_frac_after20=float(1 - wrong[late].mean()), gate=float(g.mean()),
                gate_when_wrong=float(g[wrong].mean()) if wrong.any() else None, post_when_wrong=float(post.max(1)[wrong].mean()) if wrong.any() else None,
                confident_wrong_frac=float(np.mean(wrong & (post.max(1) > 0.95))), named_most=people[int(np.bincount(named, minlength=S).argmax())])


# ---------------------------------------------------------------- experiment
def run(corpus, max_people=None, group=10, n_perm=3, log=print, swap=False):
    c = getattr(D, corpus)() if corpus != "lee" else D.lee(max_people)
    if swap:  # second honest pairing: train on day 2, stream day 1 (not "later", still another day)
        c["sess"] = np.where(c["sess"] == 1, 2, np.where(c["sess"] == 2, 1, c["sess"]))
    global VIEWS
    VIEWS = list(c.get("views", VIEWS))
    subj, sess, y, K = c["subj"], c["sess"], c["y"], c["K"]
    people_all = sorted(np.unique(subj))
    tr_rows = np.flatnonzero(sess == 1)
    tag = f"{c['name']}{len(people_all)}" + ("swap" if swap else "")
    name = corpus + ("-swap" if swap else "")
    t0 = time.time()
    FE = features(c, tr_rows, tag)
    log(f"[{corpus}] {len(people_all)} people, {len(y)} windows, features {time.time() - t0:.0f} s")
    testers = [(p, s) for p in people_all for s in sorted(np.unique(sess[subj == p])) if s > 1]
    nlev = sorted({int(round(f * np.median([np.sum((subj == p) & (sess == 1)) for p in people_all]))) for f in (1 / 3, 2 / 3, 1.0)})
    rng = np.random.default_rng(7)
    groups = {"all": people_all}
    if len(people_all) >= 2 * group:
        perm = rng.permutation(people_all).tolist()
        for i in range(len(perm) // group):
            groups[f"g{i}"] = sorted(perm[i * group:(i + 1) * group])
    res = dict(corpus=corpus, people=len(people_all), K=K, rank=c["rank"], channels=int(c["X"].shape[1]), train_windows=nlev, sessions=[], groups={k: len(v) for k, v in groups.items()})
    for var in ("full", "rk"):
        F = FE[var]
        priors = {v: np.asarray(F[v][tr_rows], np.float64).mean(0) for v in VIEWS}
        heads = {n: {v: {} for v in VIEWS} for n in nlev}
        for pi, p in enumerate(people_all):
            rows = np.flatnonzero((subj == p) & (sess == 1))
            rows = rows[np.argsort(c["order"][rows])]
            for n in nlev:
                rr = rows[:n] if n < len(rows) else rows
                if n < len(rows) and len(np.unique(y[rr])) < K:
                    rr = rows
                for v in VIEWS:
                    heads[n][v][p] = fit_head(np.asarray(F[v][rr], np.float64), y[rr], priors[v], K, pi)
        log(f"[{corpus}] {var}: heads fitted {time.time() - t0:.0f} s")
        for gname, gp in groups.items():
            if len(gp) > 12:
                calibrate = False   # 50+ leave-one-person-out router fits are too slow here; stated in the report
            else:
                calibrate = True
            rows = tr_rows[np.isin(subj[tr_rows], gp)]
            router = fit_router(np.asarray(F[ROUTER_VIEW][rows], np.float64), subj[rows], gp, calibrate)
            log(f"[{corpus}] {var} {gname}: router fitted ({len(gp)} people, calibrated {calibrate}) {time.time() - t0:.0f} s")
            for p, s in testers:
                if p not in gp:
                    continue
                te = np.flatnonzero((subj == p) & (sess == s))
                te = te[np.argsort(c["order"][te])]
                orders = [("chrono", te)] + [(f"perm{d}", np.random.default_rng(100 + d).permutation(te)) for d in range(n_perm)]
                for oname, o in orders:
                    Fte = {v: F[v][np.sort(o)][np.argsort(np.argsort(o))] for v in VIEWS}
                    for n in nlev:
                        if n != nlev[-1] and (gname not in ("all", "g0") or oname not in ("chrono", "perm0")):
                            continue
                        r = stream(Fte, y[o], {v: heads[n][v] for v in VIEWS} if n == nlev[-1] else {v: {**heads[nlev[-1]][v], p: heads[n][v][p]} for v in VIEWS}, priors, router, gp, p, K)
                        res["sessions"].append(dict(variant=var, group=gname, n_people=len(gp), person=p, session=int(s), order=oname, n_train=n, **r))
        json.dump(res, open(f"{C3}/proxy-{name}.json", "w"))
    return res


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 and int(sys.argv[2]) > 0 else None, swap=len(sys.argv) > 3 and sys.argv[3] == "swap")
