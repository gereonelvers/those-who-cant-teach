"""v31-recgap, stage 2b: rule families on the package's OWN recogniser arrays, judged over repeated halvings of the people.

  .venv/bin/python -m track2.v31_recgap_stage2b stats        -> .cache/track2/v31-recgap/s2b/<gallery>.npz
  .venv/bin/python -m track2.v31_recgap_stage2b eval         -> .cache/track2/v31-recgap/stage2b.json (+ table on stdout)
  .venv/bin/python -m track2.v31_recgap_stage2b or           -> .cache/track2/v31-recgap/stage2b-or.json (the rules inside the either-or with the router)

Why: stage 2 (track2/v31_recgap_stage2.py) chose on half A and reported on half B, and the cosine statistic that led on A
did not keep its newcomer rate on B.  The newcomer rate of every rule is carried by two to four look-alike people per
half, so one split cannot rank rules.  Here every rule keeps the package's fitted arrays (rec_T, rec_M of
known4_fit.rec_weights; nothing is refitted and nothing needs other people's sessions) and changes only the statistic
that is compared with the threshold:
  e     the package's ratio (noise-corrected squared distance to the nearest person / rec_R)
  c     1 - cosine between the stream's running mean and a person mean (projected coordinates, origin = the gallery's
        grand mean) / median over gallery people of that value to the nearest other person
  beta  sharpening by the second-best person: u = s x (s / s_second) ** beta
  rules "e" (package), "e|b0.5", "e|b1", "c", "c|b1", "gm" = sqrt(e x c_at_e) (c_at_e: cosine statistic of the person the
        package names), "gm|b1" = gm of the two sharpened statistics, "and<t>" = gate = min(package gate with thresholds
        (0.8 t, t), cosine gate on the named person)
`stats`: the 36 galleries of 10 of stage 1 (62 people; 10 returning and 52 newcomer people each; sessions 2 to 6; two
random permutations and recording order).  `eval`: 200 random halvings of the 62 people.  In each, a rule's single
threshold tau (gate = clip((tau - u) / (0.2 tau), 0, 1)) is set so that the share of newcomer windows with the gate open
at all, among the newcomer streams of the people of the FIRST half, equals the package's share there (tau 0.5); it is
then applied to the streams of the people of the SECOND half (returning and newcomer).  A gallery holds people of both
halves; the people whose streams are scored never contributed a stream to the choice of tau.
"""

import glob
import json
import os
import sys
import time

import numpy as np

from track2 import v31_recgap_lib as L

OUT = L.CV + "/s2b"
PASSES = ("perm1", "perm2", "chrono")
RULES = ("e", "e|b0.5", "e|b1", "e|b2", "c", "c|b1", "gm", "gm|b1", "and0.6", "and0.7", "and0.8", "and1.0")


def one(a):
    tag, grp = a
    from threadpoolctl import threadpool_limits
    from track2.known4_rec import GaussRec
    t0 = time.time()
    fp = f"{OUT}/{tag}.npz"
    if os.path.exists(fp):
        return tag, 0.0
    with threadpool_limits(1):
        B = L.load(le=False)
        grp = sorted(grp)
        rows = np.sort(np.concatenate([B["rows_of"][p * 100 + 1] for p in grp]))
        rec = GaussRec(k=100).fit(np.asarray(B["pow"][rows], np.float64), B["subj"][rows], B["sess"][rows], B["run"][rows])
        M = rec.M
        Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
        Dc = 1 - Mn @ Mn.T
        np.fill_diagonal(Dc, np.inf)
        Rc = float(np.median(Dc.min(1)))
        sids = [p * 100 + s for p in B["people"] for s in (2, 3, 4, 5, 6)]
        true = np.array([grp.index(q // 100) if (q // 100) in grp else -1 for q in sids])
        sh = (len(sids), len(PASSES), 200)
        A = {k: np.zeros(sh, np.float32) for k in ("e1", "e2", "c1", "c2", "ce")}
        ok_e, ok_c = np.zeros(sh, bool), np.zeros(sh, bool)
        ar = np.arange(200)
        for si, q in enumerate(sids):
            r0 = B["rows_of"][q]
            pos = {int(g): i for i, g in enumerate(r0)}
            Y = rec.project(np.asarray(B["pow"][r0], np.float64))
            ps = L.passes(q, r0, B["run"])
            for pi, pn in enumerate(PASSES):
                o = np.array([pos[int(g)] for g in ps[pn]])
                top, _, d2 = L.nn_stream(Y[o], M, rec.R)
                s = np.sort(d2, 1) / rec.R
                cs = np.cumsum(Y[o], 0) / np.arange(1, 201.0)[:, None]
                dc = (1 - (cs / np.maximum(np.linalg.norm(cs, axis=1, keepdims=True), 1e-12)) @ Mn.T) / Rc
                sc = np.sort(dc, 1)
                A["e1"][si, pi], A["e2"][si, pi], A["c1"][si, pi], A["c2"][si, pi], A["ce"][si, pi] = s[:, 0], s[:, 1], sc[:, 0], sc[:, 1], dc[ar, top]
                ok_e[si, pi], ok_c[si, pi] = top == true[si], dc.argmin(1) == true[si]
        os.makedirs(OUT, exist_ok=True)
        np.savez(fp + ".tmp.npz", sids=np.array(sids), true=true, people=np.array(grp), ok_e=ok_e, ok_c=ok_c, R=rec.R, Rc=Rc, **A)
        os.replace(fp + ".tmp.npz", fp)
    return tag, time.time() - t0


def stats():
    from multiprocessing import get_context
    B = L.load(le=False)
    jobs = [(tag, grp) for tag, G, grp in L.galleries(B["people"]) if G == 10]
    t0 = time.time()
    with get_context("spawn").Pool(6) as pool:
        for tag, s in pool.imap_unordered(one, jobs, chunksize=1):
            print(f"{tag}: {s:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)


def rule_stats(Z, rule):
    """-> u (streams, passes, windows), name right, and for the "and" rules the pair (e, ce)"""
    sharp = lambda a, b, beta: a * (a / np.maximum(b, 1e-9)) ** beta
    if rule.startswith("e"):
        beta = float(rule.split("|b")[1]) if "|b" in rule else 0.0
        return sharp(Z["e1"], Z["e2"], beta), Z["ok_e"]
    if rule.startswith("c"):
        beta = float(rule.split("|b")[1]) if "|b" in rule else 0.0
        return sharp(Z["c1"], Z["c2"], beta), Z["ok_c"]
    if rule == "gm":
        return np.sqrt(Z["e1"] * np.maximum(Z["ce"], 0)), Z["ok_e"]
    if rule == "gm|b1":
        return np.sqrt(sharp(Z["e1"], Z["e2"], 1.0) * sharp(np.maximum(Z["c1"], 0), Z["c2"], 1.0)), Z["ok_e"] & Z["ok_c"]
    raise ValueError(rule)


def gate(u, tau):
    g = np.clip((tau - u) / (0.2 * tau), 0.0, 1.0)
    g[..., 0] = 0.0
    return g


def evaluate(n_split=200):
    fs = sorted(glob.glob(f"{OUT}/*.npz"))
    Zs = [np.load(f) for f in fs]
    Z = {k: np.concatenate([z[k] for z in Zs]).astype(np.float64 if k not in ("ok_e", "ok_c") else bool) for k in ("e1", "e2", "c1", "c2", "ce", "ok_e", "ok_c")}
    sid = np.concatenate([z["sids"] for z in Zs]); true = np.concatenate([z["true"] for z in Zs])
    person = sid // 100; gap = sid % 100 - 1; ret = true >= 0; new = ~ret
    people = np.unique(person)
    print(len(fs), "galleries;", int(ret.sum()), "returning and", int(new.sum()), "newcomer streams", flush=True)
    # per stream, on a grid of thresholds: newcomer share of windows open at all (perm, chrono); returning mean right gate and end states
    U = {}
    for rule in RULES:
        if rule.startswith("and"):
            continue
        U[rule] = rule_stats(Z, rule)
    grids = {r: np.quantile(U[r][0][new][:, :2, 1:], np.linspace(0.0005, 0.25, 400)) for r in U}
    tab = {}
    for r, (u, ok) in U.items():
        taus = np.unique(np.r_[grids[r], 0.5] if r == "e" else grids[r])
        T = dict(tau=taus, new_any=np.zeros((len(taus), new.sum())), new_any_ch=np.zeros((len(taus), new.sum())), new_over20=np.zeros((len(taus), new.sum())),
                 ret_gate=np.zeros((len(taus), ret.sum())), ret_gate_ch=np.zeros((len(taus), ret.sum())), ret_open=np.zeros((len(taus), ret.sum())), ret_open30=np.zeros((len(taus), ret.sum())),
                 ret_wrong=np.zeros((len(taus), ret.sum())))
        for i, t in enumerate(taus):
            g = gate(u, t)
            T["new_any"][i] = (g[new][:, :2] > 0).mean((1, 2)); T["new_any_ch"][i] = (g[new][:, 2] > 0).mean(1); T["new_over20"][i] = ((g[new][:, :2] > 0).mean(2) > 0.2).mean(1)
            gr = g[ret] * ok[ret]
            T["ret_gate"][i] = gr[:, :2].mean((1, 2)); T["ret_gate_ch"][i] = gr[:, 2].mean(1); T["ret_wrong"][i] = (g[ret] * ~ok[ret])[:, :2].mean((1, 2))
            T["ret_open"][i] = ((u[ret][:, :2, -1] <= 0.8 * t) & ok[ret][:, :2, -1]).mean(1); T["ret_open30"][i] = ((u[ret][:, :2, 29] <= 0.8 * t) & ok[ret][:, :2, 29]).mean(1)
        tab[r] = T
    for te in (0.6, 0.7, 0.8, 1.0):                 # conjunction: package gate at (0.8 te, te) x cosine gate on the named person at (0.8 tc, tc)
        ge = gate(Z["e1"], te)
        taus = np.quantile(Z["ce"][new][:, :2, 1:], np.linspace(0.0005, 0.6, 400))
        T = {k: np.zeros((len(taus), (new if k.startswith("new") else ret).sum())) for k in ("new_any", "new_any_ch", "new_over20", "ret_gate", "ret_gate_ch", "ret_open", "ret_open30", "ret_wrong")}
        T["tau"] = taus
        for i, t in enumerate(taus):
            g = np.minimum(ge, gate(Z["ce"], t))
            T["new_any"][i] = (g[new][:, :2] > 0).mean((1, 2)); T["new_any_ch"][i] = (g[new][:, 2] > 0).mean(1); T["new_over20"][i] = ((g[new][:, :2] > 0).mean(2) > 0.2).mean(1)
            gr = g[ret] * Z["ok_e"][ret]
            T["ret_gate"][i] = gr[:, :2].mean((1, 2)); T["ret_gate_ch"][i] = gr[:, 2].mean(1); T["ret_wrong"][i] = (g[ret] * ~Z["ok_e"][ret])[:, :2].mean((1, 2))
            T["ret_open"][i] = ((g[ret][:, :2, -1] >= 1.0) & Z["ok_e"][ret][:, :2, -1]).mean(1); T["ret_open30"][i] = ((g[ret][:, :2, 29] >= 1.0) & Z["ok_e"][ret][:, :2, 29]).mean(1)
        tab[f"and{te:g}"] = T
    pn, pr, gr_ = person[new], person[ret], gap[ret]
    rng = np.random.default_rng(31500)
    acc = {r: {k: [] for k in ("tau", "ret_gate", "d_gate", "d_gate_gap1", "d_gate_gap25", "ret_open", "d_open", "ret_open30", "d_open30", "new_any", "base_new_any", "new_over20", "base_new_over20", "d_gate_ch", "new_any_ch",
                               "base_new_any_ch", "ret_wrong", "d_gate_se")} for r in tab}
    i05 = int(np.argmin(np.abs(tab["e"]["tau"] - 0.5)))
    for s in range(n_split):
        perm = rng.permutation(people); h1, h2 = perm[:31], perm[31:]
        n1, n2, r2 = np.isin(pn, h1), np.isin(pn, h2), np.isin(pr, h2)
        target = tab["e"]["new_any"][i05][n1].mean()
        for r, T in tab.items():
            rate = T["new_any"][:, n1].mean(1)
            i = i05 if r == "e" else int(max(np.searchsorted(rate, target, side="right") - 1, 0))
            a = acc[r]
            d = T["ret_gate"][i][r2] - tab["e"]["ret_gate"][i05][r2]
            pm = np.array([d[pr[r2] == q].mean() for q in h2])
            a["tau"].append(T["tau"][i]); a["ret_gate"].append(T["ret_gate"][i][r2].mean()); a["d_gate"].append(d.mean()); a["d_gate_se"].append(pm.std(ddof=1) / np.sqrt(len(pm)))
            a["d_gate_gap1"].append(d[gr_[r2] == 1].mean()); a["d_gate_gap25"].append(d[gr_[r2] >= 2].mean())
            a["ret_open"].append(T["ret_open"][i][r2].mean()); a["d_open"].append((T["ret_open"][i][r2] - tab["e"]["ret_open"][i05][r2]).mean())
            a["ret_open30"].append(T["ret_open30"][i][r2].mean()); a["d_open30"].append((T["ret_open30"][i][r2] - tab["e"]["ret_open30"][i05][r2]).mean())
            a["new_any"].append(T["new_any"][i][n2].mean()); a["base_new_any"].append(tab["e"]["new_any"][i05][n2].mean())
            a["new_over20"].append(T["new_over20"][i][n2].mean()); a["base_new_over20"].append(tab["e"]["new_over20"][i05][n2].mean())
            a["d_gate_ch"].append((T["ret_gate_ch"][i][r2] - tab["e"]["ret_gate_ch"][i05][r2]).mean()); a["new_any_ch"].append(T["new_any_ch"][i][n2].mean()); a["base_new_any_ch"].append(tab["e"]["new_any_ch"][i05][n2].mean())
            a["ret_wrong"].append(T["ret_wrong"][i][r2].mean())
    res = {}
    for r, a in acc.items():
        a = {k: np.array(v) for k, v in a.items()}
        ex = a["new_any"] - a["base_new_any"]
        res[r] = dict(tau_median=round(float(np.median(a["tau"])), 3), tau_q10=round(float(np.quantile(a["tau"], 0.1)), 3), tau_q90=round(float(np.quantile(a["tau"], 0.9)), 3),
                      ret_gate=round(100 * a["ret_gate"].mean(), 1), d_gate=round(100 * a["d_gate"].mean(), 1), d_gate_sd_over_splits=round(100 * a["d_gate"].std(), 1), d_gate_se_people=round(100 * a["d_gate_se"].mean(), 1),
                      d_gate_q10=round(100 * float(np.quantile(a["d_gate"], 0.1)), 1), d_gate_q90=round(100 * float(np.quantile(a["d_gate"], 0.9)), 1), splits_gain_positive=round(100 * float((a["d_gate"] > 0).mean())),
                      d_gate_gap1=round(100 * a["d_gate_gap1"].mean(), 1), d_gate_gap25=round(100 * a["d_gate_gap25"].mean(), 1), ret_open=round(100 * a["ret_open"].mean(), 1), d_open=round(100 * a["d_open"].mean(), 1),
                      ret_open30=round(100 * a["ret_open30"].mean(), 1), d_open30=round(100 * a["d_open30"].mean(), 1), new_any=round(100 * a["new_any"].mean(), 2), base_new_any=round(100 * a["base_new_any"].mean(), 2),
                      new_any_excess_q50=round(100 * float(np.median(ex)), 2), new_any_excess_q90=round(100 * float(np.quantile(ex, 0.9)), 2), new_any_excess_max=round(100 * float(ex.max()), 2),
                      splits_new_above_base=round(100 * float((ex > 0).mean())), splits_new_above_1p5x=round(100 * float((a["new_any"] > 1.5 * a["base_new_any"]).mean())),
                      new_over20=round(100 * a["new_over20"].mean(), 2), base_new_over20=round(100 * a["base_new_over20"].mean(), 2), d_gate_chrono=round(100 * a["d_gate_ch"].mean(), 1),
                      new_any_chrono=round(100 * a["new_any_ch"].mean(), 2), base_new_any_chrono=round(100 * a["base_new_any_ch"].mean(), 2), ret_wrong=round(100 * a["ret_wrong"].mean(), 3))
    # all 62 people, the rule's threshold matched on all (in-sample; for the definition that would be written down)
    full = {}
    target = tab["e"]["new_any"][i05].mean()
    for r, T in tab.items():
        rate = T["new_any"].mean(1)
        i = i05 if r == "e" else int(max(np.searchsorted(rate, target, side="right") - 1, 0))
        d = T["ret_gate"][i] - tab["e"]["ret_gate"][i05]
        pm = np.array([d[pr == q].mean() for q in people])
        full[r] = dict(tau=round(float(T["tau"][i]), 3), ret_gate=round(100 * T["ret_gate"][i].mean(), 1), d_gate=round(100 * d.mean(), 1), d_gate_se=round(100 * pm.std(ddof=1) / np.sqrt(len(pm)), 1), people_up=int((pm > 1e-9).sum()),
                       people_down=int((pm < -1e-9).sum()), ret_open_by_gap=[round(100 * float(T["ret_open"][i][gr_ == g].mean()), 1) for g in (1, 2, 3, 4, 5)], ret_gate_by_gap=[round(100 * float(T["ret_gate"][i][gr_ == g].mean()), 1) for g in (1, 2, 3, 4, 5)],
                       new_any=round(100 * T["new_any"][i].mean(), 2), new_over20=round(100 * T["new_over20"][i].mean(), 2))
    json.dump(dict(halvings=res, all_people=full, n_split=n_split), open(L.CV + "/stage2b.json", "w"), indent=1)
    print("rule | tau median (10%-90%) | returning gate on the right person (report half) | change vs package: mean [10%, 90% of splits] (s.e. over people within a split), splits positive | gap 1 / gaps 2-5 | open after 200: change | open after 30: change | newcomers windows open: rule vs package | excess median / 90% / max | splits above package / above 1.5x | over20: rule vs package | recording order: change, newcomers rule vs package | wrong")
    for r, v in res.items():
        print(f"{r:8s} | {v['tau_median']:.3f} ({v['tau_q10']:.3f}-{v['tau_q90']:.3f}) | {v['ret_gate']:.1f} | {v['d_gate']:+.1f} [{v['d_gate_q10']:+.1f}, {v['d_gate_q90']:+.1f}] ({v['d_gate_se_people']:.1f}), {v['splits_gain_positive']}% | {v['d_gate_gap1']:+.1f} / {v['d_gate_gap25']:+.1f} | {v['ret_open']:.1f} ({v['d_open']:+.1f}) | {v['ret_open30']:.1f} ({v['d_open30']:+.1f}) | "
              f"{v['new_any']:.2f} vs {v['base_new_any']:.2f} | {v['new_any_excess_q50']:+.2f} / {v['new_any_excess_q90']:+.2f} / {v['new_any_excess_max']:+.2f} | {v['splits_new_above_base']}% / {v['splits_new_above_1p5x']}% | {v['new_over20']:.2f} vs {v['base_new_over20']:.2f} | {v['d_gate_chrono']:+.1f}, {v['new_any_chrono']:.2f} vs {v['base_new_any_chrono']:.2f} | {v['ret_wrong']:.3f}")
    print("all 62 people, threshold matched in-sample:")
    for r, v in full.items():
        print(f"{r:8s} tau {v['tau']:.3f} gate {v['ret_gate']:.1f} ({v['d_gate']:+.1f}, s.e. {v['d_gate_se']:.1f}; {v['people_up']} up / {v['people_down']} down) gate by gap {v['ret_gate_by_gap']} open200 by gap {v['ret_open_by_gap']} | newcomers {v['new_any']:.2f} over20 {v['new_over20']:.2f}")




def either_or(taus=(("e", 0.5), ("e|b1", 0.314), ("gm|b1", 0.338), ("c|b1", 0.283))):
    """the rules inside the either-or with the classical router (stage-1 files hold the router of the same 36 galleries):
    mean routing gate on the right person, streams missed (mean right gate of both routes < 0.2), by gap; random permutation"""
    out = {}
    rows = {r: [] for r, _ in taus}
    for f in sorted(glob.glob(f"{OUT}/*.npz")):
        z = np.load(f)
        s1 = np.load(L.CV + "/s1/" + os.path.basename(f))
        assert np.array_equal(z["sids"], s1["sids"])
        true = z["true"]; ret = true >= 0
        Zd = {k: z[k].astype(np.float64) if not k.startswith("ok") else z[k] for k in ("e1", "e2", "c1", "c2", "ce", "ok_e", "ok_c")}
        rg = np.clip((s1["rconf"][:, 1:3].astype(np.float64) - 0.95) / 0.05, 0, 1) ** 3          # stage-1 passes: chrono, perm1, perm2, runs
        rok = s1["rtop"][:, 1:3] == true[:, None, None]
        for r, tau in taus:
            u, ok = rule_stats(Zd, r)
            g = gate(u[:, :2], tau); ok = ok[:, :2]
            right = np.where(g > rg, g * ok, rg * rok)
            kn = np.maximum(g * ok, rg * rok)
            for si in np.flatnonzero(ret):
                rows[r].append((int(z["sids"][si]) // 100, int(z["sids"][si]) % 100 - 1, float((g * ok)[si].mean()), float(right[si].mean()), float((kn[si].mean(-1) < 0.2).mean()), float(((g * ok)[si].mean(-1) < 0.2).mean()),
                                float(((rg * rok)[si].mean(-1) < 0.2).mean())))
    for r, _ in taus:
        A = np.array(rows[r]); p, gp = A[:, 0], A[:, 1]
        d = {}
        for g in (1, 2, 3, 4, 5, "all"):
            q = (gp == g) if g != "all" else np.ones(len(A), bool)
            se = lambda v: [round(100 * float(v[q].mean()), 1), round(100 * float(np.array([v[q & (p == u)].mean() for u in np.unique(p[q])]).std(ddof=1) / np.sqrt(len(np.unique(p[q])))), 1)]
            d[str(g)] = dict(rec_gate_right=se(A[:, 2]), or_route_right=se(A[:, 3]), or_missed=se(A[:, 4]), rec_missed=se(A[:, 5]), router_missed=se(A[:, 6]))
        out[r] = d
        print(f"{r:7s} | recogniser gate right by gap: " + " / ".join(f"{d[str(g)]['rec_gate_right'][0]:.0f}" for g in (1, 2, 3, 4, 5)) + f" all {d['all']['rec_gate_right'][0]:.1f} | recogniser missed " + " / ".join(f"{d[str(g)]['rec_missed'][0]:.0f}" for g in (1, 2, 3, 4, 5)) +
              f" all {d['all']['rec_missed'][0]:.1f} | either-or routing gate right " + " / ".join(f"{d[str(g)]['or_route_right'][0]:.0f}" for g in (1, 2, 3, 4, 5)) + f" all {d['all']['or_route_right'][0]:.1f} ({d['all']['or_route_right'][1]}) | either-or missed " +
              " / ".join(f"{d[str(g)]['or_missed'][0]:.0f}" for g in (1, 2, 3, 4, 5)) + f" all {d['all']['or_missed'][0]:.1f} ({d['all']['or_missed'][1]}) | router missed all {d['all']['router_missed'][0]:.1f}")
    json.dump(out, open(L.CV + "/stage2b-or.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats()
    elif sys.argv[1] == "or":
        either_or()
    else:
        evaluate()
