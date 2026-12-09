"""Cloud replay library: the exact CPU replay of the recorded gated-v28 fold packages without the Mac's caches.

The replay code of the project (track2/insession_r11_lib, insession_r16_lib, stack_v27_lib, stack_v29_lib ...) addresses the repository by the
Mac's absolute path and reads derived inputs from the Mac's .cache.  This module gives the same replay everywhere:

  layout(root, known, pop)   builds the directory tree those modules expect under `root` out of the Modal volumes (symbolic links):
        <root>/.cache/track2/r11/dump          <- pnpl-track2-known:/R11/dump                (round-11 recordings of the real fold packages)
        <root>/.cache/track2/runtype/g28       <- pnpl-track2-pop:/runs/runtype-cache/g28    (the v28 composition's extra Gram matrices per fold:
                                                  population metric Om41 / Dm41 / Em, rank-20 views Om20 / Dm20; track2/runtype_replay.build28)
        <root>/.cache/track2/stack-v27         <- pnpl-track2-known:/R11/sf                  (recognised splits: blend and gate under the deep
                                                  recognition rule, sf-t97n20-<split>-<mode>-<seed>.npz; track2/stack_v27_lib.sf_inputs)
        <root>/.cache/track2/loso|known/<fold>/stream  <- pnpl-track2-known:/<fold>/stream   (outputs of the real packages, for the check)
        <root>/data/track2/official/proteus_windows_uv.npz                                     (labels, runs, cells; the signals are not needed)
  use_root(root)             makes every track2 module resolve the Mac's path to `root` (an import hook that rewrites the path constant in the
                             module source at import; nothing on disk is edited).  Not needed when `root` IS the Mac's path (Modal containers
                             create it); needed on machines where that path cannot be created (the VM).  Call it before importing track2.*.
  inputs(fold, mode, seed)   -> (sessions, engine options): track2/stack_v29_lib.prep, i.e. insession_r16_lib._inputs(.., 'm2') plus the
                             recognised-stream stack; the extra Gram matrices come from the g28 file instead of the round-15 caches
                             (the dictionary insession_r15_run._G is filled in advance; no line of the replay code is copied).
  replay(fold, mode, seed, variants, save=None, want=())   one recorded pass through every variant.
        variants  {name: options}.  Options are engine keyword arguments on top of the v28 baseline (JSON types are enough: lists for tuples),
                  plus the reserved keys
                    "engine"   "v29" (default: track2/stack_v29_lib.engine, = the round-18 / round-16 engine with every new option off) |
                               "e16" | "e18" | "<module>:<function>" (any callable engine(inp, **kw) -> (out, diag) or out)
                    "prep"     "<module>:<function>"  called as f(sessions, kw, fold, mode, seed) -> (sessions, kw) before the engine
                               (substitute a teacher, add a Gram matrix ...)
                    "post"     "<module>:<function>"  called as f(out, diag, session, fold, mode, seed, j) -> out after the engine
                    "keep" / "record"  list of diagnostic keys (second return value of the engine) to store per window next to the output
                    "engine_keep"  passed to the engine as its own option `keep` (heads that stay on for a recognised stream), which the
                               reserved key "keep" hides
        -> {name: dict(score, cells, ses, bins, same_pkg, n, npz)}; with save=<dir> per variant one file <dir>/<name>/<fold>__<mode>-<seed>.npz
           holding rows, sess, pos, y, run, out (n, 3) and, if the real package's output of the pass is available, pkg (n, 3)
  ORDERS, PASSES             the orders and draws of the stack study: 1 chronological, 1 by task, 10 random permutations, 5 runs shuffled
Scores: the official metric (balanced accuracy per person x session x interface cell, mean over the cells of the fold), as insession_r11_lib.score.
Launcher: track2/cloud_replay_modal.py."""
import importlib, importlib.abc, importlib.machinery, json, os, sys
try: import numpy as np
except ImportError: np = None          # the Modal CLI's own interpreter has no numpy: the constants, summarise-free helpers and line() still work

MAC = '/tmp/pnpl-track2/eeg-foundation-challenge'
PEOPLE = [f'P{i:02d}' for i in range(1, 11)]; FOLDS = [f'LOSO-{p}' for p in PEOPLE]; KNOWN = ['S1k2', 'S1k3']
ORDERS = {'chronological': [('chrono', 0)], 'grouped by task': [('task', 0)], 'random permutation': [('shuffle', s) for s in range(10)], 'runs shuffled': [('runshuffle', s) for s in range(5)]}
MODES = {'chrono': 'chronological', 'task': 'grouped by task', 'shuffle': 'random permutation', 'runshuffle': 'runs shuffled'}
PASSES = [o for v in ORDERS.values() for o in v]
BINS = [(0, 12), (12, 30), (30, 60), (60, 90), (90, 130), (130, 400)]
PKG = {'S1k2': ('known', 'n-v27rspe'), 'S1k3': ('known', 'n-v27rs')}          # the real v28 runs: strangers ('loso', 'n-v27rs')
_ROOT = [MAC]


class _Loader(importlib.machinery.SourceFileLoader):
    def path_stats(self, path): raise OSError('no byte-code cache for re-rooted modules')
    def get_data(self, path):
        d = super().get_data(path); return d.replace(MAC.encode(), _ROOT[0].encode()) if path.endswith('.py') else d


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if not name.startswith('track2.'): return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and isinstance(spec.loader, importlib.machinery.SourceFileLoader): spec.loader = _Loader(spec.loader.name, spec.loader.path)
        return spec


def use_root(root):
    root = os.path.abspath(root); _ROOT[0] = root
    if root != MAC and not any(isinstance(f, _Finder) for f in sys.meta_path):
        bad = [m for m in sys.modules if m.startswith('track2.') and m not in ('track2.cloud_replay', 'track2.cloud_replay_modal')]
        assert not bad, f'use_root must be called before importing other track2 modules: {bad[:5]}'
        sys.meta_path.insert(0, _Finder())
    return root


def layout(root=MAC, known='/known', pop='/pop', data=None, harness=None):
    """the tree the replay modules expect, linked to the mounted volumes; returns the list of expected inputs that are missing."""
    c = f'{root}/.cache/track2'
    for d in (f'{c}/r11', f'{c}/runtype', f'{c}/loso', f'{c}/known', f'{root}/data/track2/official', f'{root}/vendor'): os.makedirs(d, exist_ok=True)
    links = [(f'{known}/R11/dump', f'{c}/r11/dump'), (f'{pop}/runs/runtype-cache/g28', f'{c}/runtype/g28'), (f'{known}/R11/sf', f'{c}/stack-v27')]
    if data: links.append((data, f'{root}/data/track2/official/proteus_windows_uv.npz'))
    if harness: links.append((harness, f'{root}/vendor/competition-main'))
    for f in FOLDS + KNOWN:
        os.makedirs(f"{c}/{PKG.get(f, ('loso',))[0]}/{f}", exist_ok=True); links.append((f'{known}/{f}/stream', f"{c}/{PKG.get(f, ('loso',))[0]}/{f}/stream"))
    for src, dst in links:
        if os.path.exists(src) and not os.path.lexists(dst): os.symlink(src, dst)
    return [src for src, dst in links if not os.path.exists(dst)]


def _fn(spec):
    m, f = spec.split(':'); return getattr(importlib.import_module(m), f)


def _engine(name):
    if name in (None, 'v29'): from track2.stack_v29_lib import engine; return engine
    if name == 'e18': from track2.insession_r18_engine import engine; return engine
    if name == 'e16': from track2.insession_r16_engine import engine; return engine
    return _fn(name)


def missing(fold, root=None):
    """inputs of a fold that are not there (paths under the root)."""
    root = root or _ROOT[0]; c = f'{root}/.cache/track2'
    need = [f'{c}/r11/dump/{fold}/{m}-{s}.npz' for m, s in PASSES] + [f'{c}/runtype/g28/{fold}.npz', f'{root}/data/track2/official/proteus_windows_uv.npz']
    if fold in KNOWN: need += [f'{c}/stack-v27/sf-t97n20-{fold}-{m}-{s}.npz' for m, s in PASSES]
    return [p for p in need if not os.path.exists(p)]


def inputs(fold, mode, seed):
    """engine inputs and options of the v28 baseline for one recorded pass (= track2/stack_v29_lib.prep(fold, mode, seed))."""
    from track2 import insession_r15_run as r15
    from track2.stack_v29_lib import prep
    if fold not in r15._G:
        z = np.load(f'{_ROOT[0]}/.cache/track2/runtype/g28/{fold}.npz'); r15._G[fold] = ({k: z[k] for k in z.files}, {int(g): i for i, g in enumerate(z['rows'])})
    return prep(fold, mode, seed)


def package_output(fold, mode, seed):
    """the real v28 package's posteriors of the pass {row: (3,)} or None."""
    base, var = PKG.get(fold, ('loso', 'n-v27rs')); fp = f'{_ROOT[0]}/.cache/track2/{base}/{fold}/stream/{var}__{mode}.json'
    if not os.path.exists(fp): return None
    d = json.load(open(fp))['passes'][seed]; assert d.get('seed', seed) == seed, (fold, mode, seed, d.get('seed'))
    return dict(zip(d['rows'], np.asarray(d['P'], float)))


def cells(rows, prob):
    from sklearn.metrics import balanced_accuracy_score as bas
    from track2.insession_r11_lib import meta
    M = meta(); rows = np.asarray(rows); key = np.array([f'{s}|{e}|{c}' for s, e, c in zip(M['subject'][rows], M['session'][rows], M['context'][rows])]); y = M['y'][rows]; pred = prob.argmax(1)
    return {k: 100 * float(bas(y[key == k], pred[key == k])) for k in np.unique(key)}


def replay(fold, mode, seed, variants, save=None, want=()):
    ss, kw0 = inputs(fold, mode, seed); pk = package_output(fold, mode, seed); res = {}
    rows = np.concatenate([np.asarray(s['rows']) for s in ss]); y = np.concatenate([s['y'] for s in ss]); pos = np.concatenate([np.arange(len(s['rows'])) for s in ss])
    sess = np.concatenate([np.full(len(s['rows']), j) for j, s in enumerate(ss)]); run = np.concatenate([s['run'] for s in ss])
    P = np.array([pk[int(r)] for r in rows]) if pk is not None else None
    for name, opt in variants.items():
        opt = dict(opt); eng = _engine(opt.pop('engine', None)); pre, post, keep = opt.pop('prep', None), opt.pop('post', None), list(opt.pop('keep', [])) + list(opt.pop('record', [])) + list(want)
        if 'engine_keep' in opt: opt['keep'] = opt.pop('engine_keep')
        s2, kw = (_fn(pre)([dict(s) for s in ss], dict(kw0), fold, mode, seed) if pre else (ss, kw0)); kw = dict(kw, **opt); outs = []; extra = {}
        for j, s in enumerate(s2):
            o = eng(s, **kw); o, dg = o if isinstance(o, tuple) else (o, {})
            if post: o = _fn(post)(o, dg, s, fold, mode, seed, j)
            outs.append(np.asarray(o, float))
            for k in keep:
                if dg.get(k) is not None: extra.setdefault(k, []).append(np.asarray(dg[k]))
        out = np.concatenate(outs); cl = cells(rows, out); ok = out.argmax(1) == y; ses = {}
        for k, x in cl.items(): ses.setdefault('|'.join(k.split('|')[:2]), []).append(x)
        r = dict(score=float(np.mean(list(cl.values()))), cells=cl, ses={k: float(np.mean(x)) for k, x in ses.items()}, n=int(len(y)),
                 bins=[[int(ok[(pos >= a) & (pos < b)].sum()), int(((pos >= a) & (pos < b)).sum())] for a, b in BINS], pred=''.join(map(str, out.argmax(1).tolist())))
        if P is not None: r['same_pkg'] = int((out.argmax(1) == P.argmax(1)).sum()); r['pkg_score'] = float(np.mean(list(cells(rows, P).values()))); r['max_abs_diff_pkg'] = float(np.abs(out - P).max())
        if save:
            d = f'{save}/{name}'; os.makedirs(d, exist_ok=True); fp = f'{d}/{fold}__{mode}-{seed}.npz'; tmp = f'{fp}.{os.getpid()}.tmp.npz'
            np.savez_compressed(tmp, rows=rows, sess=sess, pos=pos, y=y, run=run, out=out, **({'pkg': P} if P is not None else {}), **{f'x_{k}': np.concatenate(v) for k, v in extra.items() if len(v) == len(s2)})
            os.replace(tmp, fp); r['npz'] = fp
        res[name] = r
    return res


def job(j):
    """pool worker: (fold, mode, seed, variants, save) -> (fold, mode, seed, results)."""
    fold, mode, seed, variants, save = j
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception: pass
    return fold, mode, seed, replay(fold, mode, seed, variants, save)


def summarise(results, variants, ref=None):
    """results {variant: {fold: {'<mode>-<seed>': result}}} -> per variant and order: mean over the folds (stranger folds and recognised splits
    separately), per fold, per draw, the share of windows with the real package's decision, and the change against `ref` on identical passes."""
    out = {}
    for name in variants:
        R = results.get(name, {}); o = {}
        for group, folds in (('strangers', [f for f in FOLDS if f in R]), *((k, [k]) for k in KNOWN if k in R)):
            g = {}
            for kind, ps in ORDERS.items():
                ps = [p for p in ps if all(f'{p[0]}-{p[1]}' in R[f] for f in folds)]
                if not ps or not folds: continue
                per = np.array([[R[f][f'{m}-{s}']['score'] for f in folds] for m, s in ps]); d = dict(mean=float(per.mean()), per_fold=dict(zip(folds, per.mean(0).round(3).tolist())), draws=per.mean(1).round(3).tolist(), n_draws=len(ps), n_folds=len(folds))
                rr = [R[f][f'{m}-{s}'] for f in folds for m, s in ps]
                if all('same_pkg' in x for x in rr): d['same_decision_as_package'] = float(sum(x['same_pkg'] for x in rr) / sum(x['n'] for x in rr)); d['package_mean'] = float(np.mean([[R[f][f'{m}-{s}']['pkg_score'] for f in folds] for m, s in ps]))
                d['bins'] = [[int(sum(x['bins'][b][0] for x in rr)), int(sum(x['bins'][b][1] for x in rr))] for b in range(len(BINS))]
                if ref and ref != name and ref in results and all(f in results[ref] and all(f'{m}-{s}' in results[ref][f] for m, s in ps) for f in folds):
                    pr = np.array([[results[ref][f][f'{m}-{s}']['score'] for f in folds] for m, s in ps]); gp = (per - pr).mean(0); gd = (per - pr).mean(1)
                    d['gain'] = float((per - pr).mean()); d['gain_per_fold'] = dict(zip(folds, gp.round(3).tolist())); d['folds_up'] = int((gp > 0.05).sum()); d['folds_down'] = int((gp < -0.05).sum())
                    d['se_draws'] = float(gd.std(ddof=1) / np.sqrt(len(gd))) if len(gd) > 1 else None; d['sem_folds'] = float(gp.std(ddof=1) / np.sqrt(len(gp))) if len(gp) > 1 else None
                    d['windows_changed'] = int(sum(sum(a != b for a, b in zip(R[f][f'{m}-{s}']['pred'], results[ref][f][f'{m}-{s}']['pred'])) for f in folds for m, s in ps))
                g[kind] = d
            if g: o[group] = g
        out[name] = o
    return out


def line(summary, name, group='strangers', key='mean'):
    g = summary.get(name, {}).get(group, {}); return ' / '.join(('%.2f' % g[k][key]) if (k in g and g[k].get(key) is not None) else '  -  ' for k in ORDERS)
