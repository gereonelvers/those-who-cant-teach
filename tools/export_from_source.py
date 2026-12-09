"""Regenerate the source-derived part of this export from a commit of the team's source repository.

    python3 tools/export_from_source.py --source <clone of the source repository> --commit <commit>
    python3 tools/export_from_source.py --source <clone> --commit <commit> --extra-list docs/track2/audit/LOCAL_BACKEND_FILES.txt
    python3 tools/export_from_source.py --source <clone> --commit <commit> --out /tmp/check      # into another folder, to diff

Standard library only; needs `git`. It reads the source at the commit with `git archive` (the working tree of the clone is
not read and not changed) and writes into this repository (or --out):

  track2/           the modules the pipeline and the exported unit tests need (static closure, below), track2/__init__.py and
                    the files of TRACK2_FILES
  tests/            the test files of TESTS, and test files named in --extra-list
  scripts/, requirements-*.txt, artifacts/track2/, reports/track2/   the files of COPY, verbatim
  reports/track2/submission-1060839.json                            the ledger entry, without its free-text note
  docs/track2/METHOD.md                                             the source's file with the export note (adapt_method)
  everything named in --extra-list                                  verbatim (track2 modules also seed the closure)
  EXPORT_MANIFEST.json                                              every file with sha256, source path and status

It then applies the documented differences from the source (PATCHES; README.md, "Differences from the source commit") and
stops if a patch no longer finds its place, and it scans the result for personal paths, tokens and remarks about other teams.

Not touched: the documents written for the export (AUDIT.md, METHOD_DESCRIPTION.*, REHEARSAL.md, README.md, NOTICE.md,
docs/track2/SUBMISSION.md), tools/, config/, pyproject.toml, .gitignore, reports/track2/deep-modal-ledger.json. After a run:
update the commit and the counts in README.md, regenerate config/gated-v34b.training.json
(.venv/bin/python tools/dump_training_config.py > config/gated-v34b.training.json) and run the unit tests.

--extra-list FILE: a text file of source paths, one per line (# starts a comment), read from the source at the commit if it
is not a local file. This is how files added to the source later (for example a local training backend) are pulled in.

The closure. Seeds: SEEDS, every track2 module the exported tests import, and track2 modules of --extra-list. From each
module, every track2 module that it imports (also inside functions: that is where the cloud jobs import their training
code) or that a string outside a docstring names as `track2.<name>` or `track2/<name>` (launch commands, files added to a
job's image). Repeated until nothing is added."""
import argparse
import ast
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SEEDS = ["reproduce", "proteus_submission", "proteus_package"]
TRACK2_FILES = ["track2/__init__.py", "track2/night_port_cfg.json", "track2/proteus_windows_fingerprint.json",
                "track2/licenses/REVE_LICENSE.txt", "track2/licenses/REVE_NOTICE.txt"]
TESTS = ["download_proteus", "inception", "insession", "k3p", "night", "pcond", "personal_v13", "pop_recol", "reproduce_night",
         "reproduce_r86", "reproduce_r87", "router_bias", "v15", "v29", "v30", "v31", "v32"]
COPY = ["scripts/bootstrap.sh", "scripts/track2_publish_windows.sh", "requirements-lock.txt", "requirements-official2-lock.txt",
        "artifacts/track2/night-v34-all.pt", "artifacts/track2/pnpl-proteus-gated-v34b.sha256",
        "artifacts/track2/pnpl-proteus-gated-v34c.sha256", "artifacts/track2/pnpl-proteus-gated-v34t4.sha256",
        "reports/track2/chain-v34b.md", "reports/track2/chain-v34-rebuild.md", "reports/track2/chain-v34-rebuild.json",
        "reports/track2/chain-v34-rebuild2.json"]
LEDGER, SUBMISSION_ID = "reports/track2/codabench-submissions.json", 1060839
EXPORT_REPO = "gereonelvers/eeg-challenge-2026-track2-audit"
SOURCE_REPO = "gereonelvers/eeg-foundation-challenge-2026"
LEAD = EXPORT_REPO[:6].capitalize()                 # the team lead's first name, as the source documents write it
# the path of the development checkout on the team lead's laptop, a constant in some research modules
DEV_ROOT = re.compile(r"/Users/[A-Za-z0-9_.-]+/Desktop/PNPL/eeg-foundation-challenge")
NEUTRAL_ROOT = "/tmp/pnpl-track2/eeg-foundation-challenge"
# written for the export, generated from the shipped ZIP or the code, or adapted by hand: never overwritten by this script
KEEP = {".gitignore", "README.md", "pyproject.toml", "reports/track2/deep-modal-ledger.json", "docs/track2/SUBMISSION.md"}
EXECUTABLE = set()      # filled by read_tree: files that are executable in the source (track2/local_backend/bin/modal is called directly)
GENERATED = {"config/gated-v34b.config.json": "shipped ZIP, weights.npz entry config_json (tools/zip_manifest.py)",
             "config/gated-v34b.members.json": "shipped ZIP (tools/zip_manifest.py)",
             "config/gated-v34b.model_card.json": "shipped ZIP, model_card.json (tools/zip_manifest.py)",
             "config/gated-v34b.training.json": "track2/reproduce.py (tools/dump_training_config.py)",
             "reports/track2/submission-1060839.json": f"{LEDGER}, entry {SUBMISSION_ID}, note left out",
             "METHOD_DESCRIPTION.pdf": "pandoc METHOD_DESCRIPTION.md --pdf-engine=tectonic -V geometry:margin=2cm -V fontsize=10pt"}


def git(src, *a, binary=False):
    r = subprocess.run(["git", "-C", str(src), *a], capture_output=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(a)}: {r.stderr.decode(errors='replace').strip()[:400]}")
    return r.stdout if binary else r.stdout.decode()


def read_tree(src, commit, paths):
    """{path: bytes} of the files under `paths` at the commit."""
    tar = tarfile.open(fileobj=io.BytesIO(git(src, "archive", commit, *paths, binary=True)))
    members = [m for m in tar.getmembers() if m.isfile()]
    EXECUTABLE.update(m.name for m in members if m.mode & 0o100)      # Git's executable bit, kept in the export
    return {m.name: tar.extractfile(m).read() for m in members}


def docstring_ids(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                ids.add(id(b.value))
    return ids


def track2_refs(source, mods, strings=True):
    """track2 modules a Python source imports (anywhere) and, with strings=True, names in strings outside docstrings."""
    tree = ast.parse(source)
    ds, out = docstring_ids(tree), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                p = a.name.split(".")
                if p[0] == "track2" and len(p) > 1 and p[1] in mods:
                    out.add(p[1])
                elif p[0] in mods:
                    out.add(p[0])
        elif isinstance(n, ast.ImportFrom):
            p = (n.module or "").split(".")
            if n.level > 0 or p[0] == "track2":
                rest = p[1:] if p[0] == "track2" else [x for x in p if x]
                if rest and rest[0] in mods:
                    out.add(rest[0])
                else:
                    out |= {a.name for a in n.names if a.name in mods}
            elif p[0] in mods:
                out.add(p[0])
        elif strings and isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in ds:
            out |= {m for m in re.findall(r"track2[./]([A-Za-z0-9_]+)", n.value) if m in mods}
    return out


def closure(tree, seeds):
    mods = {Path(p).stem for p in tree if re.fullmatch(r"track2/[A-Za-z0-9_]+\.py", p)} - {"__init__"}
    seen, todo = set(), [s for s in seeds if s in mods]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        todo += list(track2_refs(tree[f"track2/{m}.py"].decode(), mods) - seen)
    return sorted(seen)


def sub_once(text, pattern, repl, what, flags=0):
    new, n = re.subn(pattern, repl, text, flags=flags)
    if n != 1:
        raise SystemExit(f"patch '{what}': expected one place, found {n}. The source changed here: adjust PATCHES in {Path(__file__).name}")
    return new


def patch_reproduce(s):
    s = sub_once(s, r'^RELEASE_REPO = "' + re.escape(SOURCE_REPO) + r'"$',
                 "# Audit export: the releases are in the export repository; PNPL_RELEASE_REPO names another one (a fork or a mirror).\n"
                 f'RELEASE_REPO = os.environ.get("PNPL_RELEASE_REPO", "{EXPORT_REPO}")', "RELEASE_REPO", re.M)
    # one clause of the model-card text of gated-v34t4 (not in the card of gated-v34b)
    return sub_once(s, r'taken by the coordinator after [^"\n]{10,90} against gated-v34b\'s "', 'taken by the coordinator when gated-v34b stood at "',
                    "v34t4 card clause")


def patch_night_test(s):
    a = ('    src = subprocess.run(["git", "show", f"{commit}:track2/proteus_submission.py"], cwd=ROOT, capture_output=True, check=True).stdout\n')
    b = ('    r = subprocess.run(["git", "show", f"{commit}:track2/proteus_submission.py"], cwd=ROOT, capture_output=True)\n'
         "    if r.returncode:      # audit export: the earlier inference files are in the source repository's Git history only\n"
         '        pytest.skip(f"commit {commit} of the source repository is not in this checkout\'s Git history")\n'
         "    src = r.stdout\n")
    if s.count(a) != 1:
        raise SystemExit("patch 'night test skip': the helper _old_module changed in the source")
    return s.replace(a, b)


def patch_publish(s):
    s = sub_once(s, r'^REPO="' + re.escape(SOURCE_REPO) + r'"', 'REPO="${PNPL_RELEASE_REPO:-' + EXPORT_REPO + '}"', "publish script REPO", re.M)
    return s.replace(f"--repo {SOURCE_REPO} --draft=false", "--repo <repository> --draft=false")


def patch_local_script(s):
    """The audit archive is a ZIP, and some unpackers drop the executable bit: the stand-in command is called directly."""
    line = 'chmod +x "$MODAL_LOCAL" 2>/dev/null || true      # audit archive: an unpacker may have dropped the executable bit\n'
    if line in s:
        return s
    return sub_once(s, r'^(MODAL_LOCAL="\$ROOT/track2/local_backend/bin/modal"\n)', lambda m: m.group(1) + line, "reproduce_local.sh MODAL_LOCAL", re.M)


def patch_dockerfile(s):
    """Same reason: the image build calls the stand-in command from the build context."""
    if "bash track2/local_backend/bin/modal local-envs" in s:
        return s
    return sub_once(s, r"^    track2/local_backend/bin/modal local-envs ", "    bash track2/local_backend/bin/modal local-envs ", "Dockerfile local-envs", re.M)


def patch_local_doc(s):
    """docs/track2/audit/LOCAL_REPRODUCTION.md: a note on what differs when the guide is read in the audit archive."""
    head = "# Track 2: reproduce the training without Modal\n"
    if not s.startswith(head):
        raise SystemExit("patch 'local guide': the title changed in the source")
    note = """
> **Export note.** This is the team's guide to the platform-agnostic route (route A of [`AUDIT.md`](../../../AUDIT.md),
> section 4A), copied from the source repository. Read it with these differences in mind:
>
> - **In the audit archive no GitHub token is needed.** The archive holds the pinned window file at
>   `data/track2/official/proteus_windows_uv.npz` and the shipped ZIP at
>   `artifacts/track2/release/pnpl-proteus-gated-v34b.zip`. The stages `data` and `compare` use them after checking their
>   sha256, and download nothing from our repository. Leave `-e GH_TOKEN` out of the command. What this guide says about
>   running without a token (extraction from the public PROTEUS release, comparison skipped) applies only if you delete
>   those files.
> - **In a clone of the audit repository** the two files come from that repository's releases (`track2-data-windows`,
>   `track2-v34b`), with `GH_TOKEN` or a logged-in `gh` while it is private. "This repository" below means the audit
>   repository.
> - Commits named under "Verification" (`1e2a44a`, `003dba2`) are commits of the team's source repository. The training
>   code of this export is the code of those runs. Our rehearsal of this route from the archive itself is recorded in
>   [`REHEARSAL_RESULTS.md`](../../../REHEARSAL_RESULTS.md).
"""
    return head + note + s[len(head):]


def patch_r86_test(s):
    """The audit archive ships the pinned window file, so this test runs for the auditors. Its last line expected a change of
    exactly 0, which holds only on the machine that wrote the fingerprint: the float64 sums of the same bytes differ in their
    last bits with the CPU's vector width (measured on Linux x86-64: 1.07e-17, against the tolerance 1e-6)."""
    a = '        assert ok and "0.00e+00" in msg\n'
    b = ('        # audit export: the fingerprint was written on the Mac that made the pinned file. The float64 window sums of the same\n'
         '        # bytes differ in their last bits with the CPU (order of summation; 1.07e-17 on Linux x86-64), so the source\'s\n'
         '        # expectation of exactly "0.00e+00" holds on that machine only. Here: far below the tolerance of 1e-6.\n'
         '        import re\n'
         '        assert ok and float(re.search(r"window sum ([0-9.e+-]+) <=", msg).group(1)) < 1e-12\n')
    if s.count(a) != 1:
        raise SystemExit("patch 'r86 fingerprint test': the assertion changed in the source")
    return s.replace(a, b)


PATCHES = {"tests/test_track2_reproduce_r86.py": patch_r86_test, "docs/track2/audit/LOCAL_REPRODUCTION.md": patch_local_doc, "track2/reproduce.py": patch_reproduce, "tests/test_track2_night.py": patch_night_test,
           "scripts/track2_publish_windows.sh": patch_publish, "scripts/reproduce_local.sh": patch_local_script,
           "docker/Dockerfile.track2-audit": patch_dockerfile}


def adapt_method(m, commit):
    banner = f"""# Track 2 method description (PNPL): full development record

> **Export note.** This is the team's working method description, copied from the source repository at commit `{commit[:7]}` with
> these edits: this note and the correction below, one sentence about the leaderboard removed from item 35, and the team lead's first name replaced by
> "the team lead". It covers every package the team built, in the order they were built. **The audited package is
> `pnpl-proteus-gated-v34b` (sealed submission 1060839).** For the audit, start from [`AUDIT.md`](../../AUDIT.md) and the short
> [`METHOD_DESCRIPTION.md`](../../METHOD_DESCRIPTION.md); use this file for the detail of a part (items 1 to 34) and for the
> measurements behind "Reproducibility". Files it cites under `reports/track2/` are the team's internal development records.
> Only `chain-v34b.md`, `chain-v34-rebuild.md` / `.json` / `chain-v34-rebuild2.json` and the ledger entry of the submission are
> in this export; the others can be provided on request. Commands here name three packages (`v34b`, `v34t4`, `v34c`): the
> audit needs `--only pnpl-proteus-gated-v34b`, as in `AUDIT.md`, and this repository has a release only for that ZIP.
>
> **Correction (24 November).** Where this file and the model card say that FBCNet is "our implementation", that is the
> plain-PyTorch inference code in `submission.py`. The network is trained as braindecode 1.8.1's `FBCNet` class
> (`track2/deep_cnn.py`), from random initialisation, like ShallowFBCSPNet and EEGInceptionMI.
"""
    head = "# Track 2 method description (PNPL)\n"
    if not m.startswith(head):
        raise SystemExit("docs/track2/METHOD.md: the title changed in the source")
    m = banner + m[len(head):]
    m = sub_once(m, r" It was taken for the last upload after [^\n]{1,80}?`gated-v34b`'s 0\.860\.", " It was taken for the last upload.", "METHOD item 35")
    m = m.replace(f"told {LEAD}", "told the team lead").replace(f"{LEAD} holds", "the team lead holds")
    if LEAD in m:
        raise SystemExit("docs/track2/METHOD.md: the team lead's first name is used in a new place; extend adapt_method")
    return m


def ledger_entry(raw):
    e = [x for x in json.loads(raw) if x.get("id") == SUBMISSION_ID][0]
    e = {k: v for k, v in e.items() if k != "note"}
    e["artifact"] = "release track2-v34b of this repository: pnpl-proteus-gated-v34b.zip"
    e["code_commit"] = ("917ccc0 of the source repository (track2/proteus_submission.py = submission.py in the ZIP, sha256 "
                        "d591695daf9821e2e9d0913e35d6163ac8de5e6fee9b6b6dda20d3283e6b741d); checks: reports/track2/chain-v34b.md")
    e["source"] = f"entry of the team ledger {LEDGER} (source repository); its free-text note is left out of this export"
    return json.dumps(e, indent=1)


SCAN = [("personal path", re.compile(r"/Users/[A-Za-z]|/home/[a-z]|Desktop/PNPL")),
        ("token", re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_|hf_[A-Za-z0-9]{25,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY|token-(id|secret) [a-z]{2}-[A-Za-z0-9]{6,}")),
        ("other teams", re.compile(r"competitor|another team|other teams?\b|leaderboard snapshot", re.I))]


def scan(out, files, deny):
    hits = []
    pats = SCAN + [("deny list", re.compile(p, re.I)) for p in deny]
    for f in files:
        try:
            text = (out / f).read_text()
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        if f == "tools/export_from_source.py":
            continue
        for what, pat in pats:
            for mm in pat.finditer(text):
                hits.append(f"{f}: {what}: {text[max(0, mm.start() - 40):mm.end() + 40]!r}")
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="a clone of the source repository (only its Git objects are read)")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--extra-list", default="", help="text file of further source paths (local, or a path in the source at the commit)")
    ap.add_argument("--out", default=str(HERE), help="where to write (default: this repository)")
    ap.add_argument("--deny", default="", help="local text file of further regular expressions the result must not contain (for example names)")
    a = ap.parse_args()
    out, commit = Path(a.out), git(a.source, "rev-parse", a.commit + "^{commit}").strip()
    extra = []
    if a.extra_list:
        raw = Path(a.extra_list).read_text() if Path(a.extra_list).is_file() else git(a.source, "show", f"{commit}:{a.extra_list}")
        extra = [x.split("#")[0].strip() for x in raw.splitlines() if x.split("#")[0].strip()]
        kept = [e for e in extra if e in KEEP]
        if kept:      # adapted by hand for the export: carry the source's change over by hand as well
            print(f"--extra-list: not overwritten, adapted by hand in the export: {kept}")
        extra = [e for e in extra if e not in KEEP]
    tree = read_tree(a.source, commit, ["track2", "tests", "docs/track2/METHOD.md", LEDGER, *COPY, *[e for e in extra if not e.startswith(("track2/", "tests/"))]])
    missing = [e for e in extra if e not in tree]
    if missing:
        raise SystemExit(f"--extra-list names files that are not in the source at {commit[:7]}: {missing}")
    mods_all = {Path(p).stem for p in tree if re.fullmatch(r"track2/[A-Za-z0-9_]+\.py", p)} - {"__init__"}
    tests = [f"tests/test_track2_{t}.py" for t in TESTS] + [e for e in extra if e.startswith("tests/") and e.endswith(".py")]
    test_seeds = set().union(*[track2_refs(tree[t].decode(), mods_all, strings=False) for t in tests])
    extra_seeds = {Path(e).stem for e in extra if re.fullmatch(r"track2/[A-Za-z0-9_]+\.py", e)}
    pipeline = closure(tree, SEEDS + sorted(extra_seeds))
    mods = closure(tree, SEEDS + sorted(extra_seeds) + sorted(test_seeds))
    files = sorted(set([f"track2/{m}.py" for m in mods] + TRACK2_FILES + tests + COPY + extra))
    stale = sorted(p.relative_to(out).as_posix() for p in (out / "track2").glob("*.py") if p.relative_to(out).as_posix() not in files) if (out / "track2").is_dir() else []
    changed = []
    for f in files:
        b = tree[f]
        if f.endswith((".py", ".sh", ".md", ".txt", ".json")) or f in PATCHES:
            s = b.decode()
            s2 = DEV_ROOT.sub(NEUTRAL_ROOT, s)
            if f in PATCHES:
                s2 = PATCHES[f](s2)
            if s2 != s:
                changed.append(f)
            b = s2.encode()
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        (out / f).write_bytes(b)
        (out / f).chmod(0o755 if f in EXECUTABLE else 0o644)
    (out / "docs/track2").mkdir(parents=True, exist_ok=True)
    (out / "docs/track2/METHOD.md").write_text(adapt_method(tree["docs/track2/METHOD.md"].decode(), commit))
    (out / "reports/track2").mkdir(parents=True, exist_ok=True)
    (out / "reports/track2/submission-1060839.json").write_text(ledger_entry(tree[LEDGER]))
    for p in stale:
        (out / p).unlink()
    # manifest: every tracked or new file of the result
    if (out / ".git").exists():
        listed = set(git(out, "ls-files", "--cached", "--others", "--exclude-standard").split("\n")) - {""}
        listed = {f for f in listed if (out / f).is_file()}
    else:
        listed = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    listed -= {"EXPORT_MANIFEST.json"}
    entries, counts = [], dict(unchanged=0, modified=0, new=0, generated=0)
    src_all = set(git(a.source, "ls-tree", "-r", "--name-only", commit).split("\n"))
    for f in sorted(listed):
        b = (out / f).read_bytes()
        if f in GENERATED:
            st, src = "generated", GENERATED[f]
        elif f in KEEP - {"docs/track2/SUBMISSION.md"} or f not in src_all:
            st, src = "new", None
        else:
            st, src = ("unchanged" if f in tree and tree[f] == b else "modified"), f
            if f not in tree:
                st = "unchanged" if git(a.source, "show", f"{commit}:{f}", binary=True) == b else "modified"
        counts[st] += 1
        entries.append(dict(path=f, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), status=st, source=src))
    json.dump(dict(export=EXPORT_REPO, source_repository=f"{SOURCE_REPO} (private)", source_commit=commit, status_counts=counts,
                   note="status: unchanged = the bytes of the source commit; modified = changed for the export (README.md, 'Differences from the "
                        "source commit'); generated = derived from the shipped ZIP or from the code; new = written for the export",
                   files=entries), open(out / "EXPORT_MANIFEST.json", "w"), indent=1)
    print(f"source commit {commit}")
    print(f"track2 modules: {len(mods)} of {len(mods_all)} (pipeline closure {len(pipeline)}, + {len(mods) - len(pipeline)} for the unit tests); "
          f"tests: {len(tests)}; other files: {len(TRACK2_FILES) + len(COPY) + len([e for e in extra if not e.startswith(('track2/', 'tests/'))])}")
    print(f"changed by the documented patches: {len(changed)}: {changed}")
    if stale:
        print(f"removed, no longer in the closure: {stale}")
    print(f"manifest: {counts}")
    hits = scan(out, sorted(listed), [x.strip() for x in Path(a.deny).read_text().splitlines() if x.strip()] if a.deny else [])
    if hits:
        print(f"\nSCAN: {len(hits)} place(s) to look at before committing:")
        for h in hits[:60]:
            print("  " + h)
        sys.exit(2)
    print("scan: no personal path, token or remark about other teams found")


if __name__ == "__main__":
    main()
