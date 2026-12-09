#!/bin/bash
# Checks of the archive (candidate of version 3) from a fresh unpack in a GPU container without Modal client or credentials:
# the resume path of stage deep (outputs finished on the volume, local folder absent), then help, imports and the unit tests.
TOP=pnpl-track2-audit-1060839; P=/persist/c3; W=/work/$TOP
for v in $(env | grep '^MODAL_' | cut -d= -f1); do unset "$v"; done
unset PYTHONPATH
mkdir -p /work/logs $P; cd /work
sha256sum /persist/archive-c3/$TOP.zip
/opt/pnpl/venv/bin/python -I -m zipfile -e /persist/archive-c3/$TOP.zip /work
cd $W
(cd data/track2/official && sha256sum -c proteus_windows_uv.npz.sha256); (cd artifacts/track2/release && sha256sum -c ../pnpl-proteus-gated-v34b.sha256)
grep -n "DEEP.mkdir" track2/reproduce.py
V=.cache/track2/local-backend/volumes
mkdir -p $V/pnpl-track2-deep && cp -a /rb/pnpl-track2-deep/. $V/pnpl-track2-deep/
echo "RESUME TEST: deep outputs on the volume: $(ls $V/pnpl-track2-deep/runs | tr '\n' ' '); local folder: $(ls -d artifacts/track2/deep-pilot 2>&1)"
bash scripts/reproduce_local.sh --prefix audit12- --stages "data deep" > /work/logs/resume.log 2>&1; echo "RESUME TEST exit $?"
grep -a "\[deep\] fetched\|stage deep\|FAILED\|Error" /work/logs/resume.log | cut -c1-200
cat artifacts/track2/repro/logs/audit12-local-stages.tsv; ls artifacts/track2/deep-pilot
.venv/bin/python -m track2.reproduce --help > /dev/null; echo "help exit $?"
bash scripts/reproduce_local.sh --help > /dev/null; echo "local help exit $?"
n=0; plain=0; standin=0; bad=0
for f in track2/*.py; do m=track2.$(basename $f .py); n=$((n+1))
    if PYTHONPATH=vendor/competition .venv/bin/python -c "import $m" > /dev/null 2>&1; then plain=$((plain+1))
    elif PYTHONPATH=track2/local_backend/shim:vendor/competition .venv/bin/python -c "import $m" > /dev/null 2>/tmp/imp.err; then standin=$((standin+1))
    else bad=$((bad+1)); echo "IMPORT-NOT-HERE $m: $(tail -n 1 /tmp/imp.err | cut -c1-160)"; fi
done
echo "IMPORTS: $n files; $plain with .venv; $standin more with the stand-in as modal; $bad not importable in this container"
ls tests/test_track2_*.py | xargs -P 8 -I{} sh -c '.venv/bin/python -m pytest {} -q 2>&1 | tail -n 1 | sed "s|^|{} : |"'
echo TESTS-DONE
cp -f /work/logs/resume.log /work/logs/inner.log $P/ 2>/dev/null; echo done > $P/DONE; sync
