#!/bin/bash
# Plumbing run of route A from a second unpacked copy of the archive (wrapper only; the archive's files are not changed).
# The store of the local backend is seeded with training outputs of the route B rehearsal (prefix audit12-), so that the one
# command reaches every stage in minutes: a stage fetches the seeded outputs through the stand-in and trains what is missing.
#   MODE=p1: corpus, deep, v15, pop and run-identity outputs seeded; the night encoders train here; all stages, compare, stress.
#   MODE=p2: as p1, but one FBCNet and one REVE job of v15, one of the four teacher fits and the run-identity encoder are NOT
#            seeded and train here; stages to `package`.
MODE=__MODE__
TOP=pnpl-track2-audit-1060839; P=/persist/plumb-$MODE; W=/work/$TOP
for v in $(env | grep '^MODAL_' | cut -d= -f1); do unset "$v"; done
unset PYTHONPATH
mkdir -p /work/logs $P
cd /work
sha256sum /persist/archive-v2/$TOP.zip
/opt/pnpl/venv/bin/python -I -m zipfile -e /persist/archive-v2/$TOP.zip /work
cd $W
V=.cache/track2/local-backend/volumes
mkdir -p $V/pnpl-track2-pretrain $V/pnpl-track2-deep $V/pnpl-track2-known/audit12-ALL/v15pe $V/pnpl-track2-pop/runs
t0=$(date +%s)
cp -a /rb/pnpl-track2-pretrain/. $V/pnpl-track2-pretrain/
cp -a /rb/pnpl-track2-deep/. $V/pnpl-track2-deep/
for f in /rb/pnpl-track2-known/audit12-ALL/v15pe/*.pt; do
    b=$(basename $f)
    if [ $MODE = p2 ] && { [ $b = fbcnet-s200-201-202-203.pt ] || [ $b = reve-s200-201.pt ]; }; then echo "NOT seeded: v15pe/$b"; continue; fi
    cp -a $f $V/pnpl-track2-known/audit12-ALL/v15pe/
done
for d in /rb/pnpl-track2-pop/runs/*; do
    b=$(basename $d)
    [ $b = _rtstate ] && continue
    if [ $MODE = p2 ] && { [ $b = audit12-rt-recol-s9 ] || [ $b = runid-audit12-q-spd1-t05 ]; }; then echo "NOT seeded: pop runs/$b"; continue; fi
    cp -a $d $V/pnpl-track2-pop/runs/
done
echo "SEEDED in $(( $(date +%s) - t0 )) s: $(du -sh $V | cut -f1)"; du -sh $V/*
( while true; do sleep 120; cp -f /work/logs/run.log artifacts/track2/repro/logs/audit12-local-stages.tsv $P/ 2>/dev/null; done ) &
date -u +"START %FT%TZ" > /work/logs/run.log
if [ $MODE = p1 ]; then
    bash scripts/reproduce_local.sh --prefix audit12- --stress >> /work/logs/run.log 2>&1; rc=$?
else
    bash scripts/reproduce_local.sh --prefix audit12- --stages "data corpus deep personal pdeep pcond v15 pop runid night package" >> /work/logs/run.log 2>&1; rc=$?
fi
echo "EXIT $rc" >> /work/logs/run.log; date -u +"END %FT%TZ" >> /work/logs/run.log
cp -f /work/logs/run.log artifacts/track2/repro/audit12-*.zip artifacts/track2/repro/audit12-local-run.json reports/track2/reproduce-compare.json artifacts/track2/night/audit12-v34/check.json artifacts/track2/night/audit12-v34/train.json artifacts/track2/repro/logs/audit12-local-stages.tsv .cache/track2/local-backend/provenance.jsonl .cache/track2/local-backend/failures.jsonl $P/ 2>&1
find / -xdev -name "stress-test.json" -mmin -600 2>/dev/null | head -2 | xargs -r -I{} cp -f {} $P/
echo "EXIT $rc" > $P/DONE; sync
echo "INNER DONE rc=$rc"
