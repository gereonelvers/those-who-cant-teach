#!/bin/bash
# Plumbing run, continued after the stop at stage deep: the folder that the resume path of stage deep expects is created by
# hand (the finding of REHEARSAL_RESULTS.md), then the same command is repeated; finished stages skip themselves.
MODE=__MODE__
TOP=pnpl-track2-audit-1060839; P=/persist/plumb-$MODE; W=/work/$TOP
for v in $(env | grep '^MODAL_' | cut -d= -f1); do unset "$v"; done
unset PYTHONPATH
cd $W
mkdir -p artifacts/track2/deep-pilot
( while true; do sleep 120; cp -f /work/logs/run2.log $P/ 2>/dev/null; cp -f artifacts/track2/repro/logs/audit12-local-stages.tsv $P/ 2>/dev/null; done ) &
date -u +"START %FT%TZ" > /work/logs/run2.log
if [ $MODE = p1 ]; then
    bash scripts/reproduce_local.sh --prefix audit12- --stress >> /work/logs/run2.log 2>&1; rc=$?
else
    bash scripts/reproduce_local.sh --prefix audit12- --stages "data corpus deep personal pdeep pcond v15 pop runid night package" >> /work/logs/run2.log 2>&1; rc=$?
fi
echo "EXIT $rc" >> /work/logs/run2.log; date -u +"END %FT%TZ" >> /work/logs/run2.log
cp -f /work/logs/run2.log artifacts/track2/repro/audit12-*.zip artifacts/track2/repro/audit12-local-run.json reports/track2/reproduce-compare.json artifacts/track2/night/audit12-v34/check.json artifacts/track2/night/audit12-v34/train.json artifacts/track2/repro/logs/audit12-local-stages.tsv .cache/track2/local-backend/provenance.jsonl .cache/track2/local-backend/failures.jsonl $P/ 2>&1
find / -xdev -name "stress-test.json" -mmin -600 2>/dev/null | head -2 | xargs -r -I{} cp -f {} $P/
echo "EXIT $rc" > $P/DONE2; sync
echo "INNER2 DONE rc=$rc"
