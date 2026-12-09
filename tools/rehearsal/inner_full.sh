#!/bin/bash
# Route A, full run, resumable (wrapper only; the archive's files are not changed). Runs inside the rented GPU container.
# Unpacks the archive (or restores the synced state of an earlier, pre-empted container), starts the one command of
# AUDIT.md 4A, and copies everything the run has written to the volume after every finished job and stage.
TOP=pnpl-track2-audit-1060839; P=/persist/work-a2; W=/work/$TOP
for v in $(env | grep '^MODAL_' | cut -d= -f1); do unset "$v"; done
unset PYTHONPATH
mkdir -p /work/logs $P/parts
cd /work
if [ ! -d $W ]; then
    sha256sum /persist/archive-v2/$TOP.zip
    /opt/pnpl/venv/bin/python -I -m zipfile -e /persist/archive-v2/$TOP.zip /work
    n=0
    for t in $(ls $P/parts/part-*.tar 2>/dev/null | sort); do tar -xf $t -C $W && n=$((n+1)); done
    echo "RESTORED $n part(s) from $P/parts at $(date -u +%FT%TZ)"
    [ $n -gt 0 ] && cat $W/artifacts/track2/repro/logs/audit-local-local-stages.tsv
    # version 2 of the archive: the resume path of stage deep expects this folder (fixed in version 3); created here by the wrapper
    [ $n -gt 0 ] && mkdir -p $W/artifacts/track2/deep-pilot && echo "WRAPPER: created artifacts/track2/deep-pilot for the resumed run"
fi
cd $W
touch -d "2026-01-01" /work/marker
k=$(ls $P/parts 2>/dev/null | wc -l)
sync_now() {      # files created or changed since the last copy and not written to in the last 20 s
    touch -d "30 seconds ago" /work/marker.new
    find . \( -path ./.venv -o -path ./.venv-official2 -o -path ./.venv-modal -o -path ./.cache/uv -o -path ./.cache/track2/local-backend/tmp -o -path ./.cache/track2/local-backend/locks \) -prune -o \( -type f -o -type l \) -cnewer /work/marker ! -newermt "20 seconds ago" -print > /work/sync.list 2>/dev/null
    if [ -s /work/sync.list ]; then
        k=$((k+1)); f=$P/parts/part-$(printf %05d $k).tar
        tar -cf $f.tmp -T /work/sync.list 2>/dev/null && mv $f.tmp $f && mv /work/marker.new /work/marker
        echo "$(date -u +%T) synced $(wc -l < /work/sync.list) file(s), $(du -h $f | cut -f1) -> $f" >> /work/logs/sync.log
    fi
    cp -f /work/logs/run-$1.log /work/logs/sync.log $P/ 2>/dev/null
    cp -f artifacts/track2/repro/logs/audit-local-local-stages.tsv $P/stages.tsv 2>/dev/null
}
R=$(date -u +%m%dT%H%M)
( date -u +"START %FT%TZ"; bash scripts/reproduce_local.sh --prefix audit-local- --stress; echo "EXIT $?"; date -u +"END %FT%TZ" ) > /work/logs/run-$R.log 2>&1 &
pid=$!
last=""
while kill -0 $pid 2>/dev/null; do
    sleep 60
    cur="$(wc -l < .cache/track2/local-backend/provenance.jsonl 2>/dev/null) $(wc -l < artifacts/track2/repro/logs/audit-local-local-stages.tsv 2>/dev/null)"
    if [ "$cur" != "$last" ]; then sleep 25; sync_now $R; last="$cur"; fi
done
sleep 25; sync_now $R
mkdir -p $P/out
cp -f artifacts/track2/repro/audit-local-*.zip artifacts/track2/repro/audit-local-local-run.json reports/track2/reproduce-compare.json artifacts/track2/night/audit-local-v34/check.json artifacts/track2/night/audit-local-v34/train.json artifacts/track2/repro/logs/audit-local-local-stages.tsv .cache/track2/local-backend/provenance.jsonl /work/logs/run-*.log /work/logs/sync.log $P/out/ 2>&1
find / -name "stress-test.json" -newer /work/marker.new 2>/dev/null | head -3 | xargs -r -I{} cp -f {} $P/out/
grep -h "^EXIT" /work/logs/run-$R.log > $P/DONE
sync
echo "INNER DONE $(cat $P/DONE)"
