#!/usr/bin/env bash
# Track 2: retrain and rebuild the audited package on THIS machine, without Modal (docs/track2/audit/LOCAL_REPRODUCTION.md).
#
#   bash scripts/reproduce_local.sh [--prefix audit-local-] [--only pnpl-proteus-gated-v34b] [--stages "data corpus ..."]
#                                   [--no-data-from-release] [--no-gpu-compare] [--stress] [--force]
#
# Needs: Linux x86-64, one NVIDIA GPU with 24 GB (nvidia-smi works), uv, git, about 80 GB of free disk, 32 GB of memory,
# and the right to create the container paths the launchers use (/vol, /ext, /v, /out, /data, /hf, /repo, /harness and
# files under /root): run it inside the image of docker/Dockerfile.track2-audit, or as root.
# Does NOT need: a Modal account, the `modal` package, any credential of ours. A GitHub token (GH_TOKEN, or a logged-in
# `gh`) is used only to download the pinned window file and the shipped ZIP for the comparison while the repository is
# private; without one the windows are extracted from the public PROTEUS release and the comparison is skipped.
#
# It runs, stage by stage and with a time stamp each, exactly
#   .venv/bin/python -m track2.reproduce <stage> --backend local --prefix <prefix> --only <package> [--gpu]
# for the stages of `all` (data corpus deep personal pdeep pcond v15 pop runid night package compare), which is the same as
#   .venv/bin/python -m track2.reproduce all --backend local --prefix <prefix> --only <package> --gpu
# Finished outputs are skipped, so the command can be repeated after an interruption.
#
# Knobs (environment): PNPL_LOCAL_STORE (volumes, call records; default .cache/track2/local-backend), PNPL_LOCAL_GPU_JOBS
# (GPU trainings at once on the card, default 1), PNPL_LOCAL_CPU_JOBS (corpus downloads at once), PNPL_LOCAL_ENVS.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PREFIX="audit-local-"
ONLY="pnpl-proteus-gated-v34b"
STAGES="data corpus deep personal pdeep pcond v15 pop runid night package compare"
FROM_RELEASE=auto
GPU_COMPARE=1
STRESS=0
FORCE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --stages) STAGES="$2"; shift 2 ;;
        --no-data-from-release) FROM_RELEASE=0; shift ;;
        --data-from-release) FROM_RELEASE=1; shift ;;
        --no-gpu-compare) GPU_COMPARE=0; shift ;;
        --stress) STRESS=1; shift ;;
        --force) FORCE="--force"; shift ;;
        -h|--help) sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$PREFIX" ]] || { echo "--prefix must not be empty: a rebuild never writes the shipped files" >&2; exit 2; }

say() { printf '[reproduce_local %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

export PNPL_TRACK2_BACKEND=local
export PNPL_LOCAL_STORE="${PNPL_LOCAL_STORE:-$ROOT/.cache/track2/local-backend}"
LOGDIR="$ROOT/artifacts/track2/repro/logs"
mkdir -p "$PNPL_LOCAL_STORE" "$LOGDIR"
TIMES="$LOGDIR/${PREFIX}local-stages.tsv"
MODAL_LOCAL="$ROOT/track2/local_backend/bin/modal"
chmod +x "$MODAL_LOCAL" 2>/dev/null || true      # audit archive: an unpacker may have dropped the executable bit

# ---- preflight ---------------------------------------------------------------------------------------------------------------
command -v uv >/dev/null || { echo "uv is not on PATH (https://docs.astral.sh/uv/)" >&2; exit 1; }
command -v git >/dev/null || { echo "git is not on PATH" >&2; exit 1; }
command -v cc >/dev/null || command -v gcc >/dev/null || { echo "no C compiler (cc / gcc) on PATH: torch's Triton kernels need one at run time (apt-get install build-essential)" >&2; exit 1; }
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "nvidia-smi shows no GPU: the training stages need one NVIDIA card (in Docker: --gpus all)" >&2; exit 1
fi
if [[ ! -w / || ! -w /root ]]; then
    echo "cannot create paths under / and /root: the launchers use the container paths /vol, /ext, /v, /out, /data, /hf," >&2
    echo "/repo, /harness and /root. Run inside the image of docker/Dockerfile.track2-audit, or as root." >&2; exit 1
fi
# Corpus downloads at once (stage corpus, one process per person): a process peaks at 6.5 GB, so one per 8 GB of memory,
# one per two cores, at most 8. The launcher's own figure (24 GB per container on Modal) would allow two on a 64 GB machine.
if [[ -z "${PNPL_LOCAL_CPU_JOBS:-}" ]]; then
    mem_gb=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
    jobs=$(( $(nproc) / 2 )); (( jobs > mem_gb / 8 )) && jobs=$(( mem_gb / 8 )); (( jobs > 8 )) && jobs=8; (( jobs < 1 )) && jobs=1
    export PNPL_LOCAL_CPU_JOBS=$jobs
fi
say "CPU jobs at once (corpus downloads): $PNPL_LOCAL_CPU_JOBS"
say "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
say "store: $PNPL_LOCAL_STORE; free disk there: $(df -h --output=avail "$PNPL_LOCAL_STORE" | tail -1 | tr -d ' ')"

# ---- environments ------------------------------------------------------------------------------------------------------------
# .venv / .venv-official2: prebuilt in the Docker image (PNPL_TRACK2_PREBUILT), else built by scripts/bootstrap.sh from the
# same lock files. With PNPL_TRACK2_BACKEND=local bootstrap.sh does not install the Modal client.
if [[ -n "${PNPL_TRACK2_PREBUILT:-}" ]]; then
    [[ -e .venv ]] || ln -s "$PNPL_TRACK2_PREBUILT/venv" .venv
    [[ -e .venv-official2 ]] || ln -s "$PNPL_TRACK2_PREBUILT/venv-official2" .venv-official2
fi
say "environments and harness checkouts (scripts/bootstrap.sh)"
bash scripts/bootstrap.sh
export PNPL_LOCAL_PYTHON="$ROOT/.venv/bin/python"
# no Modal SDK, no Modal credentials: checked here and again by every process of the stand-in
for py in .venv/bin/python .venv-official2/bin/python; do
    if "$py" -c "import importlib.metadata as m; m.version('modal')" 2>/dev/null; then
        echo "the Modal SDK is installed in $py; the local path must run without it" >&2; exit 1
    fi
done
"$PNPL_LOCAL_PYTHON" - <<'PY'
import sys
sys.path.insert(0, "track2/local_backend/shim")
import modal
from modal import _runtime
_runtime.assert_standin()
print(f"[reproduce_local] `import modal` is the stand-in {modal.__file__} ({modal.__version__}); no Modal SDK, no Modal credentials")
PY
say "per-image environments of the launchers (pins read from their modal.Image definitions)"
# shellcheck disable=SC2046
"$MODAL_LOCAL" local-envs $(cat track2/local_backend/launchers.txt) > "$LOGDIR/${PREFIX}local-envs.json"

# ---- the stages --------------------------------------------------------------------------------------------------------------
if [[ "$FROM_RELEASE" == auto ]]; then
    if [[ -n "${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]] || { command -v gh >/dev/null && gh auth status >/dev/null 2>&1; }; then FROM_RELEASE=1; else FROM_RELEASE=0; fi
fi
[[ -f "$TIMES" ]] || printf 'stage\tstart_utc\tend_utc\tseconds\texit\n' > "$TIMES"
T_ALL=$(date +%s)
for stage in $STAGES; do
    args=("$stage" --backend local --prefix "$PREFIX" --only "$ONLY")
    [[ -n "$FORCE" ]] && args+=("$FORCE")
    [[ "$stage" == data && "$FROM_RELEASE" == 1 ]] && args+=(--data-from-release)
    [[ "$stage" == compare && "$GPU_COMPARE" == 1 ]] && args+=(--gpu)
    say "stage $stage: .venv/bin/python -m track2.reproduce ${args[*]}"
    t0=$(date +%s); s0=$(date -u +%Y-%m-%dT%H:%M:%SZ); rc=0
    .venv/bin/python -m track2.reproduce "${args[@]}" || rc=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$stage" "$s0" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s) - t0 ))" "$rc" >> "$TIMES"
    if [[ $rc -ne 0 ]]; then say "stage $stage FAILED (exit $rc); repeat the command to continue from here"; exit "$rc"; fi
done
if [[ "$STRESS" == 1 ]]; then      # the 27 contract cases of track2/stress_test.py on the local GPU, for every rebuilt ZIP
    for name in ${ONLY//,/ }; do
        z="artifacts/track2/repro/${PREFIX}${name}.zip"
        say "stress test of $z"
        t0=$(date +%s); s0=$(date -u +%Y-%m-%dT%H:%M:%SZ); rc=0
        "$MODAL_LOCAL" run track2/modal_stress_test.py --zips "$z" || rc=$?
        printf '%s\t%s\t%s\t%s\t%s\n' "stress" "$s0" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s) - t0 ))" "$rc" >> "$TIMES"
        [[ $rc -eq 0 ]] || { say "stress test FAILED (exit $rc)"; exit "$rc"; }
    done
fi
say "all stages done in $(( ($(date +%s) - T_ALL) / 60 )) min"
REQUIRE=""; [[ " $STAGES " == *" package "* ]] && REQUIRE="--require"
.venv/bin/python -m track2.local_backend.report --prefix "$PREFIX" --only "$ONLY" --times "$TIMES" $REQUIRE
