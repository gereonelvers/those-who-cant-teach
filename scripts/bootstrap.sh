#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
if [[ ! -x .venv/bin/python ]]; then
    uv --cache-dir .cache/uv venv --python 3.13 .venv
fi
uv --cache-dir .cache/uv pip install --python .venv/bin/python -r requirements-lock.txt
if [[ ! -e vendor/competition/.git ]]; then
    git clone https://github.com/neural-interfaces26/2026-competition.git vendor/competition
    git -C vendor/competition checkout 32272aee6c256a8357b1428438d4cd7898bf8ee1
fi
# Track 2: the upstream harness at the sealed-phase worker commit (window extraction, stress test)
# and its Python 3.12 worker stack (neuroai 0.4.0)
if [[ ! -e vendor/competition-main/.git ]]; then
    git clone https://github.com/neural-interfaces26/2026-competition.git vendor/competition-main
    git -C vendor/competition-main checkout 442edcd8c920d8c099a7e60a2ded2a4b8d5f1f32
fi
if [[ ! -x .venv-official2/bin/python ]]; then
    uv --cache-dir .cache/uv venv --python 3.12 .venv-official2
fi
uv --cache-dir .cache/uv pip install --python .venv-official2/bin/python -r requirements-official2-lock.txt
# Track 2: the Modal client of the cloud stages, in its own environment (track2/reproduce.py uses a `modal` on PATH first,
# then ~/.local/bin/modal, then this one). Log in once with `.venv-modal/bin/modal setup` (docs/track2/SUBMISSION.md, "Build").
# PNPL_TRACK2_BACKEND=local (scripts/reproduce_local.sh; docs/track2/audit/LOCAL_REPRODUCTION.md): the stages run on this
# machine through track2/local_backend and the Modal client is not installed.
if [[ "${PNPL_TRACK2_BACKEND:-modal}" != "local" ]]; then
if [[ ! -x .venv-modal/bin/python ]]; then
    uv --cache-dir .cache/uv venv --python 3.12 .venv-modal
fi
uv --cache-dir .cache/uv pip install --python .venv-modal/bin/python modal==1.6.4
fi
printf '%s\n' 'Environment ready. See README.md for preparation, training, and validation commands.'
