#!/usr/bin/env bash
# Run the Future-KL Lab backend on gp01.
# Default GPU: index 0 (user choice). Override per-run with FUTUREKL_GPU=1 if needed.
# The env var ALWAYS wins; config.py and this default must stay in sync.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.bun/bin:$PATH"   # harmless on the python side
export FUTUREKL_GPU=${FUTUREKL_GPU:-0}
SOCK=${FUTUREKL_PORT:-8001}

exec .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port "$SOCK" --no-access-log
