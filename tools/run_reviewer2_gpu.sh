#!/usr/bin/env bash
# Reviewer item 2 (group judge): run AFTER the reviewer1 GPU chain frees the card.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOGDIR="$ROOT/results/experiments_reviewer1_logs"
mkdir -p "$LOGDIR"

# wait for the reviewer1 chain to finish (marker), max ~5 h
for _ in $(seq 1 300); do
  grep -q "ALL REVIEWER1 JOBS DONE" "$ROOT/results/experiments_reviewer1_logs_chain.log" 2>/dev/null && break
  sleep 60
done

echo "== group_judge start $(date +%H:%M:%S)"
FUTUREKL_GPU=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  backend/.venv/bin/python tools/group_judge.py gpu > "$LOGDIR/group_judge.log" 2>&1
echo "== group_judge done rc=$? $(date +%H:%M:%S)"
echo "ALL REVIEWER2 JOBS DONE"
