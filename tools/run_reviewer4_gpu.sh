#!/usr/bin/env bash
# Reviewer item 4: real task accuracy after eviction (runs after chains 1-2 free the GPU).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export FUTUREKL_SUITE_PATH="$ROOT/data/test_set.jsonl"
LOGDIR="$ROOT/results/experiments_taskacc_logs"
mkdir -p "$LOGDIR"

need_gb=${NEED_GB:-12}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  for _ in $(seq 1 1440); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 24h"; return 1
}

# serialise behind chains 1 and 2 (they hold the queue marker contract)
for _ in $(seq 1 1440); do
  grep -q "ALL REVIEWER2 JOBS DONE" "$ROOT/results/experiments_reviewer2_logs_chain.log" 2>/dev/null && break
  sleep 60
done

echo "== task_accuracy probe start $(date +%H:%M:%S)"
wait_gpu || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  backend/.venv/bin/python tools/task_accuracy_probe.py probe > "$LOGDIR/probe.log" 2>&1
echo "== probe done rc=$? $(date +%H:%M:%S)"
backend/.venv/bin/python tools/task_accuracy_probe.py report >> "$LOGDIR/probe.log" 2>&1
echo "ALL REVIEWER4 JOBS DONE $(date)"
