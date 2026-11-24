#!/usr/bin/env bash
# Reviewer item 2 (group judge): run AFTER the reviewer1 GPU chain frees the card.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOGDIR="$ROOT/results/experiments_reviewer1_logs"
mkdir -p "$LOGDIR"

need_gb=${NEED_GB:-11}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {  # block until either GPU has >= need_gb free; export FUTUREKL_GPU
  for _ in $(seq 1 720); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 12h"; return 1
}

# wait for the reviewer1 chain to finish (marker), max ~5 h
for _ in $(seq 1 300); do
  grep -q "ALL REVIEWER1 JOBS DONE" "$ROOT/results/experiments_reviewer1_logs_chain.log" 2>/dev/null && break
  sleep 60
done

echo "== group_judge start $(date +%H:%M:%S)"
wait_gpu || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  backend/.venv/bin/python tools/group_judge.py gpu > "$LOGDIR/group_judge.log" 2>&1
echo "== group_judge done rc=$? $(date +%H:%M:%S)"
echo "ALL REVIEWER2 JOBS DONE"
