#!/usr/bin/env bash
# زنجیرهٔ ۸ (۲۵ نوامبر): آزمونِ دوبارهٔ دقتِ وظیفه (بازبین بند ۴، پیوست الف بند ۴۰).
# اجرایِ نخست بی‌معنی بود (سوزن بیرونِ پنجره + مدلِ پایه بدونِ cue ⇒ دقتِ full_kv هم ۰).
# این بار روی data/task_suite.jsonl با cue و با دایرکتوریِ خامِ تازه اجرا می‌شود.
# پشتِ زنجیرهٔ ۷ (تعمیرِ OOMِ X3) صف می‌شود تا GPU دو کارِ هم‌زمان نبرد.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CHAIN="$ROOT/results/pass3_chain.log"
OUTCHAIN="$ROOT/results/pass4_chain.log"
LOGDIR="$ROOT/results/experiments_taskacc_v2_logs"
mkdir -p "$LOGDIR"
: > "$OUTCHAIN"

need_gb=${NEED_GB:-14}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  for _ in $(seq 1 1440); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 24h" >>"$OUTCHAIN"; return 1
}

for _ in $(seq 1 1440); do
  grep -q "ALL PASS3 JOBS DONE" "$CHAIN" 2>/dev/null && break
  sleep 60
done
echo "== task_accuracy v2 probe start $(date +%H:%M:%S)" >>"$OUTCHAIN"
wait_gpu || exit 1
env CUDA_VISIBLE_DEVICES="${FUTUREKL_GPU:-0}" FUTUREKL_TASK_SUITE="$ROOT/data/task_suite.jsonl" \
    FUTUREKL_TASK_N=16 FUTUREKL_TASK_CUE=$'\nAnswer:' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    backend/.venv/bin/python tools/task_accuracy_probe.py probe > "$LOGDIR/probe.log" 2>&1
echo "== probe done rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
backend/.venv/bin/python tools/task_accuracy_probe.py report >> "$LOGDIR/probe.log" 2>&1
echo "== report rc=$?" >>"$OUTCHAIN"
echo "ALL TASKACC2 JOBS DONE $(date)" >>"$OUTCHAIN"
