#!/usr/bin/env bash
# زنجیرهٔ ۵ (بازبین ۲۴ نوامبر، بند ۴۴ پیوست الف + اولویت ۱۱ بند 9.3):
# X3 و X1/X6/X9 روی سوئیت v2 (سوزن‌های داخل پنجره، بدون qa_short کوتاه) با تنظیمِ واحد.
# پس از آزاد شدن زنجیرهٔ ۴ (marker) و دروازهٔ حافظه اجرا می‌شود.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export FUTUREKL_SUITE_PATH="$ROOT/data/test_set_v2.jsonl"
OUTBASE="$ROOT/results/experiments_suitev2"
LOGDIR="$ROOT/results/experiments_suitev2_logs"
CHAIN4="$ROOT/results/experiments_taskacc_logs_chain.log"
mkdir -p "$LOGDIR"

need_gb=${NEED_GB:-12}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  for _ in $(seq 1 720); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 12h"; return 1
}

run() {  # run <step> — خروجی در OUTBASE/<step>
  local step="$1"
  echo "== v2 $step start $(date +%H:%M:%S)"
  wait_gpu || return 1
  env FUTUREKL_MODEL="google/gemma-3-4b-pt" FUTUREKL_TRUNCATE_SIDE=left \
      FUTUREKL_OUT="$OUTBASE" \
      ./run_all.sh --profile full --only "$step" --retries 1 \
      > "$LOGDIR/v2_$step.log" 2>&1
  echo "== v2 $step done rc=$? $(date +%H:%M:%S)"
}

for _ in $(seq 1 900); do
  grep -q "ALL REVIEWER4 JOBS DONE" "$CHAIN4" 2>/dev/null && break
  sleep 60
done

run x3
run x1
run x6
run x9
echo "ALL SUITEV2 JOBS DONE $(date)"
