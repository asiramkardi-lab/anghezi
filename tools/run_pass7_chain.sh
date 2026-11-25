#!/usr/bin/env bash
# زنجیرهٔ ۱۰ (۲۵ نوامبر، پس از گزارشِ آسیب‌شناسیِ err.md بند ۳٫۳):
# جایگزینِ زنجیرهٔ ۶ که ۸ ساعت در انتظارِ ۲۰ گیگابایت حافظهٔ پیوسته ماند.
# دو تغییر:
#  ۱) ترتیبِ معکوس: آزمونِ دقتِ وظیفه (سبک، بند 6.14) اول اجرا می‌شود تا گرهٔ سند باز شود؛
#     پُرخوانیِ x3 (سنگین) بعد می‌آید و اگر باز ناموفق بود، سند با قیدِ n=5 می‌ماند.
#  ۲) به‌جای انتظارِ آستانهٔ ۲۰ گیگ، بارِ حافظه کم می‌شود: دستهٔ تک‌تایی + batch_tokens کوچک
#     + expandable_segments. آستانه‌ها: ۱۰ گیگ برای taskacc، ۱۴ گیگ برای x3·dستهٔ‌۱.
# خروجی‌ها: results/experiments_taskacc_v2/raw، results/task_accuracy.json، خام‌هایِ x3.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass7_chain.log"
LOGDIR="$ROOT/results/pass2_logs"
mkdir -p "$LOGDIR"
: > "$OUTCHAIN"

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  local need=$1
  for _ in $(seq 1 1440); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB (need ${need})" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 24h (need ${need})" >>"$OUTCHAIN"; return 1
}

echo "== task_accuracy v2 (first, light) start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB_TASK:-10}"; then
  env FUTUREKL_TASK_SUITE="$ROOT/data/task_suite.jsonl" \
      FUTUREKL_TASK_N=16 FUTUREKL_TASK_CUE=$'\nAnswer:' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      backend/.venv/bin/python tools/task_accuracy_probe.py probe > "$LOGDIR/taskacc3.log" 2>&1
  echo "== probe done rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
  backend/.venv/bin/python tools/task_accuracy_probe.py report >> "$LOGDIR/taskacc3.log" 2>&1
  echo "== report rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
else
  echo "== task_accuracy SKIPPED (no GPU) $(date +%H:%M:%S)" >>"$OUTCHAIN"
fi

echo "== x3v2 refill (batch=1) start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB_X3:-14}"; then
  env FUTUREKL_SUITE_PATH="$ROOT/data/test_set_v2.jsonl" \
      FUTUREKL_MODEL="google/gemma-3-4b-pt" FUTUREKL_TRUNCATE_SIDE=left \
      FUTUREKL_OUT="$ROOT/results/experiments_suitev2" \
      FUTUREKL_BATCH=1 FUTUREKL_BATCH_TOKENS=4200 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      ./run_all.sh --profile full --only x3 --force --retries 2 > "$LOGDIR/x3v2_refill3.log" 2>&1
  echo "== x3v2 refill done rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
else
  echo "== x3v2 refill SKIPPED (no GPU) $(date +%H:%M:%S)" >>"$OUTCHAIN"
fi

echo "ALL PASS7 JOBS DONE $(date)" >>"$OUTCHAIN"
