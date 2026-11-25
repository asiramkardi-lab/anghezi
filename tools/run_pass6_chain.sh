#!/usr/bin/env bash
# زنجیرهٔ ۹ (۲۵ نوامبر): دو کارِ پشتِ سرِ هم، فقط پس از تمام شدنِ group_judge (زنجیرهٔ ۵).
#  ۱) تلاشِ دوباره برای سه سلولِ OOM شدهٔ X3 روی سوئیت v2.
#     علتِ خطایِ دورِ دوم: پُرشدنِ GPU به‌وسیلهٔ پردازش‌هایِ بیرونی در میانهٔ اجرا؛
#     این بار با NEED_GB=20 و expandable_segments (ضدِ تکه‌تکه‌شدنِ حافظه).
#  ۲) آزمونِ دقتِ وظیفه (task_accuracy v2) — دورِ دوم، پس از رفعِ باگِ skipped_short.
# خروجی‌ها: خام‌هایِ x3 و results/experiments_taskacc_v2/raw، سپس results/task_accuracy.json.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass6_chain.log"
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

for _ in $(seq 1 1440); do
  grep -q "ALL PASS5 JOBS DONE" "$ROOT/results/pass5_chain.log" 2>/dev/null && break
  sleep 60
done

echo "== x3v2 refill retry start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB_X3:-20}"; then
  # توجه: FUTUREKL_GPU به config.py داده می‌شود و همان index فیزیکی را به cuda می‌دهد؛
  # پس CUDA_VISIBLE_DEVICES را ست نمی‌کنیم (استعارهٔ دوگانه باعث cuda:1 ناموجود می‌شد).
  env FUTUREKL_SUITE_PATH="$ROOT/data/test_set_v2.jsonl" \
      FUTUREKL_MODEL="google/gemma-3-4b-pt" FUTUREKL_TRUNCATE_SIDE=left \
      FUTUREKL_OUT="$ROOT/results/experiments_suitev2" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      ./run_all.sh --profile full --only x3 --force --retries 3 > "$LOGDIR/x3v2_refill2.log" 2>&1
  echo "== x3v2 refill retry done rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
else
  echo "== x3v2 refill retry SKIPPED (no GPU) $(date +%H:%M:%S)" >>"$OUTCHAIN"
fi

echo "== task_accuracy v2 probe (retry) start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB_TASK:-14}"; then
  env FUTUREKL_TASK_SUITE="$ROOT/data/task_suite.jsonl" \
      FUTUREKL_TASK_N=16 FUTUREKL_TASK_CUE=$'\nAnswer:' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      backend/.venv/bin/python tools/task_accuracy_probe.py probe > "$LOGDIR/taskacc2_retry.log" 2>&1
  echo "== probe done rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
  backend/.venv/bin/python tools/task_accuracy_probe.py report >> "$LOGDIR/taskacc2_retry.log" 2>&1
  echo "== report rc=$?" >>"$OUTCHAIN"
else
  echo "== task_accuracy SKIPPED (no GPU) $(date +%H:%M:%S)" >>"$OUTCHAIN"
fi

echo "ALL PASS6 JOBS DONE $(date)" >>"$OUTCHAIN"
