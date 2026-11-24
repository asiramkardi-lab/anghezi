#!/usr/bin/env bash
# پاسِ دوبارهٔ ایمن: هر شغلِ reviewer1 که در run_status.tsv «ok» نشده، پس از
# آزادشدنِ کارت از rawِ موجود ادامه می‌یابد (raw/ رزومه‌پذیر است).
# مستقل از زنجیرهٔ اصلی اجرا می‌شود تا فایلِ درحال‌اجرا ویرایش نشود.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export FUTUREKL_SUITE_PATH="$ROOT/data/test_set.jsonl"
OUTBASE="$ROOT/results/experiments_reviewer1"
LOGDIR="$ROOT/results/experiments_reviewer1_logs"
CHAIN="$ROOT/results/experiments_reviewer1_logs_chain.log"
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

run() {  # run <name> <model> <m> — ادامه از OUT موجود
  local name="$1" model="$2" m="$3"
  echo "== retry $name start $(date +%H:%M:%S)"
  wait_gpu || return 1
  env FUTUREKL_MODEL="$model" FUTUREKL_TRUNCATE_SIDE=left FUTUREKL_OUT="$OUTBASE/$name" \
      FUTUREKL_M="$m" \
      ./run_all.sh --profile full --only x2 --retries 1 \
      > "$LOGDIR/retry_$name.log" 2>&1
  echo "== retry $name done rc=$? $(date +%H:%M:%S)"
}

# صبر تا زنجیرهٔ اصلی تمام شود (marker)، حداکثر ~۸ ساعت
for _ in $(seq 1 480); do
  grep -q "ALL REVIEWER1 JOBS DONE" "$CHAIN" 2>/dev/null && break
  sleep 60
done

grep -q "^x2$.ok" "$OUTBASE/x2_gemma_m100/run_status.tsv" 2>/dev/null || run x2_gemma_m100 "google/gemma-3-4b-pt" 100
grep -q "^x2$.ok" "$OUTBASE/x2_qwen_m100/run_status.tsv" 2>/dev/null  || run x2_qwen_m100 "Qwen/Qwen2.5-3B-Instruct" 100
grep -q "^surrogate$.ok" "$OUTBASE/sur_qwen_m64/run_status.tsv" 2>/dev/null || run sur_qwen_m64 "Qwen/Qwen2.5-3B-Instruct" 64
echo "RETRY PASS DONE $(date)"
