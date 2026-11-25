#!/usr/bin/env bash
# زنجیرهٔ ۶ (بازبین ۲۵ نوامبر): دو کارِ عقب‌مانده.
#  ۱) سه سلولِ X3 روی سوئیت v2 که در زنجیرهٔ ۵ با CUDA-OOM بیرون افتادند
#     (rawهای معیوب جابه‌جا می‌شوند تا مرحله فقط همان سه سلول را بسازد).
#  ۲) tools/group_judge.py gpu که در زنجیرهٔ ۲ به‌خاطر نبودِ مسیرِ backend شکست
#     (ModuleNotFoundError: app) — اصلاح شد و اینجا دوباره صف می‌شود.
# خروجی‌ها: results/experiments_suitev2/x3/result.json · results/group_judge_gpu.json
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export FUTUREKL_SUITE_PATH="$ROOT/data/test_set_v2.jsonl"
OUTBASE="$ROOT/results/experiments_suitev2"
LOGDIR="$ROOT/results/pass2_logs"
CHAIN="$ROOT/results/pass2_chain.log"
mkdir -p "$LOGDIR"
: > "$CHAIN"

need_gb=${NEED_GB:-14}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  for _ in $(seq 1 900); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB" >>"$CHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 15h" >>"$CHAIN"; return 1
}

# ---- 1. X3 v2: حذفِ سلول‌های آلوده به OOM
for f in x3__cap4000_m32_synth_niah x3__cap4000_m100_synth_kv x3__cap4000_m100_synth_niah; do
  p="$OUTBASE/x3/raw/$f.json"
  [ -f "$p" ] && mv "$p" "$p.oom" && echo "moved aside $f" >>"$CHAIN"
done
echo "== x3v2 refill start $(date +%H:%M:%S)" >>"$CHAIN"
wait_gpu || exit 1
env FUTUREKL_MODEL="google/gemma-3-4b-pt" FUTUREKL_TRUNCATE_SIDE=left FUTUREKL_OUT="$OUTBASE" \
    ./run_all.sh --profile full --only x3 --retries 2 > "$LOGDIR/x3v2_refill.log" 2>&1
echo "== x3v2 refill done rc=$? $(date +%H:%M:%S)" >>"$CHAIN"

# ---- 2. group-judge روی GPU
echo "== group_judge start $(date +%H:%M:%S)" >>"$CHAIN"
wait_gpu || exit 1
env CUDA_VISIBLE_DEVICES="${FUTUREKL_GPU:-0}" backend/.venv/bin/python tools/group_judge.py gpu \
    > "$LOGDIR/group_judge.log" 2>&1
echo "== group_judge done rc=$? $(date +%H:%M:%S)" >>"$CHAIN"
echo "ALL PASS2 JOBS DONE $(date)" >>"$CHAIN"
