#!/usr/bin/env bash
# گامِ سیزدهم: بازپخشِ پیکربندی‌هایِ بند 6.11 (X2 أفق/مدلِ دوم + surrogate) با کدِ محافظت‌شده.
# آینهٔ tools/run_reviewer1_gpu.sh؛ تنها تفاوت: مسیرِ خروجیِ «_g» و کدِ رفع‌شدهٔ oracle.fwd.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export FUTUREKL_SUITE_PATH="$ROOT/data/test_set.jsonl"
OUTBASE="$ROOT/results/experiments_guarded_20261129_reviewer1"
LOGDIR="$ROOT/results"
mkdir -p "$LOGDIR"

GPUS="${GPUS:-0 1}"
need_gb=${NEED_GB:-15}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  for _ in $(seq 1 720); do
    for g in $GPUS; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 12h"; return 1
}

run() {  # run <name> <model> <m-or-'-'> <step>
  local name="$1" model="$2" m="$3" step="$4"
  echo "== $name start $(date +%H:%M:%S)"
  wait_gpu || return 1
  env FUTUREKL_MODEL="$model" FUTUREKL_TRUNCATE_SIDE=left FUTUREKL_OUT="$OUTBASE/$name" \
      ${m:+FUTUREKL_M=$m} \
      ./run_all.sh --profile full --only "$step" --retries 1 \
      > "$LOGDIR/pass13_${name}_g.log" 2>&1
  echo "== $name rc=$? $(date +%H:%M:%S)"
}

run x2_qwen_m32   "Qwen/Qwen2.5-3B-Instruct"    ""    x2
run x2_qwen_m64   "Qwen/Qwen2.5-3B-Instruct"    "64"  x2
run x2_gemma_m100 "google/gemma-3-4b-pt"        "100" x2
run x2_qwen_m100  "Qwen/Qwen2.5-3B-Instruct"    "100" x2
run sur_qwen_m64  "Qwen/Qwen2.5-3B-Instruct"    ""    surrogate
echo "PASS13 DONE $(date +%H:%M:%S)"
