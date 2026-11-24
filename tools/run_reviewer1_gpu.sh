#!/usr/bin/env bash
# Reviewer item 1: position share under (a) a second, instruction-tuned model and (b) a longer horizon.
# Queue (GPU 0, sequential): x2 Qwen m32 · x2 gemma m100 · x2 Qwen m100 · surrogate Qwen m64.
# Official settings kept identical to the full run: profile full, truncate left, same prompt seeds.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export FUTUREKL_SUITE_PATH="$ROOT/data/test_set.jsonl"
OUTBASE="$ROOT/results/experiments_reviewer1"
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

run() {  # run <name> <model> <m-or-'-'> <step>
  local name="$1" model="$2" m="$3" step="$4"
  echo "== $name start $(date +%H:%M:%S)"
  wait_gpu || return 1
  env FUTUREKL_MODEL="$model" FUTUREKL_TRUNCATE_SIDE=left FUTUREKL_OUT="$OUTBASE/$name" \
      ${m:+FUTUREKL_M=$m} \
      ./run_all.sh --profile full --only "$step" --retries 1 \
      > "$LOGDIR/$name.log" 2>&1
  echo "== $name done rc=$? $(date +%H:%M:%S)"
}

run x2_qwen_m32   "Qwen/Qwen2.5-3B-Instruct"    ""    x2
run x2_gemma_m100 "google/gemma-3-4b-pt"        "100" x2
run x2_qwen_m100  "Qwen/Qwen2.5-3B-Instruct"    "100" x2
run sur_qwen_m64  "Qwen/Qwen2.5-3B-Instruct"    ""    surrogate
echo "ALL REVIEWER1 JOBS DONE $(date)"
