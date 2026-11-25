#!/usr/bin/env bash
# زنجیرهٔ ۷ (۲۵ نوامبر): تعمیرِ سه سلولِ OOM شدهٔ X3 روی سوئیت v2.
# چون run_all مرحلهٔ تمام‌شده را با نشانگر .done رد می‌کند، این بار --force لازم است؛
# سوزن‌ها: پانزده سلولِ سالم از خام‌ها خوانده می‌شود و فقط سه سلولِ جابه‌جاشده بازمحاسبه می‌شود.
# برای اینکه OOM تکرار نشود، فقط پس از تمام شدنِ زنجیرهٔ ۶ (group_judge) روی GPU می‌رود.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export FUTUREKL_SUITE_PATH="$ROOT/data/test_set_v2.jsonl"
OUTBASE="$ROOT/results/experiments_suitev2"
LOGDIR="$ROOT/results/pass2_logs"
CHAIN="$ROOT/results/pass2_chain.log"
OUTCHAIN="$ROOT/results/pass3_chain.log"
mkdir -p "$LOGDIR"
: > "$OUTCHAIN"

need_gb=${NEED_GB:-14}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  for _ in $(seq 1 900); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 15h" >>"$OUTCHAIN"; return 1
}

for _ in $(seq 1 900); do
  grep -q "ALL PASS2 JOBS DONE" "$CHAIN" 2>/dev/null && break
  sleep 60
done
echo "== x3v2 refill (force) start $(date +%H:%M:%S)" >>"$OUTCHAIN"
wait_gpu || exit 1
env FUTUREKL_MODEL="google/gemma-3-4b-pt" FUTUREKL_TRUNCATE_SIDE=left FUTUREKL_OUT="$OUTBASE" \
    ./run_all.sh --profile full --only x3 --force --retries 2 > "$LOGDIR/x3v2_refill.log" 2>&1
echo "== x3v2 refill (force) done rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
echo "ALL PASS3 JOBS DONE $(date)" >>"$OUTCHAIN"
