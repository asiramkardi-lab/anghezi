#!/usr/bin/env bash
# زنجیرهٔ ۱۳ب (۲۹ نوامبر، دورِ یازدهم): بازاجرایِ آزمون‌هایِ X با کدِ نگهبان‌دار —
# همانِ پیکربندیِ کاملِ experiments_full_20261120 (پروفایلِ full، برشِ چپ) که عددهایِ
# پین‌شدۀ §۲٫۲ و §۶٫۱۶ از آن است. خروجی: results/experiments_guarded_20261129/<step>/.
# پیش‌نیاز: هیچ‌گاه هم‌زمانِ run_pass12_matrix_g.sh روی یکِ GPU اجرا نشود (GPUS پیش‌فرض ۰).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass12b_xsuite_g.log"
: > "$OUTCHAIN"

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  local need=$1
  for _ in $(seq 1 2880); do
    for g in ${GPUS:-0 1}; do
      if [ "$(free_gb "$g")" -ge "$need" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB (need ${need}) $(date +%H:%M:%S)" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 48h (need ${need})" >>"$OUTCHAIN"; return 1
}

rc_all=0
for step in x1 x2 x6 x9 div; do
  echo "== pass12b guarded $step start $(date +%H:%M:%S)" >>"$OUTCHAIN"
  if wait_gpu "${NEED_GB:-16}"; then
    env FUTUREKL_OUT="$ROOT/results/experiments_guarded_20261129" \
        FUTUREKL_TRUNCATE_SIDE=left \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$ROOT/backend/.venv/bin/python" -m experiments.steps "$step" --profile full \
        >>"$OUTCHAIN" 2>&1
    rc=$?
    echo "== guarded $step rc=$rc $(date +%H:%M:%S)" >>"$OUTCHAIN"
    [ $rc -ne 0 ] && rc_all=$rc
  else
    rc_all=1
  fi
done
echo "PASS12B DONE rc=$rc_all $(date +%H:%M:%S)" >>"$OUTCHAIN"
