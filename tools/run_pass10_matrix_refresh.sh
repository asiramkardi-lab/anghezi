#!/usr/bin/env bash
# زنجیرهٔ ۱۲ (۲۵ نوامبر، پیوست الف بند ۳۹ / §۳٫۱): بازاجرای ماتریسِ کاملِ ۲۵ روشه با کدِ رفع‌شده
# (paddingِ max-pool، زمان‌بندیِ PyramidKV، نرمال‌سازیِ امتیازِ fastgen — رفعهایِ ۲۵ نوامبر).
# خروجی: results/experiments_matrixrefresh/ — مقایسهٔ تازه با اجرایِ مرجع 20261120 پس از پایان.
# پیکربندیِ قفل‌شده: سوئیتِ رسمی، ۴۸ پرسش، سقف 384، افق 24، دانهٔ 11، برشِ چپ، سه مدلِ پیش‌فرض.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass10_matrixrefresh.log"
: > "$OUTCHAIN"

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  local need=$1
  for _ in $(seq 1 2880); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB (need ${need}) $(date +%H:%M:%S)" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 48h (need ${need})" >>"$OUTCHAIN"; return 1
}

echo "== pass10 matrix refresh start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB:-20}"; then
  env FUTUREKL_OUT="$ROOT/results/experiments_matrixrefresh" \
      FUTUREKL_TRUNCATE_SIDE=left \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$ROOT/backend/.venv/bin/python" -m experiments.steps matrix --profile full \
      >>"$OUTCHAIN" 2>&1
  rc=$?
  echo "== matrix refresh rc=$rc $(date +%H:%M:%S)" >>"$OUTCHAIN"
else
  rc=1
fi
echo "PASS10 DONE rc=$rc" >>"$OUTCHAIN"
