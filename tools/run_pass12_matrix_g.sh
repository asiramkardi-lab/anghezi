#!/usr/bin/env bash
# زنجیرهٔ ۱۳ (۲۹ نوامبر، دورِ یازدهمِ بازبین — باگِ مرزِ دنبالهٔ بسته‌شده):
# بازاجرایِ ماتریسِ کاملِ ۲۵ روشه با کدِ نگهبان‌دارِ oracle.fwd (فیلادِ F1 فورک،
# اثباتِ فعالِ باگ روی نسخۀ رسمیِ 5.20.2 در tools/packed_gap_test.py و
# results/remove_guard_effect.json).
# خروجی: results/experiments_guarded_20261129/ — اجرایِ کهنیِ experiments_matrixrefresh
# دست‌نخورده می‌ماند تا مقایسهٔ رسمیِ پیش/پس ممکن شود.
# پیکربندیِ قفل‌شده مثلِ pass10: سوئیتِ رسمی، ۴۸ پرسش، سقف 384، افق 24، دانهٔ 11، برشِ چپ، سه مدل.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass12_matrix_g.log"
: > "$OUTCHAIN"

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  local need=$1
  for _ in $(seq 1 2880); do
    for g in ${GPUS:-1 0}; do
      if [ "$(free_gb "$g")" -ge "$need" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB (need ${need}) $(date +%H:%M:%S)" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 48h (need ${need})" >>"$OUTCHAIN"; return 1
}

echo "== pass12a guarded matrix start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB:-20}"; then
  env FUTUREKL_OUT="$ROOT/results/experiments_guarded_20261129" \
      FUTUREKL_TRUNCATE_SIDE=left \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$ROOT/backend/.venv/bin/python" -m experiments.steps matrix --profile full \
      >>"$OUTCHAIN" 2>&1
  rc=$?
  echo "== guarded matrix rc=$rc $(date +%H:%M:%S)" >>"$OUTCHAIN"
else
  rc=1
fi

echo "== pass12a guarded neutral48 start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB:-20}"; then
  env FUTUREKL_TRUNCATE_SIDE=left PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$ROOT/backend/.venv/bin/python" "$ROOT/tools/neutral_probe.py" \
      --n 50 --out "$ROOT/results/neutral_probe48_g.json" \
      >>"$OUTCHAIN" 2>&1
  rc2=$?
else
  rc2=1
fi
echo "PASS12A DONE rc=$rc/$rc2 $(date +%H:%M:%S)" >>"$OUTCHAIN"
