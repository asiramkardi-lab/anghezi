#!/usr/bin/env bash
# زنجیرهٔ ۱۱ (۲۵ نوامبر، بازبین §۲٫۲): کاوشِ توکنِ خنثی (neutral probe).
# فقط پس از «PASS8 DONE» در لاگِ زنجیرهٔ ۸ و یافتنِ ۲۰ گیگابایتِ آزاد اجرا می‌شود.
# خروجی: results/neutral_probe.json
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass9_neutral.log"
: > "$OUTCHAIN"

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  local need=$1
  for _ in $(seq 1 1440); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 24h" >>"$OUTCHAIN"; return 1
}

echo "== pass9: waiting for pass8 $(date +%H:%M:%S)" >>"$OUTCHAIN"
for _ in $(seq 1 2880); do
  grep -q "PASS8 DONE" "$ROOT/results/pass8_evictmatrix.log" 2>/dev/null && break
  sleep 60
done

echo "== neutral probe start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB:-20}"; then
  env FUTUREKL_TRUNCATE_SIDE=left PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$ROOT/backend/.venv/bin/python" "$ROOT/tools/neutral_probe.py" --n 16 \
      >>"$OUTCHAIN" 2>&1
  rc=$?
else
  rc=1
fi
echo "PASS9 DONE rc=$rc $(date +%H:%M:%S)" >>"$OUTCHAIN"
