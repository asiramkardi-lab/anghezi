#!/usr/bin/env bash
# زنجیرهٔ ۱۲ (۲۶ نوامبر، دورِ هفتمِ بازبین): کاوشِ خنثی روی همۀ ۴۸ پرسشِ سوئیتِ رسمی،
# با دو زوجِ تازهٔ neutral↔evict و zero↔evict که در شمارۀ ۱۳پرسشی محاسبه نشده بودند.
# خروجی: results/neutral_probe48.json (فایلِ پین‌شدۀ pass9 دست‌نخورده می‌ماند).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass11_neutral48.log"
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

echo "== pass11: neutral probe 48-prompt start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB:-20}"; then
  env FUTUREKL_TRUNCATE_SIDE=left PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$ROOT/backend/.venv/bin/python" "$ROOT/tools/neutral_probe.py" \
      --n 50 --out "$ROOT/results/neutral_probe48.json" \
      >>"$OUTCHAIN" 2>&1
  rc=$?
else
  rc=1
fi
echo "PASS11 DONE rc=$rc $(date +%H:%M:%S)" >>"$OUTCHAIN"
