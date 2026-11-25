#!/usr/bin/env bash
# زنجیرهٔ ۱۰ (۲۵ نوامبر، بازبین §۲٫۱): ماتریس کامل روش‌ها با داور evict روی سوئیتِ تمیز.
# فقط پس از تمام‌شدنِ بازسازیِ X3 (پردازشِ experiments.steps x3) و آزادبودنِ GPU اجرا می‌شود.
# خروجی: results/experiments_evictmatrix/evict_matrix/result.json
#   - per_model: همان analyze_matrixِ رسمی، ولی برچسب‌ها از run_evict
#   - vs_remove: اسپیرمنِ میان‌روشی remove↔evict و ادعاهایِ «last_k برتر است» که می‌مانند/برمی‌گردند
# پیکربندیِ قفل‌شده (PREREG-FK-001): سوئیتِ اجرایِ رسمی (test_set.jsonl v2)، سقف 384، افق 24،
# frac 0.20، دانهٔ 11، برشِ چپ، gemma-3-4b-pt.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUTCHAIN="$ROOT/results/pass8_evictmatrix.log"
: > "$OUTCHAIN"

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  local need=$1
  for _ in $(seq 1 1440); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need" ]; then export FUTUREKL_GPU=$g; echo "GPU $g free: $(free_gb "$g")GB (need ${need})" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 24h (need ${need})" >>"$OUTCHAIN"; return 1
}

echo "== pass8: waiting for x3 refill to finish $(date +%H:%M:%S)" >>"$OUTCHAIN"
for _ in $(seq 1 1440); do
  pgrep -f 'experiments.steps x3' >/dev/null || break
  sleep 60
done

echo "== x3 gone; evict_matrix start $(date +%H:%M:%S)" >>"$OUTCHAIN"
if wait_gpu "${NEED_GB:-20}"; then
  env FUTUREKL_MODEL="google/gemma-3-4b-pt" FUTUREKL_TRUNCATE_SIDE=left \
      FUTUREKL_OUT="$ROOT/results/experiments_evictmatrix" \
      FUTUREKL_MATRIX_BASE="$ROOT/results/experiments_full_20261120/matrix/result.json" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$ROOT/backend/.venv/bin/python" -m experiments.steps evict_matrix --profile full \
      >>"$OUTCHAIN" 2>&1
  rc=$?
  echo "== evict_matrix rc=$rc $(date +%H:%M:%S)" >>"$OUTCHAIN"
else
  rc=1
fi
echo "PASS8 DONE rc=$rc" >>"$OUTCHAIN"
