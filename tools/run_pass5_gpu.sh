#!/usr/bin/env bash
# زنجیرهٔ ۸ (۲۵ نوامبر): اجرایِ دوبارهٔ آزمونِ «ارزشِ گروهیِ داور» با مداخلهٔ درست.
# اجرایِ نخست (۰۷:۵۱) V(S) را با ماسکِ توجه (evict) می‌سنجید؛ ولی داورِ رسمیِ رساله توکن را
# واقعاً حذف می‌کند (run_remove) و گامِ X6 نشان می‌دهد این دو مداخله با هم تفاوت‌اند
# (ρِ اهمیت با جایگاه: 0.951 زیرِ remove در برابر 0.221 زیرِ evict). پس اعدادِ آن اجرایِ
# نخست با بقیهٔ رساله قابلِ مقایسه نیست و بایگانی می‌ماند؛ این اجرا همه‌چیز را با
# حذفِ واقعی بازمحاسبه می‌کند و در results/group_judge_gpu_remove.json می‌نویسد.
# برای OOM نشدن، فقط پس از تمام شدنِ زنجیرهٔ ۴ (آزمونِ دقتِ وظیفه) روی GPU می‌رود.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOGDIR="$ROOT/results/pass2_logs"
CHAIN="$ROOT/results/pass4_chain.log"
OUTCHAIN="$ROOT/results/pass5_chain.log"
mkdir -p "$LOGDIR"
: > "$OUTCHAIN"

need_gb=${NEED_GB:-14}
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'; }
wait_gpu() {
  for _ in $(seq 1 900); do
    for g in 0 1; do
      if [ "$(free_gb "$g")" -ge "$need_gb" ]; then export CUDA_VISIBLE_DEVICES=$g; echo "GPU $g free: $(free_gb "$g")GB" >>"$OUTCHAIN"; return 0; fi
    done
    sleep 60
  done
  echo "no GPU capacity after 15h" >>"$OUTCHAIN"; return 1
}

for _ in $(seq 1 900); do
  grep -q "ALL TASKACC2 JOBS DONE" "$CHAIN" 2>/dev/null && break
  sleep 60
done
echo "== group_judge (remove semantics) start $(date +%H:%M:%S)" >>"$OUTCHAIN"
wait_gpu || exit 1
backend/.venv/bin/python tools/group_judge.py gpu > "$LOGDIR/group_judge_remove.log" 2>&1
echo "== group_judge (remove semantics) done rc=$? $(date +%H:%M:%S)" >>"$OUTCHAIN"
echo "ALL PASS5 JOBS DONE $(date)" >>"$OUTCHAIN"
