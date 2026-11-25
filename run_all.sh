#!/usr/bin/env bash
# =====================================================================================================
#  run_all.sh — runs every experiment needed to close the gaps of the thesis, in order, with error
#  handling, resume and a final report.
#
#  Usage:   ./run_all.sh [options]
#    --profile quick|full     quick = ~1-2 GPU hours smoke profile; full = thesis-grade sizes (days)  [quick]
#    --n N                    override the prompt count of every step (cap/m keep the profile values)
#    --smoke                  alias for --only preflight,tests,data,smoke (quick GPU sanity pass)
#    --only a,b,c             run only these steps         --skip a,b   skip these steps
#    --force                  ignore "done" markers and recompute (raw per-prompt data is still reused;
#                             delete $OUT/<step>/raw to recompute that too)
#    --retries N              attempts per step (default 3)   --timeout-min M   per-attempt limit (default 720)
#    --out DIR                output dir (default ./experiments_out)    --strict   abort at first failed step
#    --model ID               main model (default google/gemma-3-4b-pt)   --models a,b,c   models for 'matrix'
#    --truncate left|right    which end of an over-long prompt is kept (default right = original behaviour;
#                             use left for new work: the end of the prompt is preserved)
#    --use-cache false|omit   what the oracle passes as use_cache (default false = original behaviour;
#                             omit = argument not passed, per thesis rule 5; alias of the new
#                             FUTUREKL_ORACLE_USE_CACHE_ARG key)
#    --allow-synthetic        let the data step proceed with a synthetic-only suite (pipeline tests only;
#                             without it, missing real questions is a hard error)
#    --dry-run                print the plan only
#    -h | --help
#  Steps in order: preflight tests data smoke x1 x2 x6 x9 div x5 x3 matrix surrogate report
#  Exit codes: 0 all ok · 1 some step failed/partial (report still written) · 3 preflight failed
#                             · 4 another run is already writing to the same --out (lock)
#  FUTUREKL_FAKE=1 runs the whole chain on SYNTHETIC data (no GPU) — pipeline test only.
# =====================================================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PROFILE="${FUTUREKL_PROFILE:-quick}"; ONLY=""; SKIP=""; FORCE=0; RETRIES=3; TIMEOUT_MIN=720; STRICT=0; DRY=0
OUT="${FUTUREKL_OUT:-$ROOT/experiments_out}"
STEPS=(preflight tests data smoke x1 x2 x6 x9 div x5 x3 matrix surrogate report)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2;;
    --n) export FUTUREKL_N="$2"; shift 2;;
    --smoke) ONLY="preflight,tests,data,smoke"; shift;;
    --only) ONLY="$2"; shift 2;;
    --skip) SKIP="$2"; shift 2;;
    --force) FORCE=1; shift;;
    --retries) RETRIES="$2"; shift 2;;
    --timeout-min) TIMEOUT_MIN="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --strict) STRICT=1; shift;;
    --model) export FUTUREKL_MODEL="$2"; shift 2;;
    --models) export FUTUREKL_MODELS="$2"; shift 2;;
    --truncate) export FUTUREKL_TRUNCATE_SIDE="$2"; shift 2;;
    --use-cache) export FUTUREKL_USE_CACHE="$2"; shift 2;;
    --allow-synthetic) export FUTUREKL_ALLOW_SYNTHETIC=1; shift;;
    --dry-run) DRY=1; shift;;
    -h|--help) sed -n '2,27p' "$0"; exit 0;;
    *) echo "unknown option: $1 (try --help)"; exit 64;;
  esac
done
[[ "$PROFILE" == quick || "$PROFILE" == full ]] || { echo "--profile must be quick|full"; exit 64; }

# ---- python & environment -------------------------------------------------------------------------
if [[ -n "${PY:-}" ]]; then :; elif [[ -x "$ROOT/backend/.venv/bin/python" ]]; then PY="$ROOT/backend/.venv/bin/python"; else PY="$(command -v python3 || command -v python)"; fi
export PYTHONPATH="$ROOT:$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
export FUTUREKL_OUT="$OUT" FUTUREKL_PROFILE="$PROFILE"
export FUTUREKL_RESULTS="${FUTUREKL_RESULTS:-$OUT/_backend_results}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$OUT/logs" "$OUT/.done" "$FUTUREKL_RESULTS"
# single-run lock, per output dir: two concurrent runs would fight for the same GPU and for the same
# done-markers. The lock is released by the OS when the process exits (also on Ctrl-C or a crash).
exec 9>"$OUT/.lock"
if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
  echo "another run_all.sh is already writing to $OUT (lock: $OUT/.lock) - exiting instead of doubling the GPU load" >&2
  exit 4
fi
STATUS_TSV="$OUT/run_status.tsv"; [[ -f "$STATUS_TSV" ]] || printf 'step\tstatus\trc\tattempts\tseconds\tlog\n' > "$STATUS_TSV"

in_list() { [[ ",$2," == *",$1,"* ]]; }
selected() {
  local s="$1"
  [[ "$s" == report ]] && return 0                       # the report is always produced
  [[ -n "$ONLY" ]] && ! in_list "$s" "$ONLY" && return 1
  [[ -n "$SKIP" ]] && in_list "$s" "$SKIP" && return 1
  return 0
}
ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }

# ---- the command of each step ---------------------------------------------------------------------
cmd_for() {
  case "$1" in
    preflight) echo "$PY -m experiments.preflight";;
    tests)     echo "$PY -m pytest -q tests/test_experiments.py";;
    data)      echo "$PY -m experiments.prepare_data";;
    smoke)     echo "$PY -m experiments.smoke";;
    x1|x2|x6|x9|div|x5|x3|matrix|surrogate) echo "$PY -m experiments.steps $1 --profile $PROFILE";;
    report)    echo "$PY -m experiments.make_report";;
  esac
}

# ---- run one step with retries, OOM back-off, timeout and resume ------------------------------------
FAILED=(); PARTIAL=(); SKIPPED=(); OKS=()
run_step() {
  local name="$1" cmd log rc attempt=0 start end status
  cmd="$(cmd_for "$name")"; log="$OUT/logs/$name.log"
  if [[ $DRY -eq 1 ]]; then say "PLAN  $name :: $cmd"; return 0; fi
  if [[ $FORCE -eq 0 && -f "$OUT/.done/$name" ]]; then say "SKIP  $name (done; use --force to redo)"; SKIPPED+=("$name"); return 0; fi
  start=$(date +%s); : > "$log"
  while (( attempt < RETRIES )); do
    attempt=$((attempt+1))
    say "START $name (attempt $attempt/$RETRIES, profile=$PROFILE)"
    {
      echo "=== $(ts) attempt $attempt :: $cmd"
      echo "=== batch: FUTUREKL_BATCH_TOKENS=${FUTUREKL_BATCH_TOKENS:-default} FUTUREKL_BATCH=${FUTUREKL_BATCH:-default}"
    } >> "$log"
    # test hooks (selftest.sh): FUTUREKL_INJECT_FAIL="step:N" fails the first N attempts, FUTUREKL_INJECT_OOM likewise
    if [[ "${FUTUREKL_INJECT_FAIL:-}" == "$name:"* ]] && (( attempt <= ${FUTUREKL_INJECT_FAIL#*:} )); then
      echo "injected failure" >> "$log"; rc=1
    elif [[ "${FUTUREKL_INJECT_OOM:-}" == "$name:"* ]] && (( attempt <= ${FUTUREKL_INJECT_OOM#*:} )); then
      echo "torch.OutOfMemoryError: CUDA out of memory (injected)" >> "$log"; rc=1
    elif [[ "${FUTUREKL_INJECT_HARD:-}" == "$name" ]]; then
      echo "injected permanent failure" >> "$log"; rc=1
    else
      if command -v timeout >/dev/null 2>&1; then
        timeout --signal=TERM --kill-after=60 "${TIMEOUT_MIN}m" bash -c "$cmd" >> "$log" 2>&1; rc=$?
      else
        bash -c "$cmd" >> "$log" 2>&1; rc=$?
      fi
    fi
    if [[ $rc -eq 0 ]]; then status=ok; break; fi
    if [[ $rc -eq 2 ]]; then status=partial; break; fi               # result exists, some prompts failed: re-run later
    if [[ $name == preflight && $rc -eq 3 ]]; then status=failed; break; fi   # retrying will not help
    if grep -qiE "out of memory|CUDA error: .*memory|CUBLAS_STATUS_ALLOC_FAILED" "$log"; then
      local bt="${FUTUREKL_BATCH_TOKENS:-24000}" bb="${FUTUREKL_BATCH:-6}"
      export FUTUREKL_BATCH_TOKENS=$(( bt/2 > 512 ? bt/2 : 512 )) FUTUREKL_BATCH=$(( bb/2 > 1 ? bb/2 : 1 ))
      say "      OOM detected -> next attempt uses FUTUREKL_BATCH_TOKENS=$FUTUREKL_BATCH_TOKENS FUTUREKL_BATCH=$FUTUREKL_BATCH"
    elif [[ $rc -eq 124 || $rc -eq 137 ]]; then
      say "      timeout after ${TIMEOUT_MIN} min -> resuming from the saved raw data"
    else
      say "      failed (rc=$rc); last log lines:"; tail -n 5 "$log" | sed 's/^/        | /'
    fi
    status=failed; sleep 2
  done
  end=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$status" "$rc" "$attempt" "$((end-start))" "$log" >> "$STATUS_TSV"
  case "$status" in
    ok)      touch "$OUT/.done/$name"; OKS+=("$name"); say "OK    $name ($((end-start))s)";;
    partial) PARTIAL+=("$name"); say "PART  $name (some prompts failed; see $OUT/$name/errors.jsonl)";;
    *)       FAILED+=("$name"); say "FAIL  $name (rc=$rc) -> $log";;
  esac
  return 0
}

# ---- final summary + report: ALWAYS runs, also after Ctrl-C or a crash --------------------------------
FINALIZED=0
finalize() {
  [[ $FINALIZED -eq 1 ]] && return; FINALIZED=1
  [[ $DRY -eq 1 ]] && return
  say "building report ..."
  $PY -m experiments.make_report >> "$OUT/logs/report.log" 2>&1 && say "report: $OUT/REPORT.md" || say "report generation FAILED (see $OUT/logs/report.log)"
  echo; echo "================ SUMMARY ================"
  echo "ok:      ${OKS[*]:-none}"; echo "skipped: ${SKIPPED[*]:-none}"
  echo "partial: ${PARTIAL[*]:-none}"; echo "failed:  ${FAILED[*]:-none}"
  echo "output:  $OUT   (REPORT.md, REPORT.html, summary.json, run_status.tsv, logs/, <step>/result.json)"
  echo "========================================="
}
on_signal() { say "interrupted — finalizing with what exists"; finalize; exit 130; }
trap on_signal INT TERM
trap finalize EXIT

say "FutureKL experiments · profile=$PROFILE · out=$OUT · python=$PY${FUTUREKL_FAKE:+ · FAKE(synthetic) mode}"
for s in "${STEPS[@]}"; do
  [[ "$s" == report ]] && continue
  if ! selected "$s"; then say "SKIP  $s (not selected)"; continue; fi
  run_step "$s"
  if [[ "$s" == preflight && " ${FAILED[*]:-} " == *" preflight "* ]]; then
    say "preflight failed — fix the problems above (see $OUT/logs/preflight.log) and re-run"; EXIT_CODE=3; finalize; exit 3
  fi
  if [[ $STRICT -eq 1 && ${#FAILED[@]} -gt 0 ]]; then say "--strict: aborting after failure of ${FAILED[*]}"; break; fi
done
finalize
[[ ${#FAILED[@]} -eq 0 && ${#PARTIAL[@]} -eq 0 ]] && exit 0 || exit 1
