#!/usr/bin/env bash
# Self-test of the orchestrator on SYNTHETIC data (no GPU, no model, ~2 min). Checks: retry after a
# failure, OOM back-off, a permanently failing step (must not stop the others), resume, --only, --dry-run,
# and that the report is always written.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="$(mktemp -d)"; pass=0; fail=0
ok()  { echo "  PASS  $1"; pass=$((pass+1)); }
bad() { echo "  FAIL  $1"; fail=$((fail+1)); }
chk() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }

echo "== run 1: injected failures (x2 fails once, x5 OOMs once, x9 fails permanently)"
FUTUREKL_FAKE=1 FUTUREKL_INJECT_FAIL="x2:1" FUTUREKL_INJECT_OOM="x5:1" FUTUREKL_INJECT_HARD="x9" \
  ./run_all.sh --out "$OUT" --retries 3 > "$OUT/run1.txt" 2>&1; rc=$?
chk "exit code is 1 when a step failed"                    "[[ $rc -eq 1 ]]"
chk "x2 recovered on attempt 2"                            "grep -P '^x2\tok\t0\t2\t' $OUT/run_status.tsv >/dev/null"
chk "x5 recovered after OOM with smaller batch"            "grep -P '^x5\tok\t0\t2\t' $OUT/run_status.tsv >/dev/null && grep -q 'OOM detected' $OUT/run1.txt"
chk "x9 reported failed after 3 attempts"                  "grep -P '^x9\tfailed\t1\t3\t' $OUT/run_status.tsv >/dev/null"
chk "steps after the failed one still ran (matrix ok)"     "grep -P '^matrix\tok' $OUT/run_status.tsv >/dev/null"
chk "report written despite the failure"                   "[[ -s $OUT/REPORT.md && -s $OUT/summary.json ]]"
chk "report marks x9 as not run"                           "grep -q 'اجرا نشده' $OUT/REPORT.md"

echo "== run 2: resume (everything done is skipped, x9 retried)"
FUTUREKL_FAKE=1 ./run_all.sh --out "$OUT" --retries 1 > "$OUT/run2.txt" 2>&1; rc=$?
chk "done steps are skipped"                               "grep -q 'SKIP  x1 (done' $OUT/run2.txt"
chk "x9 now succeeds"                                      "grep -P '^x9\tok' $OUT/run_status.tsv | tail -1 | grep -q ok"
chk "exit code 0 when everything is ok"                    "[[ $rc -eq 0 ]]"

echo "== run 3: --only and --dry-run"
FUTUREKL_FAKE=1 ./run_all.sh --out "$OUT" --only x1 --force > "$OUT/run3.txt" 2>&1
chk "--only runs just x1 (x2 not selected)"                "grep -q 'SKIP  x2 (not selected)' $OUT/run3.txt"
FUTUREKL_FAKE=1 ./run_all.sh --out "$OUT/dry" --dry-run > "$OUT/run4.txt" 2>&1
chk "--dry-run prints the plan and runs nothing"           "grep -q 'PLAN  x2' $OUT/run4.txt && [[ ! -s $OUT/dry/REPORT.md ]]"

echo; echo "self-test: $pass passed, $fail failed   (workdir: $OUT)"
[[ $fail -eq 0 ]]
