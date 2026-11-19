#!/usr/bin/env bash
# pack_results.sh — build results_pack.tar.gz from one or more experiment output dirs.
# Usage: ./pack_results.sh [out-dir ...]     (default: ./experiments_out)
# Includes: REPORT.md, summary.json, run_status.tsv, figures, every <step>/result.json and
# errors.jsonl, and logs. EXCLUDES raw per-prompt .npz (large; regenerate with run_all.sh).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIRS=("${@:-$ROOT/experiments_out}")
OUT="$ROOT/results_pack.tar.gz"
LIST=$(mktemp)
for d in "${DIRS[@]}"; do
  d="$(cd "$d" 2>/dev/null && pwd)" || { echo "skip missing dir: $d"; continue; }
  (cd "$(dirname "$d")" && find "$(basename "$d")" -maxdepth 3 -type f \
     \( -name REPORT.md -o -name REPORT.html -o -name summary.json -o -name run_status.tsv \
        -o -name result.json -o -name errors.jsonl -o -name 'fig_*.png' -o -path '*/logs/*.log' \) \
     >> "$LIST")
done
if [[ ! -s "$LIST" ]]; then echo "nothing to pack"; rm -f "$LIST"; exit 1; fi
(cd "$(dirname "${DIRS[0]}")" && tar czf "$OUT" -T "$LIST")
rm -f "$LIST"
echo "packed: $OUT ($(du -h "$OUT" | cut -f1), $(tar tzf "$OUT" | wc -l) files)"
