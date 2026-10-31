#!/usr/bin/env bash
# Stop the Future-KL Lab on gp01: backend (:8001) + frontend (:3001).
# - Kills by PORT-PID only, never by process-name pattern (patterns in an ssh
#   command line can match the calling shell itself and kill the session).
# - Data/results/training artifacts under ./results and ./data are NEVER touched.
# Restart with:  ./start_all.sh
set -u

PORTS=(8001 3001)
stop_port() {
  local port="$1"
  for pass in 1 2 3; do
    PIDS=$(ss -tlnp 2>/dev/null | grep ":$port" | grep -oE "pid=[0-9]+" | cut -d= -f2 | sort -u)
    [ -z "$PIDS" ] && break
    echo "  :$port -> stopping pid(s) $PIDS (pass $pass)"
    kill $PIDS 2>/dev/null
    [ "$pass" -ge 2 ] && kill -9 $PIDS 2>/dev/null
    sleep 2
  done
}

echo "== Future-KL Lab : halt =="
for p in "${PORTS[@]}"; do
  if ss -tlnp 2>/dev/null | grep -q ":$p"; then
    stop_port "$p"
  else
    echo "  :$p -> already down"
  fi
done

LEFT=$(ss -tlnp 2>/dev/null | grep -E ":(8001|3001)" || true)
if [ -z "$LEFT" ]; then
  echo "OK: backend(:8001) and frontend(:3001) are both stopped."
else
  echo "WARNING: still listening:"; echo "$LEFT"; exit 1
fi
