#!/usr/bin/env bash
# Start Future-KL Lab (backend :8001 + frontend :3001) on gp01.
set -e
cd "$(dirname "$0")"

echo "[backend] starting on :8001 ..."
cd backend
[ -x .venv/bin/python ] || python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
pkill -f "uvicorn app[.]main" 2>/dev/null || true
nohup ./run.sh > /tmp/fk_backend.log 2>&1 & disown

echo "[frontend] starting on :3001 ..."
cd ../frontend
[ -d node_modules ] || npm install --no-audit --no-fund
pkill -f "nuxt dev --host 0.0.0.0 --port 3001" 2>/dev/null || true
nohup npx nuxt dev --host 0.0.0.0 --port 3001 > /tmp/fk_nuxt.log 2>&1 & disown

echo "done.  backend: http://172.16.22.61:8001/docs   frontend: http://172.16.22.61:3001"


# ssh gp01 && cd /home/arahnema/sources/dr/futurekl
# ./start_all.sh            # → GPU0 (پیشفرض الان)
# FUTUREKL_GPU=1 ./start_all.sh   # یکبار این اجرا روی GPU1