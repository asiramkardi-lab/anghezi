#!/usr/bin/env bash
# Rerun the battery3 jobs that were blocked by the NFS cache outage (2026-11-12).
# Uses the new local HF cache so nothing touches the degraded /mnt/cephfs mount.
# Usage: ./recover_blocked.sh          (run from proposal_eval/)
set -u
cd "$(dirname "$0")"

export HF_HOME=/home/arahnema/.cache/hf-local
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
set -a; source /home/arahnema/sources/ai/ft/data/hf/.env; set +a   # HF_TOKEN for gated repos


echo "[recover] $(date -Is) restarting backend with FUTUREKL_HF_CACHE=$HF_HOME"
pkill -f "uvicorn app[.]main" 2>/dev/null || true
sleep 3
cd ../backend
FUTUREKL_HF_CACHE=$HF_HOME nohup ./run.sh > /tmp/fk_backend.log 2>&1 & disown
cd ..

for i in $(seq 1 60); do
    if curl -s -o /dev/null --max-time 3 http://127.0.0.1:8001/docs; then
        echo "[recover] backend up after ${i}s"; break
    fi
    sleep 1
done

cd proposal_eval
for tag in G3_pbw_Hermes A3_sanity_git A3_sanity_hermes B3_pb_Hermes \
           C3_mismatch_qwen C3_mismatch_hermes E3_insights \
           D3_stability D3_crossmodel; do
    echo "[recover] $(date -Is) --only $tag"
    ../backend/.venv/bin/python driver3.py --only "$tag" || echo "[recover] FAILED $tag"
done

echo "[recover] $(date -Is) aggregating"
../backend/.venv/bin/python aggregate3.py
echo "[recover] $(date -Is) DONE"
