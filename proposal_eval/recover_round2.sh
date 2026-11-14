#!/usr/bin/env bash
# Round 2: jobs missed by round 1 due to --only pattern casing/substring bugs
# (G3 Hermes wide bench, B3 Hermes deep bench) and D3 lanes (subprocess HF_HOME
# was hardcoded to the broken NFS cache; driver.py now honors the caller env).
set -u
cd "$(dirname "$0")"

export HF_HOME=/home/arahnema/.cache/hf-local
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
set -a; source /home/arahnema/sources/ai/ft/data/hf/.env; set +a

for tag in B3_pb_hermes D3_stability D3_crossmodel G3_pbw_Hermes-3-Llama-3.1-8B; do
    echo "[recover2] $(date -Is) --only $tag"
    ../backend/.venv/bin/python driver3.py --only "$tag" || echo "[recover2] FAILED $tag"
done

echo "[recover2] $(date -Is) aggregating"
../backend/.venv/bin/python aggregate3.py
echo "[recover2] $(date -Is) DONE"
