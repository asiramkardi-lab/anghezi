"""Prefetch the artifacts blocked by the cephfs outage into a local HF cache.

Usage: HF_HOME=/home/arahnema/.cache/hf-local backend/.venv/bin/python prefetch_local_cache.py
Reads the HF token from the .env path given as argv[1] (optional).
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

if len(sys.argv) > 1:
    load_dotenv(sys.argv[1])
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")

PATTERNS = [
    "*.json", "*.txt", "*.model", "*.safetensors", "*.jinja",
    "tokenizer*", "special*", "merges*", "vocab*", "*.py",
]
REPOS = [
    "google/gemma-3-4b-it",
    "NousResearch/Hermes-3-Llama-3.1-8B",
    "google/gemma-3-4b-pt",
    "Qwen/Qwen2.5-3B-Instruct",
]

import time  # noqa: E402

# The HF CDN rate-limits (HTTP 429) when too many parallel requests arrive,
# so each repo is retried sequentially with a cooldown between rounds.
for attempt in range(1, 6):
    pending = []
    for repo in REPOS:
        try:
            path = snapshot_download(repo, token=token, allow_patterns=PATTERNS,
                                     max_workers=2)
            print("OK", repo, path, flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL[{attempt}]", repo, type(exc).__name__, str(exc)[:200],
                  flush=True)
            pending.append(repo)
    if not pending:
        break
    REPOS = pending
    time.sleep(90)

from datasets import load_dataset  # noqa: E402

ds = load_dataset("allenai/openbookqa", "main", split="test")
print("OK openbookqa", len(ds), flush=True)

cache = Path(os.environ.get("HF_HOME", "")) / "hub"
print("cache:", cache, flush=True)
