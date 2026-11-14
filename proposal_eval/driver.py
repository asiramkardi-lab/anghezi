#!/usr/bin/env python3
"""Proposal-evaluation driver: runs the COMPLETE Future-KL (Idea-6) experiment battery
from scratch on GPU0, with full detailed logging.

Two lanes, strictly serialized (single GPU):
  * subprocess lane : proven full-length verification scripts in
    old/newSunnet/newSunnet_verify/2-verification (multi_y_stability, cross_model_check)
  * API lane        : futurekl backend job queue on :8001 (sanity-suite, paper-bench,
    oracle scheme=both, flow-compare, insights)

Every job is logged to proposal_eval/logs/master.log with timestamps and to a per-job
JSON copy under proposal_eval/logs/api/. The run manifest (all parameters) is written
up-front to proposal_eval/logs/manifest.json so the whole battery is reproducible.

Usage: python3 driver.py [--only PATTERN]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = Path("/home/arahnema/sources/dr/futurekl/proposal_eval")
LOGS = BASE / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
API = "http://127.0.0.1:8001"
VENV_PY = "/home/arahnema/sources/dr/futurekl/backend/.venv/bin/python"
OLD_PY = "/home/arahnema/sources/dr/old/idea6_benchmark_suite/.venv/bin/python"
OLD_VERIFY = "/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify"

MASTER = LOGS / "master.log"


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(MASTER, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def api(method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        API + path, data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def wait_job(job_id: str, tag: str, poll: int = 30) -> dict:
    t0 = time.time()
    misses = 0
    while True:
        time.sleep(poll)
        try:
            job = api("GET", f"/api/jobs/{job_id}")
            misses = 0
        except Exception as exc:  # noqa: BLE001 — backend busy loading a big model
            misses += 1
            log(f"API poll {tag} failed ({exc.__class__.__name__}), miss {misses}/20")
            if misses >= 20:
                raise
            continue
        st = job.get("status")
        el = int(time.time() - t0)
        if st in ("done", "error", "failed"):
            (LOGS / "api").mkdir(exist_ok=True)
            (LOGS / "api" / f"{tag}.json").write_text(
                json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
            log(f"API job {tag} [{job_id}] -> {st} in {el}s")
            if st != "done":
                log(f"  error detail: {str(job.get('error'))[:400]}")
            return job
        if el % 300 < poll:
            log(f"API job {tag} [{job_id}] still {st} ({el}s elapsed)")


def run_api_job(kind: str, path: str, params: dict, tag: str) -> dict | None:
    log(f"SUBMIT {kind} tag={tag} params={json.dumps(params, ensure_ascii=False)}")
    try:
        r = api("POST", path, params)
    except Exception as exc:  # noqa: BLE001
        log(f"SUBMIT FAILED {tag}: {exc}")
        return None
    job = wait_job(r["job_id"], tag)
    api("POST", "/api/models/unload", {})   # free VRAM between jobs
    time.sleep(10)
    return job if job.get("status") == "done" else None


def run_subprocess(cmd: list[str], tag: str, env: dict | None = None) -> bool:
    envf = dict(os.environ)
    envf["CUDA_VISIBLE_DEVICES"] = "0"
    envf["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # Respect a caller-provided cache (e.g. local fallback during the 2026-11
    # NFS outage); default keeps the historical shared-cache behaviour.
    envf.setdefault("HF_HOME", "/home/arahnema/.cache/huggingface")
    envf.setdefault("HF_HUB_CACHE", envf["HF_HOME"] + "/hub")
    if env:
        envf.update(env)
    logfile = LOGS / f"{tag}.log"
    log(f"SUBPROC {tag}: {' '.join(cmd)}  (log: {logfile.name})")
    t0 = time.time()
    with open(logfile, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             cwd=OLD_VERIFY, env=envf)
    log(f"SUBPROC {tag} -> rc={rc} in {int(time.time() - t0)}s")
    return rc == 0


# --------------------------------------------------------------------------- battery
SUITE = "/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify/suite.jsonl"
OUT = "/home/arahnema/sources/dr/futurekl/proposal_eval/raw"
GPT = "google/gemma-3-4b-pt"
GIT = "google/gemma-3-4b-it"
QWEN = "Qwen/Qwen2.5-3B-Instruct"
HERMES = "NousResearch/Hermes-3-Llama-3.1-8B"

SANITY = [  # (tag, model, m, cap_tokens, n_items)
    ("A1_sanity_gemma_pt",    GPT,    100, 4000, 38),
    ("A2_sanity_gemma_it",    GIT,    100, 4000, 38),
    ("A3_sanity_qwen",        QWEN,   100, 4000, 38),
    ("A4_sanity_hermes",      HERMES,  64, 2500, 38),
]
PAPER = [  # (tag, model, n_items)
    ("B1_paperbench_gemma_pt", GPT, 12),
    ("B2_paperbench_qwen",     QWEN, 8),
    ("B3_paperbench_hermes",   HERMES, 8),
]

MANIFEST = {
    "started": datetime.now().isoformat(timespec="seconds"),
    "gpu": "0 (shared; foreign ~5GB)",
    "seed_policy": "fixed seeds everywhere; suite sampling seed=42 for sanity, seed=11 for paper-bench (pre-registered)",
    "sanity": {"endpoint": "/api/verify/sanity-suite", "n_items": 38, "seed": 42,
               "fraction": 0.2, "sink": 4, "oracle": "canonical remove (live)"},
    "paper_bench": {"endpoint": "/api/paper-bench/run", "m": 24, "max_tokens": 384,
                    "seed": 11, "note": "25 official methods vs canonical oracle"},
    "mismatch": {"endpoint": "/api/oracle/run", "scheme": "both", "max_tokens": 512},
    "stability": {"script": "multi_y_stability.py", "model": GIT, "n": 6,
                  "cap": 9500, "batch": 2, "batch_tokens": 12000},
    "cross_model": {"script": "cross_model_check.py", "pair": [GPT, GIT], "n": 6,
                    "cap": 9500},
    "flow_compare": {"endpoint": "/api/flow/compare", "model": GPT},
}


def main() -> None:
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    (LOGS / "manifest.json").write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    Path(OUT).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("=== PROPOSAL EVALUATION BATTERY START ===")

    def sel(tag: str) -> bool:
        return only is None or only in tag

    # --- lane 1: sanity suites (live canonical oracle, group-removal probes) ----------
    for tag, model, m, cap, n in SANITY:
        if not sel(tag):
            continue
        run_api_job("verify_sanity_suite", "/api/verify/sanity-suite",
                    {"model_id": model, "m": m, "max_tokens": cap, "n_items": n,
                     "seed": 42, "fraction": 0.2}, tag)

    # --- lane 2: 25-method paper bench vs canonical oracle -----------------------------
    for tag, model, n in PAPER:
        if not sel(tag):
            continue
        run_api_job("paper_bench", "/api/paper-bench/run",
                    {"model_id": model, "n_items": n, "m": 24, "max_tokens": 384,
                     "seed": 11}, tag)

    # --- lane 3: intervention-mismatch (oracle scheme=both: remove vs evict) -----------
    for tag, model in (("C1_mismatch_qwen", QWEN), ("C2_mismatch_hermes", HERMES)):
        if not sel(tag):
            continue
        run_api_job("oracle_both", "/api/oracle/run",
                    {"model_id": model, "dataset": "allenai/openbookqa",
                     "split": "test", "row_idx": 7, "scheme": "both", "m": 24,
                     "max_units": 64, "custom_prompt": ""}, tag)

    # --- lane 4: Y-stability and cross-model (proven full-length scripts) --------------
    if sel("D1_stability"):
        run_subprocess([OLD_PY, "2-verification/multi_y_stability.py", "--suite", SUITE,
                        "--model", GIT, "--out", f"{OUT}/stability_it_full",
                        "--num-samples", "6", "--max-units", "64",
                        "--max-prompt-tokens", "9500", "--batch", "2",
                        "--batch-tokens", "12000"], "D1_stability")
    if sel("D2_crossmodel"):
        run_subprocess([OLD_PY, "2-verification/cross_model_check.py", "--suite", SUITE,
                        "--out", f"{OUT}/cross_model_full", "--num-samples", "6",
                        "--max-units", "64", "--max-prompt-tokens", "9500",
                        "--batch", "2", "--batch-tokens", "12000"], "D2_crossmodel")

    # --- lane 5: flow-compare (recency vs primacy, 21 methods) + insights --------------
    if sel("E1_flowcompare"):
        run_api_job("flow_compare", "/api/flow/compare",
                    {"model_id": GPT,
                     "custom_prompt": ("The capital of Australia is Canberra. " * 12 +
                                       "Question: What is the capital of Australia? "
                                       "Answer with one word."),
                     "m": 24, "frac": 0.2}, "E1_flowcompare")
    if sel("E2_insights"):
        run_api_job("insights", "/api/insights/run",
                    {"model_id": GPT, "dataset": "allenai/openbookqa",
                     "split": "test", "row_idx": 7, "m": 24, "frac": 0.2}, "E2_insights")

    log(f"=== BATTERY COMPLETE in {int((time.time() - t0) / 60)} min ===")


if __name__ == "__main__":
    main()
