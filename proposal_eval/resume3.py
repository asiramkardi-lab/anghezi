#!/usr/bin/env python3
"""Resume of battery v3 after the 21:46 crash (kv_bridge proxy fix applied).

Already done and kept (logs/api/*.json): 14 F3 wide sanity jobs (gpt+qwen) and
G3_pbw_gemma-3-4b-pt.  This script runs ONLY the remaining work:

  WIDE  : G3_pbw_Qwen (n=48), G3_pbw_Hermes (n=36)   [wide suite]
  DEEP  : A3_sanity x4 models, B3_pb x3, C3_mismatch x2,
          D3_stability, D3_crossmodel, E3_flow, E3_insights  [deep-90 suite]

Same params/manifest as driver3.py; logs append to the same master.log.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

from driver import log, run_api_job, run_subprocess, LOGS, GPT, GIT, QWEN, HERMES
from wave2 import use_wide_suite, restore_suite


def main() -> None:
    t0 = time.time()
    log("=== RESUME3 START (remaining jobs after crash recovery) ===")

    # ------------------------------------------------------------- TIER WIDE
    use_wide_suite()
    try:
        for model, n in ((QWEN, 48), (HERMES, 36)):
            tag = f"G3_pbw_{model.split('/')[-1]}"
            run_api_job("paper_bench", "/api/paper-bench/run",
                        {"model_id": model, "n_items": n, "m": 24, "max_tokens": 384,
                         "seed": 7}, tag)
    finally:
        restore_suite()

    # ------------------------------------------------------------- TIER DEEP
    for tag, model, cap, m in (("A3_sanity_gpt", GPT, 1024, 64),
                               ("A3_sanity_git", GIT, 1024, 64),
                               ("A3_sanity_qwen", QWEN, 1024, 64),
                               ("A3_sanity_hermes", HERMES, 768, 48)):
        run_api_job("verify_sanity_suite", "/api/verify/sanity-suite",
                    {"model_id": model, "m": m, "max_tokens": cap, "n_items": 38,
                     "seed": 42, "fraction": 0.2}, tag)

    for tag, model, n in (("B3_pb_gpt", GPT, 12), ("B3_pb_qwen", QWEN, 8),
                          ("B3_pb_hermes", HERMES, 8)):
        run_api_job("paper_bench", "/api/paper-bench/run",
                    {"model_id": model, "n_items": n, "m": 24, "max_tokens": 384,
                     "seed": 11}, tag)

    for tag, model in (("C3_mismatch_qwen", QWEN), ("C3_mismatch_hermes", HERMES)):
        run_api_job("oracle_both", "/api/oracle/run",
                    {"model_id": model, "dataset": "allenai/openbookqa",
                     "split": "test", "row_idx": 7, "scheme": "both", "m": 24,
                     "max_units": 64, "custom_prompt": ""}, tag)

    run_subprocess(["/home/arahnema/sources/dr/old/idea6_benchmark_suite/.venv/bin/python",
                    "2-verification/multi_y_stability.py",
                    "--suite", "/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify/suite.jsonl",
                    "--model", GIT, "--out", "raw/stability_it_full",
                    "--num-samples", "6", "--max-units", "64",
                    "--max-prompt-tokens", "9500", "--batch", "2",
                    "--batch-tokens", "12000"], "D3_stability")
    run_subprocess(["/home/arahnema/sources/dr/old/idea6_benchmark_suite/.venv/bin/python",
                    "2-verification/cross_model_check.py",
                    "--suite", "/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify/suite.jsonl",
                    "--out", "raw/cross_model_full", "--num-samples", "6",
                    "--max-units", "64", "--max-prompt-tokens", "9500",
                    "--batch", "2", "--batch-tokens", "12000"], "D3_crossmodel")

    run_api_job("flow_compare", "/api/flow/compare",
                {"model_id": GPT,
                 "custom_prompt": ("The capital of Australia is Canberra. " * 12 +
                                   "Question: What is the capital of Australia? "
                                   "Answer with one word."),
                 "m": 24, "frac": 0.2}, "E3_flow")
    run_api_job("insights", "/api/insights/run",
                {"model_id": GPT, "dataset": "allenai/openbookqa",
                 "split": "test", "row_idx": 7, "m": 24, "frac": 0.2}, "E3_insights")

    log(f"=== RESUME3 COMPLETE in {int((time.time() - t0) / 60)} min ===")


if __name__ == "__main__":
    main()
