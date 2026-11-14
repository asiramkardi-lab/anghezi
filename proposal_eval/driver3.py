#!/usr/bin/env python3
"""Fresh full evaluation battery v3 for the PhD proposal (all computations from scratch).

Two tiers, strictly serialized on GPU0 through the backend job queue + proven
subprocess scripts:

  TIER WIDE  (suite: data/test_set_wide.jsonl, 396 items = 36 real/dataset x5
              published datasets + 216 synthetic NIAH/KV; full categories)
    F jobs : sanity-suite PER CATEGORY (real: n=36, cap 1024, m=32 |
             synth: n=72, cap 384, m=24), seed=7, models: gemma-3-4b-pt, Qwen2.5-3B
    G jobs : 25-method paper-bench widened (n=48; Hermes n=36), seed=7, 3 models

  TIER DEEP  (suite: data/test_set.jsonl, deep-90; full-length handled by the
              original paper scripts)
    A jobs : sanity-suite 38 items (cap 1024, m=64 | Hermes 768/48), seed=42, 4 models
    B jobs : paper-bench n=12/8, seed=11, 3 models
    C jobs : intervention mismatch remove-vs-evict (openbookqa test row 7), 2 models
    D jobs : multi_y_stability + cross_model_check (original scripts, cap 9500,
             max-units 64, n=6, batch 2 / 12000 tok)
    E jobs : flow-compare (planted needle) + insights

NOTE on units: the backend oracle is canonical ONE-UNIT-PER-TOKEN (make_units ignores
max_units by design); long prompts are therefore timeboxed via max_tokens caps, and
the full-length (9500-token) regime is covered by the original D-lane scripts.

Logs: proposal_eval/logs/master.log (+ logs/api/{tag}.json, logs/{tag}.log,
logs/manifest3.json). Run: python3 driver3.py [--only PATTERN]
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime

from driver import log, run_api_job, run_subprocess, LOGS, GPT, GIT, QWEN, HERMES
from wave2 import CATS, use_wide_suite, restore_suite

REAL = [c for c in CATS if not c.startswith("synth")]


def main() -> None:
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None

    def sel(tag: str) -> bool:
        return only is None or only in tag

    manifest = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "gpu": "0 (shared; foreign ~5GB); single serialized queue via backend :8001",
        "tier_wide": {"suite": "data/test_set_wide.jsonl (396)",
                      "F": {"endpoint": "/api/verify/sanity-suite", "seed": 7,
                            "real": {"n": 36, "cap": 1024, "m": 32},
                            "synth": {"n": 72, "cap": 384, "m": 24},
                            "models": [GPT, QWEN]},
                      "G": {"endpoint": "/api/paper-bench/run", "seed": 7, "m": 24,
                            "cap": 384, "n": {GPT: 48, QWEN: 48, HERMES: 36}}},
        "tier_deep": {"suite": "data/test_set.jsonl (deep-90)",
                      "A": {"endpoint": "/api/verify/sanity-suite", "seed": 42,
                            "n": 38, "cap": 1024, "m": 64, "hermes": {"cap": 768, "m": 48}},
                      "B": {"endpoint": "/api/paper-bench/run", "seed": 11, "m": 24,
                            "cap": 384, "n": {GPT: 12, QWEN: 8, HERMES: 8}},
                      "C": {"endpoint": "/api/oracle/run", "scheme": "both",
                            "openbookqa_test_row": 7, "models": [QWEN, HERMES]},
                      "D": {"stability": {"model": GIT, "n": 6, "cap": 9500},
                            "cross": {"pair": [GPT, GIT], "n": 6, "cap": 9500}},
                      "E": {"flow_needle": "Canberra x12", "insights_row": 7}},
        "units_note": "canonical per-token units everywhere (make_units); "
                      "D-lane uses original chunked scripts at --max-units 64",
    }
    (LOGS / "manifest3.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    t0 = time.time()
    log("=== BATTERY3 START (fresh full run, two tiers) ===")

    # ------------------------------------------------------------- TIER WIDE
    use_wide_suite()
    try:
        for model, short in ((GPT, "gpt"), (QWEN, "qwen")):
            for cat in CATS:
                tag = f"F3_{short}_{cat}"
                if not sel(tag):
                    continue
                synth = cat.startswith("synth")
                run_api_job("verify_sanity_suite", "/api/verify/sanity-suite",
                            {"model_id": model, "category": cat,
                             "n_items": 72 if synth else 36, "seed": 7,
                             "m": 24 if synth else 32,
                             "max_tokens": 384 if synth else 1024,
                             "fraction": 0.2}, tag)
        for model, n in ((GPT, 48), (QWEN, 48), (HERMES, 36)):
            tag = f"G3_pbw_{model.split('/')[-1]}"
            if not sel(tag) and not sel("G3_pbw"):
                continue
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
        if not sel(tag):
            continue
        run_api_job("verify_sanity_suite", "/api/verify/sanity-suite",
                    {"model_id": model, "m": m, "max_tokens": cap, "n_items": 38,
                     "seed": 42, "fraction": 0.2}, tag)

    for tag, model, n in (("B3_pb_gpt", GPT, 12), ("B3_pb_qwen", QWEN, 8),
                          ("B3_pb_hermes", HERMES, 8)):
        if not sel(tag):
            continue
        run_api_job("paper_bench", "/api/paper-bench/run",
                    {"model_id": model, "n_items": n, "m": 24, "max_tokens": 384,
                     "seed": 11}, tag)

    for tag, model in (("C3_mismatch_qwen", QWEN), ("C3_mismatch_hermes", HERMES)):
        if not sel(tag):
            continue
        run_api_job("oracle_both", "/api/oracle/run",
                    {"model_id": model, "dataset": "allenai/openbookqa",
                     "split": "test", "row_idx": 7, "scheme": "both", "m": 24,
                     "max_units": 64, "custom_prompt": ""}, tag)

    if sel("D3_stability"):
        run_subprocess(["/home/arahnema/sources/dr/old/idea6_benchmark_suite/.venv/bin/python",
                        "2-verification/multi_y_stability.py",
                        "--suite", "/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify/suite.jsonl",
                        "--model", GIT, "--out", "raw/stability_it_full",
                        "--num-samples", "6", "--max-units", "64",
                        "--max-prompt-tokens", "9500", "--batch", "2",
                        "--batch-tokens", "12000"], "D3_stability")
    if sel("D3_crossmodel"):
        run_subprocess(["/home/arahnema/sources/dr/old/idea6_benchmark_suite/.venv/bin/python",
                        "2-verification/cross_model_check.py",
                        "--suite", "/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify/suite.jsonl",
                        "--out", "raw/cross_model_full", "--num-samples", "6",
                        "--max-units", "64", "--max-prompt-tokens", "9500",
                        "--batch", "2", "--batch-tokens", "12000"], "D3_crossmodel")

    if sel("E3_flow"):
        run_api_job("flow_compare", "/api/flow/compare",
                    {"model_id": GPT,
                     "custom_prompt": ("The capital of Australia is Canberra. " * 12 +
                                       "Question: What is the capital of Australia? "
                                       "Answer with one word."),
                     "m": 24, "frac": 0.2}, "E3_flow")
    if sel("E3_insights"):
        run_api_job("insights", "/api/insights/run",
                    {"model_id": GPT, "dataset": "allenai/openbookqa",
                     "split": "test", "row_idx": 7, "m": 24, "frac": 0.2}, "E3_insights")

    log(f"=== BATTERY3 COMPLETE in {int((time.time() - t0) / 60)} min ===")


if __name__ == "__main__":
    main()
