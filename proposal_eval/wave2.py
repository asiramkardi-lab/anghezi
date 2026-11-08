#!/usr/bin/env python3
"""Wave-2 (wide tier) of the proposal-evaluation battery.

Wave-1 evaluated a deep tier: 38 full-length items (cap 4000, m=100) per model.
Wave-2 evaluates the WIDE suite (data/test_set_wide.jsonl, 396 items: 36 real items
from EACH of five published datasets + 216 synthetic NIAH/KV) so that every dataset
contributes a full, citable block of 36 items per model:

  * F-jobs: sanity-suite per category (n = full category: 36 real / 72 synth),
    cap 1024, m=32, seed=7, models: gemma-3-4b-pt + Qwen2.5-3B-Instruct  (7 cats x 2)
  * G-jobs: 25-method paper-bench widened to n=48 (n=36 Hermes), seed=7, cap 384

The backend reads suite items from data/test_set.jsonl at job time, so this driver
temporarily swaps that file with the wide suite and restores it afterwards
(neither the backend nor wave-1 is disturbed: wave-2 starts only after wave-1's
BATTERY COMPLETE marker, via the chained watcher).

Run: python3 wave2.py [--only PATTERN]   (logs reuse driver.log helpers)
"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

from driver import log, run_api_job, LOGS, GPT, QWEN, HERMES

DATA = Path("/home/arahnema/sources/dr/futurekl/data")
DEEP = DATA / "test_set.jsonl"
WIDE = DATA / "test_set_wide.jsonl"
BACKUP = DATA / "test_set_deep90.backup.jsonl"

CATS = ["qa_short", "math_cot", "mcq", "qa_multidoc", "multi_turn", "synth_niah", "synth_kv"]
MODELS = [(GPT, "gpt"), (QWEN, "qwen")]


def use_wide_suite() -> None:
    if not BACKUP.exists():
        shutil.copy2(DEEP, BACKUP)
    shutil.copy2(WIDE, DEEP)
    log(f"WAVE2 suite swap: wide({sum(1 for _ in open(WIDE))} items) -> {DEEP.name} (backup: {BACKUP.name})")


def restore_suite() -> None:
    if BACKUP.exists():
        shutil.copy2(BACKUP, DEEP)
        log(f"WAVE2 suite restored from {BACKUP.name}")


def main() -> None:
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None

    def sel(tag: str) -> bool:
        return only is None or only in tag

    manifest = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "suite": str(WIDE) + " (396 items: 5 real datasets x36 + 216 synth)",
        "sanity_wide": {"endpoint": "/api/verify/sanity-suite", "seed": 7, "m": 32,
                        "max_tokens": 1024, "fraction": 0.2,
                        "n_per_cat": {"real": 36, "synth": 72},
                        "models": [GPT, QWEN]},
        "paper_bench_wide": {"endpoint": "/api/paper-bench/run", "seed": 7, "m": 24,
                             "max_tokens": 384,
                             "n": {GPT: 48, QWEN: 48, HERMES: 36}},
    }
    (LOGS / "manifest2.json").write_text(
        __import__("json").dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    t0 = __import__("time").time()
    log("=== WAVE2 (WIDE TIER) START ===")
    use_wide_suite()
    try:
        for model, short in MODELS:
            for cat in CATS:
                tag = f"F_{short}_{cat}"
                if not sel(tag):
                    continue
                n = 72 if cat.startswith("synth") else 36
                run_api_job("verify_sanity_suite", "/api/verify/sanity-suite",
                            {"model_id": model, "category": cat, "n_items": n,
                             "seed": 7, "m": 32, "max_tokens": 1024, "fraction": 0.2}, tag)

        for model, n in ((GPT, 48), (QWEN, 48), (HERMES, 36)):
            tag = f"G_paperbench_wide_{model.split('/')[-1]}"
            if not sel("G_paperbench"):
                continue
            run_api_job("paper_bench", "/api/paper-bench/run",
                        {"model_id": model, "n_items": n, "m": 24, "max_tokens": 384,
                         "seed": 7}, tag)
    finally:
        restore_suite()
    log(f"=== WAVE2 COMPLETE in {int((__import__('time').time() - t0) / 60)} min ===")


if __name__ == "__main__":
    main()
