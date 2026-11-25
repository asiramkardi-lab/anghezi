#!/usr/bin/env python
"""Summarise the reviewer-item-1 GPU queue (second model / longer horizon).

Reads results/experiments_reviewer1/<job>/{x2|surrogate}/result.json, averages the
per-prompt X2 columns, and writes results/reviewer1_summary.json next to the
official gemma m24 baseline (r2_pos 0.891 / content 0.109 from the full run).
Idempotent: jobs that are missing or failed are reported with status only.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "experiments_reviewer1"
OUT = ROOT / "results" / "reviewer1_summary.json"

JOBS = ["x2_qwen_m32", "x2_gemma_m100", "x2_qwen_m100", "sur_qwen_m64"]
X2_KEYS = ["rho_imp_pos", "r2_pos", "r2_swap", "r2_both", "content_share",
           "rho_imp_swap", "partial_imp_swap_given_pos", "partial_imp_pos_given_swap",
           "rho_h2o_imp", "partial_h2o_imp_given_pos"]
# official baseline (experiments_full_20261120, gemma-3-4b-pt, m=24)
BASELINE = {"job": "official_gemma_m24", "model": "google/gemma-3-4b-pt", "m": 24,
            "r2_pos": 0.891, "content_share": 0.109, "note": "from thesis section 6/7 tables"}


def mean_col(rows: list[dict], key: str):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return round(statistics.mean(vals), 4) if vals else None


def read_step(job_dir: Path) -> dict | None:
    for step in ("x2", "surrogate"):
        f = job_dir / step / "result.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        out = {"job": job_dir.name, "step": step, "status": d.get("status")}
        if d.get("status") not in ("ok", "partial"):
            out["error"] = str(d.get("error"))[:200]
            return out
        r = d.get("result", {})
        rows = r.get("rows") or []
        out["n_prompts"] = r.get("n_prompts", len(rows))
        if d.get("status") == "partial":
            out["partial_note"] = (f"{r.get('n_errors')} خطای ثبت‌شده روی {r.get('n_expected_prompts')} پرسشِ انتظاری "
                                   "(همه پرسش‌های qa_short با ورودی زیر ۳۲ توکن)")
        if step == "x2":
            out.update({k: mean_col(rows, k) for k in X2_KEYS})
            out["verdict"] = r.get("verdict")
            out["gate2"] = r.get("gate2_recommendation")
        else:  # surrogate: verdict dict + model metrics live at top level
            for k in ("verdict", "best_rho", "linear_rho", "test_split_rho", "n_features"):
                if k in r:
                    v = r[k]
                    out[k] = round(v, 4) if isinstance(v, float) else v
            vd = r.get("verdict")
            if isinstance(vd, dict):
                out["verdict"] = vd
        return out
    return None


def main() -> int:
    jobs = [BASELINE]
    for name in JOBS:
        row = read_step(BASE / name)
        if row is None:
            row = {"job": name, "status": "pending"}
        jobs.append(row)
    OUT.write_text(json.dumps({"jobs": jobs}, ensure_ascii=False, indent=2), encoding="utf-8")
    for j in jobs:
        print(json.dumps(j, ensure_ascii=False))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
