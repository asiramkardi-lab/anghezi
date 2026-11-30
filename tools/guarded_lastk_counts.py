#!/usr/bin/env python3
"""گامِ یازدهم: شمارشِ ادعاهایِ «last_k از N روش منتشرشده بهتر است» روی ماتریسِ محافظت‌شده.

ورودی: results/experiments_guarded_20261129/matrix (کدِ رفع‌شدۀ f043b4a)
خروجی: results/guarded_lastk_counts_g.json (مسیر با FUTUREKL_LASTK_OUT قابلِ تغییر)

منطقِ شمارش همان منطقِ بند 6.2/6.4 است: مقایسۀ last_k با بیست روشِ منتشرشده؛
در جاکارد «بهتر» = بزرگ‌تر، در ΔNLL «بهتر» = کوچک‌تر. سه پایگاه گزارش می‌شود:
گemma (اجرایِ رسمی) و دو مدلِ دیگر برای افشایِ پایداری.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "experiments_guarded_20261129" / "matrix" / "result.json"
OUT = Path(os.environ.get("FUTUREKL_LASTK_OUT", str(ROOT / "results" / "guarded_lastk_counts_g.json")))

PUBLISHED = [
    "streaming_llm", "h2o", "snapkv", "fastgen", "quest", "pyramidkv", "adakv",
    "sparq", "duo_attention", "kivi", "kvquant", "palu", "kvzip", "duet",
    "rdkv", "rocketkv", "specattn", "foresightkv", "kvpop", "lukv",
]

result = json.loads(SRC.read_text(encoding="utf-8"))["result"]
out = {"source": str(SRC.relative_to(ROOT)), "guard": "f043b4a", "models": {}}
for model_id, pm in result["per_model"].items():
    ms = pm["methods"]
    if "last_k" not in ms:
        continue
    jac_ref = ms["last_k"]["jaccard"]["mean"]
    dnll_ref = ms["last_k"]["delta_nll"]["mean"]
    jac_better, dnll_better, missing = [], [], []
    for name in PUBLISHED:
        if name not in ms:
            missing.append(name)
            continue
        if ms[name]["jaccard"]["mean"] > jac_ref:
            jac_better.append(name)
        if ms[name]["delta_nll"]["mean"] < dnll_ref:
            dnll_better.append(name)
    out["models"][model_id] = {
        "n_items": pm["n_items"],
        "last_k": {"jaccard": round(jac_ref, 4), "delta_nll": round(dnll_ref, 4)},
        "published_better_than_last_k": {"jaccard": sorted(jac_better), "delta_nll": sorted(dnll_better)},
        "last_k_beats_published": {
            "jaccard": len(PUBLISHED) - len(jac_better) - len(missing),
            "delta_nll": len(PUBLISHED) - len(dnll_better) - len(missing),
        },
        "missing_methods": missing,
    }
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
