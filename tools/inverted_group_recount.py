#!/usr/bin/env python3
"""بشمارشِ گروه «وارونه» (ρ ≤ −0.5 و Recall@K < 0.04) با اجرایِ بازآراشده.

دورِ هشتمِ بازبین (۲۶ نوامبر) پرسید شمارِ گروه با کدِ رفع‌شده عوض می‌شود یا نه.
منابع: results/experiments_matrixrefresh/matrix/raw/matrix__*.json (خامِ همان اجرا؛
ردیف‌هایِ methods شاملِ spearman و recall_at_kِ تجمیعی‌اند).
خروجی: results/inverted_group_recount.json
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = {"duet", "specattn", "kvzip", "duo_attention", "h2o", "rdkv", "kivi", "fastgen"}
RHO_MAX, RECALL_MAX = -0.5, 0.04


def main() -> None:
    src = os.environ.get("FUTUREKL_MRAW") or "results/experiments_matrixrefresh/matrix/raw/"
    out = {"source": src,
           "note": "inverted = rho <= -0.5 AND recall_at_k < 0.04 (criterion of 6.3); "
                   "seed-11 refreshed matrix, short split, cap 384",
           "models": {}}
    for f in sorted(glob.glob(str(ROOT / src / "matrix__*.json"))):
        r = json.load(open(f))
        mk = r["model_id"].split("/")[-1]
        inv, focus = [], {}
        for m in r["methods"]:
            rho, rec = m["spearman"], m["recall_at_k"]
            if m["method"] in ("fastgen", "duet", "h2o", "mmr_greedy"):
                focus[m["method"]] = {"rho": None if rho is None else round(rho, 4),
                                      "recall_at_k": None if rec is None else round(rec, 4)}
            if rho is not None and rec is not None and rho <= RHO_MAX and rec < RECALL_MAX:
                inv.append(m["method"])
        out["models"][mk] = {
            "n_valid_items": r["n_items_ok"],
            "inverted": sorted(inv),
            "n_inverted": len(inv),
            "n_published": len([m for m in inv if m in PUBLISHED]),
            "n_in_house": sorted(m for m in inv if m not in PUBLISHED),
            "focus": focus,
        }
    dst = Path(os.environ.get("FUTUREKL_RECOUNT_OUT") or ROOT / "results/inverted_group_recount.json")
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"wrote {dst}")
    for mk, v in out["models"].items():
        print(mk, v["n_inverted"], v["inverted"])


if __name__ == "__main__":
    main()
