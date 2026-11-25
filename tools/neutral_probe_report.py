#!/usr/bin/env python3
"""گزارشِ دسته‌ایِ کاوشگرِ خنثی (بند 6.17، بازبین §۲٫۲).

 ورودی: results/neutral_probe.json  →  خروجی: results/neutral_probe_by_category.json
 فقط میانگینِ سه شاخصِ اسپیرمن را به تفکیکِ دستهٔ سوئیت حساب می‌کند؛ داده خام دست‌نخورده.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "neutral_probe.json"
DST = ROOT / "results" / "neutral_probe_by_category.json"

KEYS = ("rho_remove_vs_pos", "rho_neutral_vs_remove", "rho_evict_vs_pos")


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    by: dict[str, list[dict]] = defaultdict(list)
    for p in d["per_prompt"]:
        by[p["category"]].append(p)
    out = {"source": "results/neutral_probe.json", "n_prompts_ok": d["n_prompts_ok"],
           "n_errors": d["n_errors"],
           "categories": {cat: {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in KEYS}
                          | {"n": len(rows)}
                          for cat, rows in sorted(by.items())}}
    DST.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {DST}")
    for cat, row in out["categories"].items():
        print(cat, row)


if __name__ == "__main__":
    main()
