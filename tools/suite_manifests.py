#!/usr/bin/env python3
"""منیفستِ سوئیت‌ها (نسخهٔ 4.3، پیوست الف بندهای ۴۰ و ۴۴).

سه پرسشِ عددی که در متنِ رساله آمده و باید از فایلِ خام قابلِ بازخوانی باشد:
  ۱) سوئیتِ v2 چند آیتم دارد و سوزن‌هایش واقعاً داخلِ پنجرهٔ برشِ چپ‌اند؟
  ۲) سوئیتِ آزمونِ دقتِ وظیفه (task_suite) چند آیتم دارد و پاسخِ طلاییِ چندتا
     از آیتم‌هایِ بازنشانی‌شده داخلِ پنجرهٔ ۳۸۴توکنی می‌ماند؟
  ۳) اجرایِ نخستِ آزمونِ دقت (روی سوئیتِ کثیف) چند پرسش داشت و در چندتا پاسخِ
     طلایی اصلاً داخلِ پنجره بوده؟ (این عدد، بی‌معنی‌بودنِ آن اجرا را نشان می‌دهد.)

خروجی: results/suite_manifests.json — همه‌چیز از خامِ همان فایل‌ها، با توکنایزرِ رسمی.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "suite_manifests.json"
CAP_MATRIX, CAP_X3 = 384, 1024
TASK_CATS = ("synth_niah", "synth_kv", "qa_multidoc")

cache = Path.home() / ".cache" / "hf-local"
if cache.exists():
    os.environ.setdefault("HF_HOME", str(cache))
from transformers import AutoTokenizer  # noqa: E402

TOK = AutoTokenizer.from_pretrained("google/gemma-3-4b-pt")


def items(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def text_of(it: dict) -> str:
    return it["messages"][-1]["content"]


def needle_in_window(it: dict, cap: int) -> bool | None:
    """آیا توکن‌هایِ پاسخِ طلایی (سوزن/مقدارِ کلید) در انتهایِ cap-توکنی می‌مانند؟"""
    ids = TOK(text_of(it), add_special_tokens=False).input_ids
    win = TOK.decode(ids[-cap:], skip_special_tokens=False)
    ev = (it.get("evidence") or [])
    gold = str(it.get("gold", ""))
    if it["category"] in ("synth_niah", "synth_kv") and ev:
        return ev[0].strip().rstrip(".") in win
    if gold:
        return gold in win
    return None


def manifest(p: Path, cap: int, cats: tuple | None = None) -> dict:
    its = items(p)
    sub = [it for it in its if cats is None or it["category"] in cats]
    by_cat: dict[str, str] = {}
    for cat in sorted({it["category"] for it in sub}):
        chk = [needle_in_window(it, cap) for it in sub if it["category"] == cat and it.get("evidence")]
        if chk:
            by_cat[cat] = f"{sum(1 for ok in chk if ok)}/{len(chk)}"
    return {"file": p.name, "n_items": len(its),
            "by_category": dict(sorted(Counter(it["category"] for it in its).items())),
            "cap_checked": cap,
            "gold_or_needle_in_window_by_category": by_cat or None}


def main() -> int:
    task = items(ROOT / "data" / "task_suite.jsonl")
    relocated = [it for it in task if "task_suite" in (it.get("meta") or {})]
    tails = [it["meta"]["task_suite"]["needle_tail_tokens"] for it in relocated]
    inside = sum(1 for it in relocated if needle_in_window(it, CAP_MATRIX))
    old_probed_dir = ROOT / "results" / "experiments_taskacc" / "raw"
    old_idx = sorted(int(f.stem) for f in old_probed_dir.glob("*.json"))
    old_its = {it["idx"]: it for it in items(ROOT / "data" / "test_set.jsonl")}
    old_inside = sum(1 for i in old_idx if needle_in_window(old_its[i], CAP_MATRIX))

    out = {
        "official_suite": manifest(ROOT / "data" / "test_set.jsonl", CAP_X3),
        "suite_v2": manifest(ROOT / "data" / "test_set_v2.jsonl", CAP_X3),
        "task_suite": {**manifest(ROOT / "data" / "task_suite.jsonl", CAP_MATRIX, TASK_CATS),
                       "needle_categories": list(TASK_CATS),
                       "relocated": len(relocated),
                       "needle_tail_tokens_min": min(tails) if tails else None,
                       "needle_tail_tokens_max": max(tails) if tails else None,
                       "gold_in_384_window_after_relocation": f"{inside}/{len(relocated)}"},
        "first_taskacc_run_superseded": {
            "suite": "data/test_set.jsonl", "n_prompts": len(old_idx),
            "gold_in_384_window": f"{old_inside}/{len(old_idx)}",
            "reason": "سوزن/مقدارِ کلید با برشِ چپِ ۳۸۴ از پنجره بیرون می‌رفت؛ اضافه بر آن مدلِ پایه بدونِ cue سؤال را تکرار می‌کرد"},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
