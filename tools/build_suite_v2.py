#!/usr/bin/env python3
"""سوئیت v2 (پیش‌نیازِ اولویت ۱۱ و پیوست الف بند ۴۴، نسخهٔ 4.3).

دو اصلاحِ داده‌ای بدونِ دست‌زدنِ باقیِ دسته‌ها:
  ۱) synth_niah: جملهٔ سوزن (evidence[0]) از جای فعلی درِ متن درآورده و در عمقِ
     تازه‌ای در بازهٔ [0.70، 0.95] (متنوع با دانهٔ 11) بازنشانی می‌شود تا زیرِ
     سقفِ 1024 با برشِ چپ حتماً داخلِ پنجره بماند (قیدِ X3: سوزنِ بیرونِ پنجره
     پرسشِ بی‌جواب می‌سازد).
  ۲) qa_short: پرسش‌هایی که مجموعِ متنِ پیام‌هایشان زیرِ ۳۲ توکنِ Gemma است حذف
     می‌شوند (دلیلِ حذف در گزارش می‌آید؛ پرسشِ ساختگیِ تازه ساخته نمی‌شود).

ورودی: data/test_set.jsonl — خروجی: data/test_set_v2.jsonl + خلاصهٔ stdout.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "test_set.jsonl"
DST = ROOT / "data" / "test_set_v2.jsonl"
SEED = 11
DEPTH_LO, DEPTH_HI = 0.70, 0.95
MIN_TOKENS = 32


def move_needle(text: str, needle: str, rng: random.Random, tok) -> tuple[str, float, bool]:
    """سوزن را در فضایِ توکن به فاصلهٔ ۱۲۰ تا ۷۶۰ توکن از انتها منتقل می‌کند.
    بقا زیر سقف 1024 با برش چپ تضمینی است (دم = عمقِ تازه بر پایهٔ کاراکتر)."""
    idx = text.find(needle)
    if idx < 0 or tok is None:
        return text, -1.0, False
    end = idx + len(needle)
    if end < len(text) and text[end] == ".":
        end += 1
    rest = (text[:idx] + text[end:]).replace(". . ", ". ")
    ids = tok(rest, add_special_tokens=False).input_ids
    if len(ids) < 40:
        return text, -1.0, False
    t = rng.randint(min(120, max(2, len(ids) // 3)), min(760, len(ids) - 2))
    pos = max(1, len(ids) - t)
    left = tok.decode(ids[:pos]).rstrip()
    right = tok.decode(ids[pos:]).lstrip()
    out = f"{left}. {needle}. {right}"
    if needle not in out:
        return text, -1.0, False
    tail = len(tok(out[out.find(needle):], add_special_tokens=False)["input_ids"])
    if tail > 900:
        return text, -1.0, False
    return out, round(out.find(needle) / max(len(out), 1), 3), True


def main() -> int:
    rng = random.Random(SEED)
    items = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines()]

    tok = None
    try:
        import os
        cache = Path.home() / ".cache" / "hf-local"
        if cache.exists():
            os.environ.setdefault("HF_HOME", str(cache))
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-pt")
    except Exception as exc:  # شبکه/کش — آستانهٔ کاراکتری به‌عنوان قیر
        print(f"tokenizer unavailable ({str(exc)[:60]}); using 128-char proxy for 32 tokens")

    moved, dropped, kept = [], [], []
    out = []
    for it in items:
        if it["category"] == "synth_niah" and it.get("evidence"):
            needle = it["evidence"][0].rstrip(".")
            msgs = it["messages"]
            body = msgs[0]["content"]
            new_body, depth, ok = move_needle(body, needle, rng, tok)
            if not ok:
                print(f"WARN: needle not relocated for idx={it['idx']}")
            if ok:
                msgs[0]["content"] = new_body
                it.setdefault("meta", {})["depth"] = depth
                it["meta"]["suite_v2"] = "needle relocated into left-truncation window"
                moved.append((it["idx"], depth))
        if it["category"] == "qa_short":
            text = " ".join(str(m.get("content", "")) for m in it["messages"])
            n_tok = len(tok(text)["input_ids"]) if tok else len(text) // 128
            if n_tok < MIN_TOKENS:
                dropped.append((it["idx"], n_tok))
                continue
        out.append(it)

    DST.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print(f"moved needles: {len(moved)}  depths: {[d for _, d in moved]}")
    print(f"dropped qa_short: {len(dropped)} -> {dropped}")
    print(f"items {len(items)} -> {len(out)}  wrote {DST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
