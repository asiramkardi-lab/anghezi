#!/usr/bin/env python3
"""سوئیتِ آزمونِ دقتِ وظیفه (بازبین بند ۴، نسخهٔ 4.3، پیوست الف بند ۴۰).

چرا فایلِ تازه لازم است؟ دو ایرادِ ساختگی در سوئیتِ اصلی، آزمونِ «آیا ΔNLL پاسخِ
درست را می‌سنجد» را بی‌معنی می‌کرد:
  ۱) با برشِ چپِ سقف 384، سوزنِ `synth_niah` و جفتِ کلیدیِ هدف در `synth_kv` از
     پنجره بیرون می‌افتاد؛ حتی `full_kv` هم پاسخ نمی‌داد، پس دقتِ همهٔ روش‌ها صفر
     می‌شد و هیچ همبستگی‌ای قابلِ تعریف نبود (نمایشِ این نکته: آمارِ زیر).
  ۲) آیتم‌های کوتاه (زیرِ سقف) حذف را بی‌اثر می‌کردند.

این ابزار همین دو ایراد را با همان منطقِ `build_suite_v2.py` (انتقالِ سوزن در فضایِ
توکن) رفع می‌کند، اما با عمقِ تازه‌ای که دو شرطِ هم‌زمان را برآورده کند:
  * سوزن داخلِ پنجرهٔ ۳۸۴توکنیِ پس از برشِ چپ بماند (فاصله ۱۵۰ تا ۳۲۰ توکن از انتها)
    تا آزمون روی دادهٔ تمیز سنجیده شود؛
  * سوزن بیرونِ پنجرهٔ «آخرِ متن» بماند (همان پنجره روش‌های last_k/streaming،
    حدودِ ۷۷ توکن از ۳۸۴) تا روش‌هایِ محتوامحور واقعاً لازم باشند.
در نتیجه `full_kv` توانایِ پاسخ دارد، ولی روشِ پنجرهٔ آخر نه.

قوانین: دسته‌هایِ سوزن‌دار (synth_niah، synth_kv، qa_multidoc) بازنشانی می‌شوند؛
آیتم‌هایی که متنشان زیر ۳۸۴ توکن است حذف می‌شوند (حذف در گزارش می‌آید، آیتمِ
ساختگی تازه ساخته نمی‌شود)؛ math_cot و mcq بدونِ تغییر می‌مانند (سوزن ندارند).

ورودی: data/test_set.jsonl — خروجی: data/task_suite.jsonl
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "test_set.jsonl"
DST = ROOT / "data" / "task_suite.jsonl"
SEED = 11
CAP = 384
TAIL_LO, TAIL_HI = 150, 320      # فاصلهٔ سوزن از انتها (توکن)
NEEDLE_CATS = ("synth_niah", "synth_kv", "qa_multidoc")


def relocate(text: str, needle: str, rng: random.Random, tok, sep: str = ". ") -> tuple[str, int, bool]:
    """سوزن را برمی‌دارد و ۱۵۰ تا ۳۲۰ توکن مانده به انتها می‌گذارد.
    بازگشت: (متنِ تازه، فاصلهٔ توکنیِ سوزن از انتها، موفق)."""
    idx = text.find(needle)
    if idx < 0 or tok is None:
        return text, -1, False
    end = idx + len(needle)
    if end < len(text) and text[end] == ".":
        end += 1
    rest = (text[:idx] + text[end:]).replace(". . ", ". ").replace("  ", " ")
    rest = rest.replace(", ,", ",").replace("{,", "{")
    ids = tok(rest, add_special_tokens=False).input_ids
    if len(ids) < TAIL_HI + 40:
        return text, -1, False
    t = rng.randint(TAIL_LO, TAIL_HI)
    pos = max(1, len(ids) - t)
    left, right = tok.decode(ids[:pos]).rstrip(), tok.decode(ids[pos:]).lstrip()
    left, right = left.rstrip(",").rstrip(), right.lstrip(",").lstrip()
    out = f"{left}{sep}{needle}{sep}{right}"
    if needle not in out:
        return text, -1, False
    tail = len(tok(out[out.find(needle):], add_special_tokens=False).input_ids)
    if not TAIL_LO - 20 <= tail <= TAIL_HI + 40:
        return text, -1, False
    return out, tail, True


def main() -> int:
    rng = random.Random(SEED)
    items = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines()]
    cache = Path.home() / ".cache" / "hf-local"
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(cache))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-pt")

    out, moved, dropped, failed = [], [], [], []
    for it in items:
        cat = it["category"]
        if cat not in NEEDLE_CATS:
            out.append(it)
            continue
        body = it["messages"][0]["content"]
        ev0 = (it.get("evidence") or [""])[0].strip()
        sep = ", " if cat == "synth_kv" else ". "
        ev = ev0.rstrip(",") if cat == "synth_kv" else ev0.rstrip(".")
        if not ev:
            failed.append((it["idx"], "no evidence"))
            continue
        new_body, tail, ok = relocate(body, ev, rng, tok, sep)
        if not ok:
            failed.append((it["idx"], "relocate failed"))
            continue
        n_tok = len(tok(new_body, add_special_tokens=False).input_ids)
        if n_tok < CAP:
            dropped.append((it["idx"], f"n_tok={n_tok} < {CAP}"))
            continue
        it["messages"][0]["content"] = new_body
        it.setdefault("meta", {})["task_suite"] = {"needle_tail_tokens": tail, "n_tokens": n_tok}
        moved.append((it["idx"], cat, tail, n_tok))
        out.append(it)

    DST.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n", encoding="utf-8")
    print(f"wrote {DST.name}: {len(items)} -> {len(out)} آیتم")
    print(f"  سوزنِ جابه‌جاشده: {len(moved)}  حذف (کوتاه): {len(dropped)}  ناموفق: {len(failed)}")
    for r in moved[:5]:
        print("   ", r)
    if dropped:
        print("   حذف:", dropped[:8])
    if failed:
        print("   ناموفق:", failed[:8])
    tails = [m[2] for m in moved]
    if tails:
        print(f"  فاصلهٔ سوزن از انتها: کمینه {min(tails)}، بیشینه {max(tails)} (سقف {CAP})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
