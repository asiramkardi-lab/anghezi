#!/usr/bin/env python3
"""مقایسهٔ دو اجرای کامل (اصلی و تأییدی) و ساخت جدول markdown برای پیوست ت.

استفاده:
    backend/.venv/bin/python tools/compare_full_runs.py \
        experiments_full experiments_full_rerun > /tmp/compare_appendix.md

خروجی: یک جدول به‌ازای هر گام، با حکم دو اجرا و بیشینهٔ اختلاف عددهای مشترک.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

STEPS = ("x1", "x2", "x6", "x9", "div", "x5", "x3", "matrix", "surrogate")


def load(root: str, step: str):
    p = Path(root) / step / "result.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return d.get("result", d)


def flat(obj, prefix=""):
    """برگرداندن dict تخت از همهٔ scalarهای تو-در-توی یک ساختار."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flat(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def verdict_of(res):
    for k in ("verdict", "status"):
        if isinstance(res, dict) and isinstance(res.get(k), str):
            return res[k]
    return "—"


def compare_step(a, b):
    fa, fb = flat(a), flat(b)
    common = sorted(set(fa) & set(fb))
    diffs = [(k, fa[k], fb[k]) for k in common if abs(fa[k] - fb[k]) > 1e-9]
    maxdiff = max((abs(x - y) for _, x, y in diffs), default=0.0)
    return len(common), len(diffs), maxdiff, diffs[:5]


def main() -> int:
    ra, rb = sys.argv[1], sys.argv[2]
    print("| گام | حکمِ اصلی | حکمِ تأییدی | مقادیرِ مشترک | متفاوت | بیشینهٔ اختلاف |")
    print("| --- | --- | --- | --- | --- | --- |")
    done = 0
    for s in STEPS:
        a, b = load(ra, s), load(rb, s)
        if a is None or b is None:
            print(f"| {s} | {verdict_of(a) if a else '—'} | (منتظر) | — | — | — |")
            continue
        done += 1
        n, nd, mx, _ = compare_step(a, b)
        same = "یکسان" if verdict_of(a) == verdict_of(b) else "**جابه‌جا**"
        print(f"| {s} | {verdict_of(a)} | {verdict_of(b)} ({same}) | {n} | {nd} | {mx:.6f} |")
    print(f"\nگام‌های مقایسه‌شده: {done} از {len(STEPS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
