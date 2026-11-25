#!/usr/bin/env python3
"""راستی‌آزمایی خودکارِ نمودارهایِ میله‌ایِ متنیِ رساله (بازبینِ ۲۵ نوامبر، بخشِ بصری).

سه قاعده:
  1) تناسبِ طولِ میله با عددِ چاپی: در هر نمودار (مجموعهٔ خطوطِ متوالیِ میله‌دار)
     مقیاسِ میانه از جفت‌های (طول، عدد) برآورد می‌شود؛ اگر |تعدادِ بلوک − گرد(عدد×مقیاس)| ≥ ۲
     باشد، خطا گزارش می‌شود. اختلافِ ۱ مجاز است (گردکردنِ دو رقمِ اعشار).
  2) سقفِ پهنایِ نمودار: میله‌ای بلندترِ ۲۲ بلوک «عرضِ استاندارد» را می‌شکند، مگر
     نمودارِ درصدیِ پهن (مثلِ تفکیکِ واریانسِ شکل 15) که در فهرستِ استثنا باشد.
  3) میله‌هایِ پیشرفتِ «n از m»: تعدادِ █ باید دقیقاً n و تعدادِ کلِ بلوک/جای‌خالی = m باشد.

خروجیِ صفر یعنی همه‌چیزِ منظم. اجرا:
    backend/.venv/bin/python tools/chart_lint.py
"""
from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "رساله_نهایی.md"

FA_NUM = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
BLOCK = "█"
MAX_WIDTH = 22

# نمودارهایی که عمداً پهن‌ترِ ۲۲ بلوک‌اند (تفکیکِ واریانسِ درصدی، شکل 15)
WIDE_OK = ("88.9%",)

# نمودارهایِ شماتیک که میله‌هایشان عددِ داده‌ای نیست (راهنمایِ جهتِ ΔNLL، شکل 4)
SCHEMATIC_MARK = ("شماتیک", "آسیب ناچیز", "آسیب کم", "روش خوب")

num = r"−?-?[0-9]+(?:\.[0-9]+)?(?![./\d])"
MAX_DECIMAL = 2.1   # کرانِ داده‌هایِ اعشاری (ρ، ΔNLL) تا برچسب‌هایی مثلِ «سقف 1024» کنار بروند
MAX_COUNT = 12      # شمردانه‌هایِ نمودار «۱ بلوک = ۱ عدد» (شکل 2 و 8)
VALUE = re.compile(num)
PROGRESS = re.compile(r"(█+)(░+)?\s+([0-9۰-۹]+)\s*از\s*([0-9۰-۹]+)")
RUN = re.compile(r"█+")


def to_num(s: str) -> float | None:
    s = s.translate(FA_NUM).replace("−", "-").strip()
    if any(c in s for c in "%٪"):
        return None  # نمودارهایِ درصدی مقیاسِ خودشان را دارند (شکل 15)
    try:
        return abs(float(s))
    except ValueError:
        return None


def acceptable(num_str: str, value: float) -> bool:
    """اعدادِ اعشاری تا ۲٫۱ و شمردانه‌ها تا ۱۲ می‌توانند مقیاسِ میله باشند."""
    return value <= (MAX_COUNT if "." not in num_str else MAX_DECIMAL)


def pairs_in_line(ln: str) -> list[tuple[int, float]]:
    """هر دستهٔ █ را با نزدیک‌ترین عددِ معتبرِ پیشِ‌از یا پس‌ازش جفت می‌کند.

    سه قراردادِ چاپِ رساله: «بلوک (عدد)»، «بلوک عدد» (شکل 10 و 13)، «عدد بلوک» (جدول‌ها).
    """
    out: list[tuple[int, float]] = []
    for run in RUN.finditer(ln):
        length = run.end() - run.start()
        after = ln[run.end():run.end() + 14]
        before = ln[max(0, run.start() - 14):run.start()]
        # ۱) عددِ داخلِ پرانتز بلافاصله پس از میله
        m = re.match(r"\s*\(\s*(" + num + r")\s*\)", after)
        if m:
            v = to_num(m.group(1))
            if v is not None:
                out.append((length, v))
                continue
        # ۲) عددِ لخت پس از میله (مقیاس‌هایِ کوچک، مثلِ ρ و ΔNLL)
        m = re.match(r"\s+(" + num + r")(?=\s|$)", after)
        if m:
            v = to_num(m.group(1))
            if v is not None and acceptable(m.group(1), v):
                out.append((length, v))
                continue
        # ۳) عددِ لخت پیش از میله (ردیف‌هایِ جدول)
        m = re.search(r"(" + num + r")\s*$", before)
        if m:
            v = to_num(m.group(1))
            if v is not None and acceptable(m.group(1), v):
                out.append((length, v))
    return out


def chart_groups(lines: list[str]) -> list[tuple[int, list[str]]]:
    """خطوطِ میله‌دارِ متوالی را گروه می‌کند؛ هر خطِ بدونِ میله مرزِ نمودار است.

    (دو نمودارِ پشتِ هم با یک خطِ عنوانِ متنی جدا می‌شوند و مقیاسشان قاطی نمی‌شود؛
    جدول‌هایِ میانه‌دار چون همهٔ سطرهایشان میله دارد یک‌جا می‌مانند.)
    """
    groups: list[tuple[int, list[str]]] = []
    for i, ln in enumerate(lines):
        if BLOCK in ln and groups and groups[-1][0] + len(groups[-1][1]) == i:
            groups[-1][1].append(ln)
        elif BLOCK in ln:
            groups.append((i, [ln]))
    return groups


def lint(text: str) -> list[str]:
    lines = text.splitlines()
    errors: list[str] = []
    for start, body in chart_groups(lines):
        joined = "\n".join(body)
        if any(m in joined for m in SCHEMATIC_MARK):
            continue

        # قاعدهٔ ۳: میله‌هایِ پیشرفتِ n از m
        for ln in body:
            for m in PROGRESS.finditer(ln):
                filled, empty, n, total = m.group(1), m.group(2) or "", m.group(3), m.group(4)
                n_i, t_i = int(n.translate(FA_NUM)), int(total.translate(FA_NUM))
                if len(filled) != n_i or len(filled) + len(empty) != t_i:
                    errors.append(
                        f"progress bar (line ~{start}): {len(filled)}█+{len(empty)}░ برای «{n} از {total}»")

        # جفت‌هایِ (طول، عدد) در سراسرِ نمودار
        pairs: list[tuple[int, float, int, str]] = []
        for off, ln in enumerate(body):
            if PROGRESS.search(ln):
                continue
            pairs.extend((n, v, off, ln) for n, v in pairs_in_line(ln))
        if len(pairs) < 2:
            continue
        scales = [cnt / v for cnt, v, _, _ in pairs if v > 0]
        if not scales:
            continue
        scale = statistics.median(scales)
        for ln_count, value, off, ln in pairs:
            expect = round(value * scale)
            if abs(ln_count - expect) >= 2:
                errors.append(
                    f"bar width (line ~{start + off + 1}): {ln_count} بلوک برای {value} "
                    f"(انتظار ≈ {expect}، مقیاسِ نمودار {scale:.1f}) | {ln.strip()[:70]}")
        for off, ln in enumerate(body):
            for run in RUN.finditer(ln):
                if run.end() - run.start() > MAX_WIDTH and not any(w in ln for w in WIDE_OK):
                    errors.append(
                        f"bar width (line ~{start + off + 1}): {run.end() - run.start()} بلوک "
                        f"از {MAX_WIDTH} بیشتر است | {ln.strip()[:70]}")
    return errors


def main() -> int:
    text = THESIS.read_text(encoding="utf-8")
    errors = lint(text)
    if errors:
        print(f"chart lint: {len(errors)} خطا")
        for e in errors:
            print(" -", e)
        return 1
    print("chart lint: ok — همهٔ میله‌ها با اعدادِ خودشان متناسب‌اند")
    return 0


if __name__ == "__main__":
    sys.exit(main())
