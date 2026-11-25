#!/usr/bin/env python3
"""پیوستِ «ناهمخوانی‌های مستندات و کد» را به دو لایه تقسیم می‌کند (بازبین ۲۵ نوامبر).

انتقادِ بازبین: لاگِ ۴۶ موردیِ باگ‌هایِ داخلیِ نرم‌افزار (مسیرِ حسابِ شخصی در `config.py`،
نبودِ یک بسته در `requirements.txt`، یادداشتِ «استناد ممنوع» به فایلِ قدیمی، …) نباید
در متنِ یک رساله به‌عنوانِ یک پیوستِ تمام‌صفحه بیاید؛ ولی حذفِ آن‌ها ردپایِ ممیزی را از بین
می‌بَرد. راه‌حلِ این ابزار:

  * فایلِ `DOCS_AUDIT.md` در ریشهٔ مخزن = دفترچهٔ کاملِ مهندسی (همهٔ ۴۶ مورد، با همان شماره‌ها؛
    شماره‌ها ثابت می‌مانند تا ارجاع‌های «پیوست الف، بند N» در متن نشکنند).
  * پیوستِ الفِ رساله فقط مواردِ روش‌شناختی را نگه می‌دارد (آن‌ها که یک ادعایِ علمی را
    محدود، یا یک تهدیدِ اعتبار را می‌سازند) و در پایان به فایلِ مخزن ارجاع می‌دهد.

اجرا:  backend/.venv/bin/python tools/split_docs_audit.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "رساله_نهایی.md"
AUDIT = ROOT / "DOCS_AUDIT.md"

START = re.compile(r"^## پیوست الف:.*$", re.M)
END = "## پیوست ب:"

# مواردی که ادعایِ علمی را محدود می‌کنند یا تهدیدِ اعتبار می‌سازند → در رساله می‌مانند.
# مواردِ ۴، ۵، ۶، ۹، ۱۹، ۲۰، ۲۴، ۲۵، ۳۶ و ۴۱ فقط ادعایِ یک سندِ قدیمیِ تیم یا
# تنظیمِ زیرساخت‌اند و در `DOCS_AUDIT.md` می‌مانند.
KEPT = {1, 2, 3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 26, 27, 28, 29, 30,
        31, 32, 33, 34, 35, 37, 38, 39, 40, 42, 43, 44, 45, 46, 47}


def rows_of(table: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for line in table.splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|", line)
        if m:
            out[int(m.group(1))] = line.rstrip()
    return out


def main() -> int:
    text = THESIS.read_text(encoding="utf-8")
    m_start = START.search(text)
    if not m_start:
        print("thesis appendix heading not found", file=sys.stderr)
        return 1
    i = m_start.start()
    j = text.index(END, i)
    header = ("| # | مورد | منابع متعارض | وضعیت |\n| --- | --- | --- | --- |\n")

    # منبعِ یکتایِ شماره‌ها: اگر `DOCS_AUDIT.md` هست، از همان خوانده می‌شود؛ وگرنه از
    # جدولِ کاملِ داخلِ رساله (حالتِ نخستین اجرا، پیش از تقسیم).
    if AUDIT.is_file():
        rows = rows_of(AUDIT.read_text(encoding="utf-8"))
        source = "DOCS_AUDIT.md"
    else:
        rows = rows_of(text[i:j])
        source = "thesis appendix"
    if len(rows) < 40:
        print(f"refusing to rewrite: only {len(rows)} rows parsed from {source}", file=sys.stderr)
        return 1
    missing = sorted(k for k in KEPT if k not in rows)
    if missing:
        print(f"refusing to rewrite: KEPT items absent from {source}: {missing}", file=sys.stderr)
        return 1

    # ۱) دفترچهٔ کاملِ مهندسی در مخزن
    all_rows = "\n".join(rows[k] for k in sorted(rows))
    AUDIT.write_text(
        "# دفترچهٔ ممیزی مستندات و کد (آینهٔ پیوستِ الف)\n\n"
        f"این فایلِ نگهدارندهٔ کاملِ {len(rows)} موردِ ناهمخوانیِ کشف‌شده در جریانِ توسعه است "
        "و منبعِ یکتایِ شماره‌ها محسوب می‌شود؛ پیوستِ الفِ `رساله_نهایی.md` فقط زیرمجموعهٔ "
        "روش‌شناختیِ همین فهرست را چاپ می‌کند. ایرادِ تازه با همان قاعده به پایانِ این جدول افزوده "
        "می‌شود و `tools/split_docs_audit.py` زیرمجموعهٔ رساله را از همین فایل بازمی‌سازد.\n\n"
        "**قاعدهٔ ثبت:** هر ایرادِ تازه با شمارهٔ بعدی افزوده می‌شود و وضعیتش یکی از "
        "`باز`، `نیمه‌باز` یا `بسته شد (تاریخ، نسخه)` است. شماره‌ها هرگز عوض یا حذف نمی‌شوند، "
        "چون متنِ رساله و لاگ‌هایِ اجرا به آن‌ها ارجاع می‌دهند.\n\n"
        + header + all_rows + "\n",
        encoding="utf-8")

    # ۲) پیوستِ الفِ رساله: فقط مواردِ روش‌شناختی
    kept_rows = "\n".join(rows[k] for k in sorted(KEPT) if k in rows)
    moved = len(rows) - len([k for k in KEPT if k in rows])
    new_block = (
        f"## پیوست الف: ناهمخوانی‌های روش‌شناختیِ مستندات و کد ({len([k for k in KEPT if k in rows])} مورد)\n\n"
        "در جریانِ توسعه و سه دورِ بازبینی، ناهمخوانی‌هایی میانِ متن‌هایِ پیشین، کد و نتایج پیدا شد. "
        "فهرستِ کاملِ آن‌ها — شاملِ ادعاهایِ بہ‌روزنشدهٔ سند‌هایِ اولیهٔ تیم و ایرادهایِ صرفاً "
        "زیرساختی (مسیرِ تنظیمات، نبودِ یک بسته در `requirements.txt`، شمارِ آزمون‌هایِ واحد) — در "
        "فایلِ `DOCS_AUDIT.md` در ریشهٔ مخزن نگه داشته می‌شود و تکرارش در این‌جا لازم نیست. آنچه در "
        "ادامه می‌آید تنها مواردی است که **یک ادعایِ علمی را محدود کرده‌اند، پایهٔ یک عددِ "
        "چاپ‌شده را تغییر داده‌اند، یا به تهدیدِ اعتبار فصل ۸ افزوده‌اند**. شماره‌ها در "
        "`DOCS_AUDIT.md` ثابت می‌مانند، پس ارجاعِ متن به «پیوست الف، بند N» گمراه‌کننده نیست: "
        "اگر موردی در این جدول نبود، در آن فایل با همان شماره موجود است.\n\n"
        + header + kept_rows + "\n\n"
        f"*{moved} موردِ دیگر (ادعاهایِ سند‌هایِ اولیه و ایرادهایِ زیرساختی) در `DOCS_AUDIT.md` "
        "ثبت شده‌اند و اثری بر ادعاهایِ این رساله ندارند؛ فهرستشان صرفاً برایِ شفافیتِ مهندسی در "
        "مخزن منتشر می‌شود.*\n\n---\n\n"
    )
    THESIS.write_text(text[:i] + new_block + text[j:], encoding="utf-8")
    print(f"DOCS_AUDIT.md: {len(rows)} rows | thesis appendix: {len([k for k in KEPT if k in rows])} rows "
          f"| moved out: {moved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
