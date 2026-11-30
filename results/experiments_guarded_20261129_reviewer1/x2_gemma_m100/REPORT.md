# گزارش اجرای آزمایش‌ها

- پوشهٔ خروجی: `/home/arahnema/sources/dr/futurekl/results/experiments_guarded_20261129_reviewer1/x2_gemma_m100`
- زمان: 2026-11-30T10:37:24
- GPU: NVIDIA GeForce RTX 4090 · torch 2.14.1+cu130 · transformers 5.20.2 · python 3.12.3
- `use_cache` mode: false · truncate side: left · commit: 70e7788

## خلاصه

| گام | وضعیت | حکم |
|---|---|---|
| X1 — کفِ نویزِ عددی | اجرا نشده | — |
| X2 — کنترلِ موقعیت (و X7: attention) | partial | content_matters |
| X6 — remove در برابرِ evict و zero | اجرا نشده | — |
| X9 — ممیزیِ پایداریِ ادامهٔ مرجع | اجرا نشده | — |
| حساسیت به نوعِ واگرایی | اجرا نشده | — |
| X5 — حساسیت به بودجه | اجرا نشده | — |
| X3 — ناسازگاریِ لایهٔ deep | اجرا نشده | — |
| X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش | اجرا نشده | — |
| جانشینِ آموختنی | اجرا نشده | — |

### تصمیم Gate 2

Position does not explain the oracle: the 'valid judge' framing is supported on this evidence.

## X1 — کفِ نویزِ عددی

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X2 — کنترلِ موقعیت (و X7: attention)

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `content_matters` — محتوا سهمِ قابل‌ملاحظه دارد

**promptهای ناموفق:** 3 از 30 (جزئیات: `x2/errors.jsonl`)

تعداد promptها: 27  ⚠️ کمتر از ۳۰ (برای ادعا کافی نیست)

| سنجه | مقدار [بازهٔ ۹۵٪] |
|---|---|
| rho_imp_pos | 0.161 [0.052، 0.266] |
| rho_imp_swap | 0.677 [0.617، 0.735] |
| rho_swap_pos | 0.248 [0.125، 0.360] |
| partial_imp_pos_given_swap | -0.029 [-0.114، 0.062] |
| partial_imp_swap_given_pos | 0.668 [0.617، 0.718] |
| r2_pos | 0.107 [0.054، 0.169] |
| r2_swap | 0.483 [0.409، 0.558] |
| r2_both | 0.512 [0.445، 0.582] |
| content_share | 0.488 [0.418، 0.555] |
| rho_h2o_imp | 0.065 [-0.014، 0.146] |
| partial_h2o_imp_given_pos | 0.279 [0.231، 0.328] |

**توصیهٔ Gate 2:** Position does not explain the oracle: the 'valid judge' framing is supported on this evidence.

آستانه‌های پیش‌ثبت‌شده: جایگاه‌غالب اگر R² ≥ 0.9، محتوا‌مهم اگر R² ≤ 0.6.

![](fig_x2.png)

## X6 — remove در برابرِ evict و zero

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X9 — ممیزیِ پایداریِ ادامهٔ مرجع

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## حساسیت به نوعِ واگرایی

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X5 — حساسیت به بودجه

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X3 — ناسازگاریِ لایهٔ deep

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## جانشینِ آموختنی

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## خطاها

- `x2` / `qa_short-54`: ValueError: prompt too short after tokenizing (N=21)
- `x2` / `qa_short-56`: ValueError: prompt too short after tokenizing (N=16)
- `x2` / `qa_short-55`: ValueError: prompt too short after tokenizing (N=18)