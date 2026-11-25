# گزارش اجرای آزمایش‌ها

- پوشهٔ خروجی: `/home/arahnema/sources/dr/futurekl/results/experiments_reviewer1/x2_gemma_m100`
- زمان: 2026-11-24T15:34:31
- GPU: NVIDIA GeForce RTX 4090 · torch 2.14.1+cu130 · transformers 5.20.2 · python 3.12.3
- `use_cache` mode: false · truncate side: left · commit: d66307d

## خلاصه

| گام | وضعیت | حکم |
|---|---|---|
| X1 — کفِ نویزِ عددی | اجرا نشده | — |
| X2 — کنترلِ موقعیت (و X7: attention) | partial | mixed |
| X6 — remove در برابرِ evict و zero | اجرا نشده | — |
| X9 — ممیزیِ پایداریِ ادامهٔ مرجع | اجرا نشده | — |
| حساسیت به نوعِ واگرایی | اجرا نشده | — |
| X5 — حساسیت به بودجه | اجرا نشده | — |
| X3 — ناسازگاریِ لایهٔ deep | اجرا نشده | — |
| X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش | اجرا نشده | — |
| جانشینِ آموختنی | اجرا نشده | — |

### تصمیم Gate 2

Claim a partially content-sensitive judge; report the position-adjusted residual alongside the raw oracle.

## X1 — کفِ نویزِ عددی

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X2 — کنترلِ موقعیت (و X7: attention)

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `mixed` — نتیجهٔ ترکیبی: بخشی جایگاه، بخشی محتوا

**promptهای ناموفق:** 9 از 30 (جزئیات: `x2/errors.jsonl`)

تعداد promptها: 27  ⚠️ کمتر از ۳۰ (برای ادعا کافی نیست)

| سنجه | مقدار [بازهٔ ۹۵٪] |
|---|---|
| rho_imp_pos | 0.945 [0.924، 0.963] |
| rho_imp_swap | 0.257 [0.143، 0.368] |
| rho_swap_pos | 0.248 [0.125، 0.360] |
| partial_imp_pos_given_swap | 0.938 [0.917، 0.957] |
| partial_imp_swap_given_pos | 0.085 [0.048، 0.126] |
| r2_pos | 0.895 [0.858، 0.929] |
| r2_swap | 0.160 [0.100، 0.228] |
| r2_both | 0.897 [0.860، 0.931] |
| content_share | 0.103 [0.069، 0.140] |
| rho_h2o_imp | -0.659 [-0.687، -0.628] |
| partial_h2o_imp_given_pos | 0.049 [0.013، 0.088] |

**توصیهٔ Gate 2:** Claim a partially content-sensitive judge; report the position-adjusted residual alongside the raw oracle.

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
- `x2` / `qa_short-54`: ValueError: prompt too short after tokenizing (N=21)
- `x2` / `qa_short-56`: ValueError: prompt too short after tokenizing (N=16)
- `x2` / `qa_short-55`: ValueError: prompt too short after tokenizing (N=18)
- `x2` / `qa_short-54`: ValueError: prompt too short after tokenizing (N=21)
- `x2` / `qa_short-56`: ValueError: prompt too short after tokenizing (N=16)
- `x2` / `qa_short-55`: ValueError: prompt too short after tokenizing (N=18)