# گزارش اجرای آزمایش‌ها

- پوشهٔ خروجی: `experiments_full_right`
- زمان: 2026-11-21T13:47:10
- GPU: NVIDIA GeForce RTX 4090 · torch 2.14.1+cu130 · transformers 5.20.2 · python 3.12.3
- `use_cache` mode: false · truncate side: right · commit: 65db7b5

## خلاصه

| گام | وضعیت | حکم |
|---|---|---|
| X1 — کفِ نویزِ عددی | اجرا نشده | — |
| X2 — کنترلِ موقعیت (و X7: attention) | partial | position_dominant |
| X6 — remove در برابرِ evict و zero | اجرا نشده | — |
| X9 — ممیزیِ پایداریِ ادامهٔ مرجع | اجرا نشده | — |
| حساسیت به نوعِ واگرایی | اجرا نشده | — |
| X5 — حساسیت به بودجه | اجرا نشده | — |
| X3 — ناسازگاریِ لایهٔ deep | اجرا نشده | — |
| X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش | اجرا نشده | — |
| جانشینِ آموختنی | اجرا نشده | — |

### تصمیم Gate 2

Reframe the thesis as a measurement/phenomenology tool (position/locality explains almost all of the oracle).

## X1 — کفِ نویزِ عددی

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X2 — کنترلِ موقعیت (و X7: attention)

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `position_dominant` — جایگاه/حساسیتِ موضعی تقریباً همهٔ نمره را توضیح می‌دهد

**promptهای ناموفق:** 3 از 30 (جزئیات: `x2/errors.jsonl`)

تعداد promptها: 27  ⚠️ کمتر از ۳۰ (برای ادعا کافی نیست)

| سنجه | مقدار [بازهٔ ۹۵٪] |
|---|---|
| rho_imp_pos | 0.952 [0.933، 0.968] |
| rho_imp_swap | 0.250 [0.120، 0.378] |
| rho_swap_pos | 0.237 [0.107، 0.366] |
| partial_imp_pos_given_swap | 0.944 [0.924، 0.961] |
| partial_imp_swap_given_pos | 0.098 [0.061، 0.139] |
| r2_pos | 0.909 [0.874، 0.938] |
| r2_swap | 0.185 [0.123، 0.253] |
| r2_both | 0.911 [0.876، 0.940] |
| content_share | 0.089 [0.060، 0.124] |
| rho_h2o_imp | -0.680 [-0.706، -0.652] |
| partial_h2o_imp_given_pos | 0.042 [0.001، 0.081] |

**توصیهٔ Gate 2:** Reframe the thesis as a measurement/phenomenology tool (position/locality explains almost all of the oracle).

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