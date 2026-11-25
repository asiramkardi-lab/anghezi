# گزارش اجرای آزمایش‌ها

- پوشهٔ خروجی: `/home/arahnema/sources/dr/futurekl/results/experiments_reviewer1/sur_qwen_m64`
- زمان: 2026-11-24T15:52:33
- GPU: NVIDIA GeForce RTX 4090 · torch 2.14.1+cu130 · transformers 5.20.2 · python 3.12.3
- `use_cache` mode: false · truncate side: left · commit: d66307d

## خلاصه

| گام | وضعیت | حکم |
|---|---|---|
| X1 — کفِ نویزِ عددی | اجرا نشده | — |
| X2 — کنترلِ موقعیت (و X7: attention) | ok | mixed |
| X6 — remove در برابرِ evict و zero | اجرا نشده | — |
| X9 — ممیزیِ پایداریِ ادامهٔ مرجع | اجرا نشده | — |
| حساسیت به نوعِ واگرایی | اجرا نشده | — |
| X5 — حساسیت به بودجه | اجرا نشده | — |
| X3 — ناسازگاریِ لایهٔ deep | اجرا نشده | — |
| X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش | اجرا نشده | — |
| جانشینِ آموختنی | partial | learned_surrogate_not_better_than_recency |

### تصمیم Gate 2

Claim a partially content-sensitive judge; report the position-adjusted residual alongside the raw oracle.

## X1 — کفِ نویزِ عددی

> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.

## X2 — کنترلِ موقعیت (و X7: attention)

**وضعیت:** ✅ موفق

**حکم:** `mixed` — نتیجهٔ ترکیبی: بخشی جایگاه، بخشی محتوا

تعداد promptها: 30

| سنجه | مقدار [بازهٔ ۹۵٪] |
|---|---|
| rho_imp_pos | 0.899 [0.871، 0.926] |
| rho_imp_swap | 0.145 [0.026، 0.263] |
| rho_swap_pos | 0.101 [-0.029، 0.232] |
| partial_imp_pos_given_swap | 0.888 [0.859، 0.916] |
| partial_imp_swap_given_pos | 0.087 [0.041، 0.131] |
| r2_pos | 0.814 [0.766، 0.861] |
| r2_swap | 0.133 [0.085، 0.186] |
| r2_both | 0.819 [0.771، 0.865] |
| content_share | 0.181 [0.135، 0.229] |
| rho_h2o_imp | -0.525 [-0.560، -0.488] |
| partial_h2o_imp_given_pos | 0.061 [0.029، 0.092] |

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

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `learned_surrogate_not_better_than_recency` — جانشین از «آخرِ متن» بهتر نیست

**promptهای ناموفق:** 1 از 1 (جزئیات: `surrogate/errors.jsonl`)

prompt ها: 60؛ همبستگیِ oracle با جایگاه: 0.811 [0.761، 0.856]

| مدل | Spearman | Recall@K | همبستگیِ جزئی (جایگاه کنترل شد) |
|---|---|---|---|
| recency(+position) | 0.811 [0.761، 0.856] | 0.760 | — [—، —] |
| attn/h2o (raw) | -0.477 [-0.511، -0.442] | 0.048 | 0.037 [0.006، 0.067] |
| linear: all features | 0.799 [0.750، 0.843] | 0.752 | 0.024 [-0.003، 0.050] |
| linear: no position features | 0.474 [0.434، 0.514] | 0.503 | 0.006 [-0.030، 0.041] |
| linear: no position, no attention | 0.320 [0.289، 0.350] | 0.354 | -0.008 [-0.045، 0.026] |
| gbm: all features | 0.759 [0.709، 0.806] | 0.697 | 0.068 [0.041، 0.095] |
| gbm: no position features | 0.750 [0.703، 0.795] | 0.700 | 0.046 [0.021، 0.072] |

![](fig_surrogate.png)

## خطاها

- `surrogate` / `rebuild`: OutOfMemoryError: CUDA out of memory. Tried to allocate 594.00 MiB. GPU 0 has a total capacity of 23.52 GiB of which 9.06 MiB is free. Process 2417512 has 1.82 GiB memory in use. Process 2422697 has 1.82 GiB memory in use. Process 2517582 has 1.18 GiB memory in use. Process 316187 has 2.95 GiB memory in use. Process 