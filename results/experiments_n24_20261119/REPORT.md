# گزارش اجرای آزمایش‌ها

- پوشهٔ خروجی: `/home/arahnema/sources/dr/futurekl/experiments_n24`
- زمان: 2026-11-19T20:09:48
- GPU: NVIDIA GeForce RTX 4090 · torch 2.14.1+cu130 · transformers 5.20.2 · python 3.12.3
- `use_cache` mode: false · truncate side: right · commit: 725206d

## خلاصه

| گام | وضعیت | حکم |
|---|---|---|
| X1 — کفِ نویزِ عددی | partial | noise_negligible |
| X2 — کنترلِ موقعیت (و X7: attention) | partial | position_dominant |
| X6 — remove در برابرِ evict و zero | partial | sanity_holds_under_evict |
| X9 — ممیزیِ پایداریِ ادامهٔ مرجع | partial | stable |
| حساسیت به نوعِ واگرایی | ok | robust_to_divergence |
| X5 — حساسیت به بودجه | ok | budget_sensitive |
| X3 — ناسازگاریِ لایهٔ deep | ok | inconsistency_not_explained_by_cap |
| X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش | ok | criterion_not_established |
| جانشینِ آموختنی | ok | learned_surrogate_not_better_than_recency |

### تصمیم Gate 2

Reframe the thesis as a measurement/phenomenology tool (position/locality explains almost all of the oracle).

## X1 — کفِ نویزِ عددی

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `noise_negligible` — نویز ناچیز است

**promptهای ناموفق:** 3 از 24 (جزئیات: `x1/errors.jsonl`)

| مقایسه | Spearman | Jaccard(top20) | کفِ نویز (میانگین) | سهمِ token های بالاتر از کف | بیت‌به‌بیت؟ |
|---|---|---|---|---|---|
| repeat | 1.000 [1.000، 1.000] | 1.000 [1.000، 1.000] | 0.000000 | 1.000 [1.000، 1.000] | بله |
| batch1 | 0.995 [0.993، 0.996] | 0.936 [0.906، 0.962] | 1.301451 | 0.884 [0.821، 0.941] | خیر |
| cache_flip | 1.000 [1.000، 1.000] | 1.000 [1.000، 1.000] | 0.000000 | 1.000 [1.000، 1.000] | بله |
| sdpa | 0.994 [0.990، 0.997] | 0.949 [0.925، 0.971] | 1.322319 | 0.882 [0.817، 0.939] | خیر |

**یادداشت‌ها:** مورد خاصی نیست.

قاعدهٔ پیش‌ثبت‌شده: اگر Spearman کمتر از 0.99 باشد، تغییر «مادی» است.

## X2 — کنترلِ موقعیت (و X7: attention)

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `position_dominant` — جایگاه/حساسیتِ موضعی تقریباً همهٔ نمره را توضیح می‌دهد

**promptهای ناموفق:** 3 از 24 (جزئیات: `x2/errors.jsonl`)

تعداد promptها: 21  ⚠️ کمتر از ۳۰ (برای ادعا کافی نیست)

| سنجه | مقدار [بازهٔ ۹۵٪] |
|---|---|
| rho_imp_pos | 0.949 [0.929، 0.965] |
| rho_imp_swap | 0.231 [0.096، 0.359] |
| rho_swap_pos | 0.225 [0.083، 0.360] |
| partial_imp_pos_given_swap | 0.938 [0.913، 0.958] |
| partial_imp_swap_given_pos | 0.069 [0.023، 0.117] |
| r2_pos | 0.902 [0.866، 0.933] |
| r2_swap | 0.147 [0.096، 0.202] |
| r2_both | 0.904 [0.869، 0.934] |
| content_share | 0.096 [0.066، 0.131] |
| rho_h2o_imp | -0.692 [-0.725، -0.653] |
| partial_h2o_imp_given_pos | 0.008 [-0.030، 0.045] |

**توصیهٔ Gate 2:** Reframe the thesis as a measurement/phenomenology tool (position/locality explains almost all of the oracle).

آستانه‌های پیش‌ثبت‌شده: جایگاه‌غالب اگر R² ≥ 0.9، محتوا‌مهم اگر R² ≤ 0.6.

![](fig_x2.png)

## X6 — remove در برابرِ evict و zero

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `sanity_holds_under_evict` — آزمونِ sanity زیرِ evict هم برقرار است

**promptهای ناموفق:** 3 از 24 (جزئیات: `x6/errors.jsonl`)

| oracle ساخته‌شده با | top | random | bottom | p(top>random) | حکم |
|---|---|---|---|---|---|
| evict | 2.725 | 1.124 | 0.072 | 0.0001 | strong |
| remove | 1.650 | 1.124 | 0.139 | 0.0182 | strong |
| zero | 2.422 | 1.124 | 0.114 | 0.0001 | strong |

| همبستگی نقشه‌ها | Spearman | Jaccard |
|---|---|---|
| remove ↔ evict | 0.163 [0.042، 0.298] | 0.217 [0.154، 0.291] |
| remove_no_step0 ↔ evict | 0.167 [0.045، 0.304] | 0.317 [0.216، 0.439] |
| remove ↔ zero | 0.201 [0.047، 0.353] | 0.243 [0.172، 0.319] |
| evict ↔ zero | 0.616 [0.538، 0.694] | 0.527 [0.451، 0.616] |

نکته: در evict گامِ اول صفر گرفته می‌شود (ردیفِ prefill دست‌نخورده)، ولی در remove نه؛ سطرِ `remove_no_step0` اثرِ این تفاوت را جدا می‌کند.

## X9 — ممیزیِ پایداریِ ادامهٔ مرجع

**وضعیت:** ⚠️ ناقص (بعضی promptها خطا دادند)

**حکم:** `stable` — پایدار

**promptهای ناموفق:** 2 از 24 (جزئیات: `x9/errors.jsonl`)

جفت‌ها: 88؛ جفت‌های بی‌اثر (ادامه یکسان): 5

ρ (همه): 0.955 [0.945، 0.965] — ρ (فقط ادامه‌های متفاوت): 0.953 [0.942، 0.963]

همبستگیِ ρ با فاصلهٔ ویرایشی: -0.602

| گونه | میانگین فاصلهٔ ویرایشی | ρ | Jaccard |
|---|---|---|---|
| forced_alt_first | 0.628 | 0.941 | 0.804 |
| sampled_t0.8_s1 | 0.560 | 0.958 | 0.858 |
| sampled_t0.8_s2 | 0.500 | 0.969 | 0.877 |
| sampled_t1.2_s1 | 0.670 | 0.954 | 0.824 |

## حساسیت به نوعِ واگرایی

**وضعیت:** ✅ موفق

**حکم:** `robust_to_divergence` — نتیجه به نوعِ واگرایی حساس نیست

| جفت | توافقِ رتبهٔ روش‌ها با KL |
|---|---|
| reverse_kl | 0.991 |
| jsd | 0.998 |

## X5 — حساسیت به بودجه

**وضعیت:** ✅ موفق

**حکم:** `budget_sensitive` — رتبه با بودجه عوض می‌شود

| بودجه | سه روشِ برتر (Jaccard) | توافق با مبنا |
|---|---|---|
| 0.1 | streaming_llm، h2o، foresightkv | 0.716 |
| 0.2 | streaming_llm، last_k، adakv | — |
| 0.4 | streaming_llm، last_k، sparq | 0.885 |

## X3 — ناسازگاریِ لایهٔ deep

**وضعیت:** ✅ موفق

**حکم:** `inconsistency_not_explained_by_cap` — ناسازگاری با سقفِ طول توضیح داده نمی‌شود

سلول‌ها: 4، «قوی»: 1

| سقفِ طول | نرخِ «قوی» |
|---|---|
| cap512 | 0.25 |

| سلول | top | random | bottom | حکمِ قدیمی | حکمِ v2 |
|---|---|---|---|---|---|
| cap512|m16|synth_kv | — | — | — | weak | weak |
| cap512|m16|qa_multidoc | — | — | — | strong | strong |
| cap512|m32|synth_kv | — | — | — | none | none |
| cap512|m32|qa_multidoc | — | — | — | strong | weak |

## X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش

**وضعیت:** ✅ موفق

**حکم:** `criterion_not_established` — اعتبارِ ملاکی ثابت نشد

### google/gemma-3-4b-pt (n=21)

- روش‌های مستقل مؤثر: 15؛ جفت‌های تقریباً یکسان: 7
- اعتبارِ ملاکی: ρ(Spearman، ΔNLL)=-0.180، Kendall درون‌نمونه‌ای=0.163 [0.087، 0.233] → `not_supported`

| روش | Spearman | Jaccard | ΔNLL (کمتر بهتر) |
|---|---|---|---|
| streaming_llm | 0.645 [0.629، 0.659] | 0.822 [0.766، 0.875] | 1.971 [1.300، 2.698] |
| last_k | — [—، —] | 0.707 [0.645، 0.768] | 2.355 [1.674، 3.083] |
| adakv | -0.126 [-0.243، -0.024] | 0.606 [0.536، 0.668] | 2.200 [1.449، 3.056] |
| kvpop | 0.040 [-0.047، 0.105] | 0.595 [0.567، 0.624] | 2.334 [1.635، 3.083] |
| pyramidkv | -0.144 [-0.259، -0.047] | 0.589 [0.521، 0.648] | 2.147 [1.455، 2.866] |
| snapkv | -0.144 [-0.259، -0.047] | 0.589 [0.521، 0.648] | 2.147 [1.455، 2.866] |
| lukv | 0.615 [0.561، 0.668] | 0.565 [0.505، 0.618] | 2.231 [1.552، 2.947] |
| fastgen | 0.567 [0.537، 0.597] | 0.561 [0.521، 0.606] | 2.493 [1.762، 3.212] |
| rocketkv | -0.008 [-0.067، 0.055] | 0.559 [0.504، 0.606] | 2.334 [1.556، 3.172] |
| foresightkv | 0.223 [0.149، 0.312] | 0.558 [0.524، 0.591] | 2.434 [1.681، 3.199] |
| sparq | 0.562 [0.521، 0.606] | 0.495 [0.456، 0.538] | 2.496 [1.741، 3.264] |
| duet | -0.364 [-0.478، -0.233] | 0.494 [0.448، 0.532] | 2.229 [1.565، 2.880] |
| specattn | -0.550 [-0.584، -0.519] | 0.494 [0.451، 0.529] | 2.421 [1.702، 3.133] |
| h2o | -0.666 [-0.691، -0.638] | 0.444 [0.402، 0.496] | 2.464 [1.772، 3.179] |
| duo_attention | -0.666 [-0.691، -0.638] | 0.429 [0.397، 0.455] | 2.385 [1.679، 3.104] |
| quest | 0.495 [0.419، 0.569] | 0.394 [0.336، 0.454] | 2.031 [1.429، 2.669] |
| kivi | -0.667 [-0.691، -0.638] | 0.287 [0.254، 0.331] | 2.720 [2.067، 3.361] |
| full_kv | — [—، —] | 0.199 [0.199، 0.200] | 0.000 [0.000، 0.000] |
| kvquant | -0.017 [-0.092، 0.060] | 0.199 [0.169، 0.234] | 4.198 [3.606، 4.758] |
| palu | -0.075 [-0.138، -0.019] | 0.195 [0.171، 0.223] | 4.104 [3.414، 4.850] |
| random | -0.008 [-0.028، 0.020] | 0.133 [0.109، 0.162] | 5.081 [4.431، 5.710] |
| kvzip | -0.610 [-0.655، -0.564] | 0.084 [0.058، 0.116] | 4.406 [3.769، 4.933] |
| mmr_greedy | -0.631 [-0.656، -0.601] | 0.079 [0.053، 0.110] | 4.353 [3.697، 4.915] |
| rdkv | -0.666 [-0.691، -0.638] | 0.079 [0.053، 0.110] | 4.357 [3.751، 4.911] |
| first_k | — [—، —] | 0.069 [0.041، 0.102] | 4.141 [3.464، 4.747] |


## جانشینِ آموختنی

**وضعیت:** ✅ موفق

**حکم:** `learned_surrogate_not_better_than_recency` — جانشین از «آخرِ متن» بهتر نیست

prompt ها: 21؛ همبستگیِ oracle با جایگاه: 0.935 [0.914، 0.954]

| مدل | Spearman | Recall@K | همبستگیِ جزئی (جایگاه کنترل شد) |
|---|---|---|---|
| recency(+position) | 0.935 [0.914، 0.954] | 0.903 | — [—، —] |
| attn/h2o (raw) | -0.611 [-0.642، -0.574] | 0.021 | 0.064 [0.030، 0.097] |
| linear: all features | 0.917 [0.895، 0.937] | 0.866 | 0.028 [-0.008، 0.066] |
| linear: no position features | 0.734 [0.699، 0.769] | 0.746 | 0.050 [0.012، 0.088] |
| linear: no position, no attention | 0.374 [0.322، 0.431] | 0.411 | 0.022 [-0.003، 0.046] |
| gbm: all features | 0.857 [0.828، 0.885] | 0.802 | 0.011 [-0.046، 0.068] |
| gbm: no position features | 0.847 [0.825، 0.867] | 0.780 | 0.055 [0.004، 0.106] |

![](fig_surrogate.png)

## خطاها

- `x1` / `qa_short-55`: ValueError: prompt too short after tokenizing (N=18)
- `x1` / `qa_short-50`: ValueError: prompt too short after tokenizing (N=20)
- `x1` / `qa_short-54`: ValueError: prompt too short after tokenizing (N=21)
- `x2` / `qa_short-54`: ValueError: prompt too short after tokenizing (N=21)
- `x2` / `qa_short-56`: ValueError: prompt too short after tokenizing (N=16)
- `x2` / `qa_short-55`: ValueError: prompt too short after tokenizing (N=18)
- `x6` / `qa_short-56`: ValueError: prompt too short after tokenizing (N=16)
- `x6` / `qa_short-54`: ValueError: prompt too short after tokenizing (N=21)
- `x6` / `qa_short-50`: ValueError: prompt too short after tokenizing (N=20)
- `x9` / `qa_short-56`: ValueError: prompt too short after tokenizing (N=16)
- `x9` / `qa_short-50`: ValueError: prompt too short after tokenizing (N=20)