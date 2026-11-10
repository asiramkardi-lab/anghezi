# Tasks (ترتیب: Test → Code · [P]=موازی‌پذیر)
## Phase 0 — قرارداد
- T001 [P] contract test: schema پاسخ‌ها از openapi.yaml (FR-014,016,019)
- T002 [P] تست خطای ۴۲۲ برای پارامترهای نامعتبر (m=0، frac=0.6، n=3) (FR-019)
## Phase 1 — هستهٔ دامنه (US1, US2)
- T010 [P] unit: metrics — spearman/kendall/jaccard/recall؛ ثابت⇒None، NaN فیلتر، tie (FR-010)
- T011 [P] unit: selection — K≥1، frac>0.5 خطا، seed، disjoint، SINK خارج (FR-003,008)
- T012 [P] unit: verdict — قوی/ضعیف/معکوس/بی‌سیگنال/ناکافی، تفاوت‌های صفر، n=5 (FR-009)
- T013 integration: oracle روی GPT-2 tiny ≡ brute-force تک‌به‌تک (SC-001) 
- T014 integration: batch=1 ≡ batch=8؛ determinism (SC-002)
- T015 integration: m_eff با EOS زودهنگام؛ m_eff<min رد (FR-005)
- T016 integration: remove حفظ position (position_ids رهگیری) (FR-004)
- T017 integration: mask و zero؛ i=N−1 (FR-004)
- T018 integration: شبیه‌سازی OOM ⇒ backoff؛ batch=1 ⇒ رد آیتم (FR-006, SC-004)
- T019 پیاده‌سازی `oracle.py`, `metrics.py`, `selection.py`, `verdict.py`
- T020 integration: ΔNLL گروهی و sanity end-to-end روی tiny (FR-007)
## Phase 2 — سرویس
- T030 integration: صف FIFO، یک worker، ترتیب (FR-014)
- T031 integration: لغو در مرز batch؛ ری‌استارت⇒interrupted؛ queued ادامه
- T032 integration: ایدمپوتنسی و force (FR-016)؛ صف پر⇒۴۲۹
- T033 integration: SSE رویدادها، قطع/اتصال دوباره
- T034 پیاده‌سازی `store.py`, `jobs.py`, `handlers.py`, `app.py`
- T035 CLI (FR-017) + تست خروجی JSON/کد خروج (Art. II)
## Phase 3 — UI (US6)
- T040 [P] vitest: useJob (SSE→polling fallback)، نگاشت حکم→متن فارسی
- T041 [P] کامپوننت‌ها: TokenHeatmap، VerdictCard، JobProgress
- T042 صفحات: index، oracle، verify، jobs، jobs/[id]
- T043 e2e (Playwright): ≤۳ کلیک تا نتیجه (SC-006)؛ RTL؛ تیره؛ کیبورد
## Phase 4 — US3
- T050 unit/integration: پایداری Y (greedy/sampled/gold) و استثنا
- T051 cross-model: بررسی tokenization یکسان؛ رد در صورت اختلاف
## Phase 5 — US4
- T060 رابط `ScoringMethod` (scores یا keep-set) و ثبت ۲۵ روش با برچسب نوع
- T061 ماتریس و میانگین؛ «—» برای ρ تعریف‌نشده؛ تست fixture
## Phase 6 — US5
- T070 ساخت دیتاست + split بر اساس prompt؛ تست نشت
- T071 آموزش linear/MLP/BiGRU/small-transformer؛ گزارش ρ و هزینه
## Phase 7 — بهینه‌سازی/مستندات
- T080 بازاستفادهٔ KV پیشوند (فقط با تست برابری عددی)
- T081 benchmark زمان/حافظه؛ T082 مستندسازی محدودیت‌ها برای تز
## وضعیت پیاده‌سازی مرجع در این بسته
انجام‌شده: T010–T020 (کد)، T030–T035 (کد)، T040–T042 (کد). **اجرا نشده روی GPU/مدل واقعی.** باقی: T043، T050–T082 (handlerها فعلاً NotImplemented با ارجاع به همین شناسه‌ها).

## وضعیت به‌روزرسانی 2026-11-10 (workspace futurekl)
- T010–T020: **سبز روی CPU** — 34/34 تست اولیه؛ دو باگ عددیِ هسته اصلاح شد: (1) عبور صریح `use_cache=False` در transformers≥5 کرنل attention متفاوتی انتخاب و لاجیت‌ها را ~1e-2 تغییر می‌داد؛ (2) محاسبهٔ KL در float32 به‌سبب لغو اعداد کوچک مقادیر ~1e-5 را خراب می‌کرد — KL اکنون گام‌به‌گام در float64 جمع می‌شود (بدون کپی float64 کامل). تست determinism نیز به‌دلیل NaN در sink با `torch.equal` می‌سوخت (نقصِ خودِ تست).
- T050 (`verify.stability`)، T051 (`verify.cross_model`)، T060/T061 (`bench` + `domain/methods.py` با رجیستری 6 روشِ model-independent)، T070/T071 (`learned.train` با split پرامپتی و linear/MLP) **پیاده و تست‌شده** (tests/test_handlers_ext.py؛ 38/38 سبز).
- T035 CLI: هر شش kind از `handlers_registry` مشترک استفاده می‌کند.
- باقی باز: T043 (e2e Playwright)، اتصالِ روش‌های GPU-محورِ 25گانهٔ قدیمی پشت رابط `ScoringMethod` (ادامۀ T060)، T080–T082.
